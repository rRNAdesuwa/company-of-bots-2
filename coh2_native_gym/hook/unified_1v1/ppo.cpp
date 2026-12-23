// One joint PPO update. C11 CfC/MoE differentiation with native C++ storage.
// Policy order in reports: macro, micro, point, gates, conditional tactics.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "joint.h"
#include "kernels.h"
using namespace std;
using Rates=array<double,5>;
constexpr int N=J_COUNT, B=COH2_LNN_MOE_PARAMS;
static_assert(B==97961 && sizeof(JDecision)==708 && sizeof(GymTrajHeader)==128);
static void check(bool ok,const char* msg) { if(!ok) throw runtime_error(msg); }
struct Model {
    Coh2LnnMoeModel base{};
    JActions act{};
    float& at(int i) { return i<B?base.w[i]:act.w[(i-B)/J_DIM][(i-B)%J_DIM]; }
    void load(const char* file) { check(j_load(file,&base,&act),"bad U1 policy"); }
};
struct Adam {
    int magic=0x31414a55,side=0,gen=0,step=0;
    float m[N]{},v[N]{};
};
struct BatchItem {
    GymTrajHeader h{};
    vector<GymMacStep> m;
    vector<GymMicStep> u;
    vector<GymPtStep> p;
    vector<int> owner;
    vector<JDecision> d;
    double adv=0;
    void load(const char* file,const Model& parent,bool train=true) {
        unique_ptr<FILE,decltype(&fclose)> f(fopen(file,"rb"),fclose);
        auto read=[&](auto* a,int n=1) {
            check(f && (!n || fread(a,sizeof(*a),n,f.get())==size_t(n)),"truncated trajectory");
        };
        read(&h);
        check(h.magic==J_TRAJ && h.faction==parent.base.faction && h.model_gen==parent.base.generation &&
              h.diff==3 && (h.winner==1||h.winner==-1) && h.own_vp>=0 && h.own_vp<=500 &&
              h.opp_vp>=0 && h.opp_vp<=500 && h.game_sec>0 && h.n_mac>0 && h.n_mac<=20000 &&
              h.n_mic>=0 && h.n_mic<=100000 && h.n_pt>=0 && h.n_pt<=40000 &&
              h.temp_mac>=.05f && h.temp_gate>=.05f && h.temp_mic>=.05f && h.temp_pt>=.05f &&
              abs(h.total_reward-j_reward(h.winner,h.own_vp,h.opp_vp))<1e-5,"episode metadata");
        m.resize(h.n_mac); u.resize(h.n_mic); p.resize(h.n_pt); owner.resize(h.n_pt);
        read(m.data(),h.n_mac); read(u.data(),h.n_mic); read(p.data(),h.n_pt);
        JSuffix t; read(&t);
        check(t.magic==J_TRAJ && t.sample==int(train) && t.count>=0 && t.count<=100000,"U1 suffix");
        read(owner.data(),h.n_pt); d.resize(t.count); read(d.data(),t.count);
        check(fgetc(f.get())==EOF && !ferror(f.get()),"trailing data");
        float prev=0;
        for(auto& r:m) {
            check(r.t_sec>prev && r.dt>0 && r.n_cands>=0 && r.n_cands<=20 &&
                  r.chosen_ci<r.n_cands && r.chosen_ci>=(r.n_cands?0:-1) &&
                  !(r.gate_mask&~7u) && !(r.gate_taken&~r.gate_mask) &&
                  r.reward==(&r==&m.back()?h.total_reward:0),"macro fields");
            for(int i=0;i<r.n_cands;i++) check(r.cand_idx[i]>=0 && r.cand_idx[i]<=18,"macro class");
            prev=r.t_sec;
        }
        for(auto& r:u) check(r.sq_id>0 && r.dt>0 && r.reward==0 && r.chosen_ord>=0 &&
            r.chosen_ord<12 && (r.ord_mask&(1u<<r.chosen_ord)) && !(r.ord_mask&~4095u),"micro fields");
        int last=-1;
        for(int i=0;i<h.n_pt;i++) {
            auto& r=p[i];
            check(owner[i]>last && owner[i]<h.n_mic && r.t_sec==u[owner[i]].t_sec &&
                  r.n_cands>=1 && r.n_cands<=20 && r.chosen_ci>=0 && r.chosen_ci<r.n_cands &&
                  r.reward==0,"point linkage");
            last=owner[i];
        }
        for(auto& r:d) {
            int k=j_family(r.mask);
            check(k && !(k==7 && h.faction) && r.sid>0 && r.frame>0 && r.frame<=h.n_mac &&
                  r.sec==m[r.frame-1].t_sec && r.x[159]==1 &&
                  (r.action==0?r.status==0:r.action==k && (r.status==2||r.status==3||r.status==5)),
                  "decision linkage");
            for(float x:r.x) check(isfinite(x),"nonfinite input");
        }
    }
};
struct Distribution {
    int head,n;
    double prob[20]{};
};
struct Trace {
    vector<Distribution> rows;
    array<int,5> decisions{};
    Rates kl(const Trace& q,bool all) const {
        check(rows.size()==q.rows.size() && decisions==q.decisions,"KL support");
        Rates result{};
        for(size_t i=0;i<rows.size();++i) {
            auto& a=rows[i]; auto& b=q.rows[i];
            check(a.head==b.head && a.n==b.n,"KL mask");
            if(a.head==4 && !all) continue;
            double d=0;
            for(int j=0;j<a.n;j++) d+=a.prob[j]*log(a.prob[j]/b.prob[j]);
            check(isfinite(d),"nonfinite KL");
            result[a.head]+=max(0.,d);
        }
        for(int j=0;j<5;j++) result[j]/=max(1,decisions[j]);
        return result;
    }
};
struct Macro {
    Coh2MacroCache c;
    float out[MAC_OUT],dy[MAC_OUT],dh[MAC_H];
};
struct Micro {
    Coh2MicroCache c;
    int prev,frame;
    float dy[MIC_OUT],dh[MIC_H];
};
struct Pass {
    const Model& model;
    const Trace* old=nullptr;
    float* grad=nullptr;
    bool verify=false;
    int only=-1; // gradient isolation in numerical test
    Trace policy;
    double loss=0,adv=0;
    void matches(const float* actual,const float* saved,int n) const {
        if(verify) for(int j=0;j<n;j++) check(abs(actual[j]-saved[j])<1.e-5f,"hidden replay mismatch");
    }
    // Each gate is a Bernoulli factor. Sum KL per active frame.
    template<class T>
    double factor(int head,int n,const T* scores,double temp,int choice,float* ds,double& lp) {
        if(n<2) return 0;
        Distribution d{head,n};
        T top=*max_element(scores,scores+n);
        double sum=0;
        for(int j=0;j<n;j++) {
            check(isfinite(scores[j]) && isfinite(temp),"nonfinite score");
            sum+=d.prob[j]=exp(max(-40.,(scores[j]-top)/temp));
        }
        for(int j=0;j<n;j++) d.prob[j]/=sum;
        const double logp=log(d.prob[choice]);
        lp+=logp;
        if(old && (only==-1 || only==head)) {
            const double ratio=d.prob[choice]/old->rows.at(policy.rows.size()).prob[choice];
            double weight=1./max(1,old->decisions[head]);
            const double clipped=clamp(ratio,.82,1.18);
            loss-=min(ratio*adv,clipped*adv)*weight;
            if(grad && ((adv>=0 && ratio<=1.18)||(adv<0 && ratio>=.82))) {
                const double dl=-ratio*adv*weight/temp;
                for(int j=0;j<n;j++) ds[j]=float(dl*((j==choice)-d.prob[j]));
            }
        }
        policy.rows.push_back(d);
        if(head!=3) policy.decisions[head]++;
        return logp;
    }
    void match_log(double lp,float saved) const {
        if(verify) check(abs(lp-saved)<.0002,"behavior logp mismatch");
    }
    void run(const BatchItem& e) {
        const auto* b=&model.base;
        const auto& h=e.h;
        adv=e.adv;
        vector<Macro> m(e.m.size());
        vector<Micro> u(e.u.size());
        unordered_map<int,int> last;
        float zero[MAC_H]{};
        int mi=0,pi=0,di=0;
        for(int f=0;f<int(m.size());f++) {
            const auto& r=e.m[f];
            auto& a=m[f];
            const float* prev=f?m[f-1].c.h_new:zero;
            matches(prev,r.h_in,MAC_H);
            coh2_macro_forward_cache(b,prev,r.x,r.dt,a.out,&a.c);
            float scores[20]{},ds[20]{};
            double lp=0;
            for(int j=0;j<r.n_cands;j++) scores[j]=a.out[r.cand_idx[j]]+r.cand_bias[j];
            factor(0,r.n_cands,scores,h.temp_mac,r.chosen_ci,ds,lp);
            match_log(lp,r.logp_cand);
            for(int j=0;j<r.n_cands;j++) a.dy[r.cand_idx[j]]+=ds[j];
            lp=0;
            if(r.gate_mask) policy.decisions[3]++;
            for(int j=0;j<3;j++) if(r.gate_mask&(1<<j)) {
                constexpr float bias[]={0,-.6f,.25f};
                float z=(a.out[19+j]+bias[j])/h.temp_gate;
                float s[]={0,clamp(z,-20.f,20.f)},g[2]{};
                factor(3,2,s,1.,(r.gate_taken>>j)&1,g,lp);
                if(abs(z)<20) a.dy[19+j]+=g[1]/h.temp_gate;
            }
            match_log(lp,r.logp_gates);
            for(;mi<int(e.u.size()) && e.u[mi].t_sec==r.t_sec;mi++) {
                const auto& s=e.u[mi];
                auto& v=u[mi];
                v.prev=last.count(s.sq_id)?last.at(s.sq_id):-1;
                v.frame=f;
                last[s.sq_id]=mi;
                const float* hin=v.prev<0?zero:u[v.prev].c.h_new;
                matches(hin,s.h_in,MIC_H);
                float x[MIC_IN],out[MIC_OUT];
                copy_n(s.x,MIC_IN,x);
                for(int j=0;j<5;j++) x[31+j]=tanhf(a.out[25+j]);
                matches(x+31,s.x+31,5);
                coh2_micro_forward_cache(b,hin,x,s.dt,out,&v.c);
                int idx[12],n=0,chosen=0;
                for(int j=0;j<12;j++) if(s.ord_mask&(1<<j)) {
                    if(s.chosen_ord==j) chosen=n;
                    idx[n]=j; scores[n++]=out[j]+s.ord_bias[j];
                }
                float g[12]{};
                lp=0;
                factor(1,n,scores,h.temp_mic,chosen,g,lp);
                match_log(lp,s.logp_ord);
                for(int j=0;j<n;j++) v.dy[idx[j]]=g[j];
                if(pi<int(e.p.size()) && e.owner[pi]==mi) {
                    const auto& p=e.p[pi++];
                    matches(v.c.h_new,p.sq_h,MIC_H);
                    Coh2PtCache cache[20];
                    float scale=h.faction?1.f:GYM_SOV_PT_SCALE,dp[20]{};
                    for(int j=0;j<p.n_cands;j++)
                        scores[j]=p.base_sc[j]+scale*coh2_point_score_forward_cache(b,v.c.h_new,p.pf[j],cache+j);
                    lp=0;
                    factor(2,p.n_cands,scores,h.temp_pt,p.chosen_ci,dp,lp);
                    match_log(lp,p.logp_pt);
                    if(grad) for(int j=0;j<p.n_cands;j++)
                        coh2_point_score_backward(b,cache+j,dp[j]*scale,grad,v.dh);
                }
            }
            for(;di<int(e.d.size()) && e.d[di].frame==f+1;di++) {
                auto& row=e.d[di];
                const int k=j_family(row.mask);
                float x[J_DIM];
                copy_n(row.x,J_DIM,x);
                int q=last.count(row.sid)?last.at(row.sid):-1;
                copy_n(a.c.h_new,MAC_H,x);
                copy_n(q<0?zero:u[q].c.h_new,MIC_H,x+MAC_H);
                matches(x,row.x,MAC_H+MIC_H);
                // Include the fixed exploration logit in both PPO and KL.
                double z=j_score(&model.act,k,x)-(sample?1.:0.);
                double s[]={0,clamp(z,-20.,20.)};
                float g[2]{};
                lp=0;
                factor(4,2,s,1.,row.action!=0,g,lp);
                match_log(lp,row.logp);
                if(grad && abs(z)<20) {
                    float* gw=grad+B+(k-1)*J_DIM;
                    const float* w=model.act.w[k-1];
                    for(int j=0;j<J_DIM;j++) gw[j]+=g[1]*x[j];
                    for(int j=0;j<MAC_H;j++) a.dh[j]+=g[1]*w[j];
                    if(q>=0) for(int j=0;j<MIC_H;j++) u[q].dh[j]+=g[1]*w[MAC_H+j];
                }
            }
        }
        check(mi==int(e.u.size()) && pi==int(e.p.size()) && di==int(e.d.size()),"unjoined decision");
        if(!grad) return;
        for(int i=mi-1;i>=0;i--) {
            auto& v=u[i];
            float dh[MIC_H]{},dx[5]{};
            coh2_micro_backward(b,&v.c,v.dy,v.dh,nullptr,grad,dh,dx);
            if(v.prev>=0) for(int j=0;j<MIC_H;j++) u[v.prev].dh[j]+=dh[j];
            for(int j=0;j<5;j++) {
                float t=v.c.raw_x[31+j];
                m[v.frame].dy[25+j]+=dx[j]*(1-t*t);
            }
        }
        for(int i=int(m.size())-1;i>=0;i--) {
            float dh[MAC_H]{};
            auto& v=m[i];
            coh2_macro_backward(b,&v.c,v.dy,v.dh,nullptr,grad,dh);
            if(i) for(int j=0;j<MAC_H;j++) m[i-1].dh[j]+=dh[j];
        }
    }
    bool sample=true;
};

using Batch=vector<BatchItem>;
struct Stats {
    Rates kl{},anchor{};
    int epochs=0,retries=0,projections=0;
};
static double total(const Rates& x) { return accumulate(x.begin(),x.end(),0.); }
static void report(const Stats& st,const Trace& trace) {
    printf("{\"epochs\":%d,\"backtracks\":%d,\"projections\":%d,\"kl\":[",
           st.epochs,st.retries,st.projections);
    for(int j=0;j<5;j++) printf("%s%.12g",j?",":"",st.kl[j]);
    printf("],\"anchor\":[");
    for(int j=0;j<4;j++) printf("%s%.12g",j?",":"",st.anchor[j]);
    printf("],\"counts\":[");
    for(int j=0;j<5;j++) printf("%s%d",j?",":"",trace.decisions[j]);
    printf("]}\n");
}
static Trace evaluate(const Model& a,const Batch& batch,bool verify=false,bool sample=true) {
    Pass pass{a};
    pass.verify=verify; pass.sample=sample;
    for(auto& e:batch) pass.run(e);
    return move(pass.policy);
}
static double lr(int i) {
    return i<MAC_PARAMS?.000025:(i<COH2_BASE_PARAMS?.000045:(i<B?.00010:.0020));
}
static Stats update(const Batch& batch,const Trace& old,const Trace& anchor,const Model& source,Model& current,
                    Adam& state,int epochs=3,double lrScale=1.) {
    Stats stats;
    auto next=make_unique<Model>();
    auto trial=make_unique<Adam>();
    vector<float> g(N),step(N);
    for(int epoch=0;epoch<epochs;epoch++) {
        fill(g.begin(),g.end(),0.f);
        Pass p{current,&old,g.data()};
        for(auto& e:batch) p.run(e);
        check(isfinite(p.loss),"loss");
        *trial=state;
        int t=++trial->step;
        double mscale=1./(1.-pow(.9,t)),vscale=1./(1.-pow(.999,t));
        for(int j=0;j<N;j++) {
            check(isfinite(g[j]),"nonfinite gradient");
            auto& m=trial->m[j]; auto& v=trial->v[j];
            m=.9f*m+.1f*g[j];
            v=.999f*v+.001f*g[j]*g[j];
            step[j]=float(lrScale*lr(j)*m*mscale/(sqrt(v*vscale)+1.e-8));
            check(isfinite(step[j]),"nonfinite Adam");
        }
        bool accepted=false;
        for(double scale=1;scale>=1./128.;scale*=.5) {
            *next=current;
            for(int j=0;j<N;j++) next->at(j)-=float(scale*step[j]);
            Trace q=evaluate(*next,batch);
            auto base=anchor.kl(q,false);
            // A new batch can already be outside the fixed 5B envelope.
            // Step halving alone can never rescue an outward direction there.
            // Project only the original block towards 5B. The local quadratic
            // estimate proposes a scale; the two full KL replays decide.
            if(total(base)>.007) {
                double keep=sqrt(.005/total(base));
                for(int j=0;j<B;j++) {
                    float w=source.base.w[j];
                    next->base.w[j]=float(w+keep*(next->base.w[j]-w));
                }
                q=evaluate(*next,batch);
                base=anchor.kl(q,false);
                stats.projections++;
            }
            auto kl=old.kl(q,true);
            if(total(kl)<=.00999999 && total(base)<=.00999999) {
                current=*next; state=*trial;
                stats.kl=kl; stats.anchor=base; stats.epochs++;
                accepted=true;
                break;
            }
            stats.retries++;
        }
        if(!accepted) break;
    }
    return stats;
}

static void test(const char* path) {
    auto model=make_unique<Model>();
    model->load(path);
    BatchItem e;
    e.h.faction=model->base.faction;
    e.h.temp_gate=.35f; e.h.temp_mac=.65f; e.h.temp_mic=.5f; e.h.temp_pt=.6f;
    e.adv=.7;
    for(int i=0;i<3;i++) {
        GymMacStep m{}; m.dt=1.5f; m.t_sec=2.f+i; m.n_cands=3;
        m.cand_idx[1]=7; m.cand_idx[2]=8; m.gate_mask=7; m.gate_taken=2;
        for(int j=0;j<MAC_IN;j++) m.x[j]=float(sin(.1*j+i)*.6);
        e.m.push_back(m);
        GymMicStep u{}; u.sq_id=7; u.t_sec=m.t_sec; u.dt=m.dt; u.ord_mask=4095;
        for(int j=0;j<MIC_IN;j++) u.x[j]=float(cos(.12*j+i)*.4);
        e.u.push_back(u);
        GymPtStep p{}; p.t_sec=m.t_sec; p.n_cands=2; p.pf[0][2]=1.f; p.pf[1][9]=.4f;
        e.p.push_back(p); e.owner.push_back(i);
        JDecision d{}; d.frame=i+1; d.sid=7; d.x[159]=1; d.mask=3; d.action=1;
        e.d.push_back(d);
    }
    Batch batch{e};
    Trace old=evaluate(*model,batch);
    for(int mode:{4,-1}) {
        vector<float> g(N);
        Pass pass{*model,&old,g.data(),false,mode};
        pass.run(e);
        // Centered numerical differences of the complete recurrent objective.
        // For the tactical-only derivative magnify the tiny initial signal by
        // using double arithmetic for the scalar projection in the objective.
        auto loss=[&](){
            Pass v{*model,&old,nullptr,false,mode}; v.run(e); return v.loss;
        };
        for(auto [begin,end]:vector<pair<int,int>>{{0,MAC_WF*2+MAC_BF*2},
                {MAC_PARAMS,MAC_PARAMS+MIC_WF*2+MIC_BF*2},{COH2_BASE_PARAMS,B},{B,N}}) {
            if(mode==4 && begin==COH2_BASE_PARAMS) continue;
            int site=int(max_element(g.begin()+begin,g.begin()+end,
                [](float x,float y){return abs(x)<abs(y);})-g.begin());
            double analytic=g[site];
            check(abs(analytic)>1e-9,"zero gradient");
            float& w=model->at(site);
            float w0=w,eps=mode==4 && begin<B?.015625f:.0009765625f;
            w=w0+eps; double plus=loss();
            w=w0-eps; double minus=loss();
            w=w0;
            double diff=(plus-minus)/(2.*eps);
            printf("only=%d i=%d analytic=%.10g numeric=%.10g\n",mode,site,analytic,diff);
            check(analytic*diff>0 && abs(diff-analytic)<.035*abs(analytic)+2.e-7,"finite difference");
        }
    }
    auto adam=make_unique<Adam>();
    auto before=make_unique<Model>(*model);
    Stats st=update(batch,old,old,*before,*model,*adam,1);
    check(st.epochs==1 && total(st.kl)>0 && total(st.kl)<=.01 && total(st.anchor)<=.01,"joint trust region");
    for(int i=0;i<5;i++) check(st.kl[i]>0,"missing head change");
    check(memcmp(before->base.w,model->base.w,MAC_PARAMS*4) &&
          memcmp(before->base.w+MAC_PARAMS,model->base.w+MAC_PARAMS,MIC_PARAMS*4) &&
          memcmp(&before->act,&model->act,sizeof(JActions)),"joint step");
    report(st,old);
    *model=*before;
    auto fresh=make_unique<Adam>();
    st=update(batch,old,old,*before,*model,*fresh,1,1e6);
    check(!st.epochs && !fresh->step && st.retries==8 &&
          !memcmp(before.get(),model.get(),sizeof(Model)),"rollback");
}
static void write_new(const char* path,const void* data,size_t n,const Model* model=nullptr) {
    FILE* f=fopen(path,"wbx");
    check(f!=nullptr,"exclusive output");
    bool ok=fwrite(data,n,1,f)==1;
    if(model) ok=ok && fwrite(model->base.w,sizeof(model->base.w),1,f)==1 &&
                       fwrite(&model->act,sizeof(model->act),1,f)==1;
    check(fclose(f)==0 && ok,"output I/O");
}
int main(int argc,char** argv) try {
    if(argc==3 && string(argv[1])=="--test") { test(argv[2]); return 0; }
    auto current=make_unique<Model>();
    if(argc==5 && string(argv[1])=="--verify") {
        current->load(argv[2]);
        Batch b(1);
        bool explore=string(argv[4])=="1";
        b.front().load(argv[3],*current,explore);
        auto out=evaluate(*current,b,true,explore);
        report({},out);
        return 0;
    }
    check(argc>=8 && argc<=70,"anchor parent state|- candidate new_state episodes...");
    auto source=make_unique<Model>();
    source->load(argv[1]); current->load(argv[2]);
    int side=current->base.faction,gen=current->base.generation;
    check(source->base.faction==side && source->base.generation==(side?1599:1591),"5B anchor");
    auto adam=make_unique<Adam>();
    if(string(argv[3])!="-") {
        unique_ptr<FILE,decltype(&fclose)> f(fopen(argv[3],"rb"),fclose);
        check(f && fread(adam.get(),sizeof(Adam),1,f.get())==1 && fgetc(f.get())==EOF &&
              adam->magic==0x31414a55 && adam->gen==gen && adam->side==side && adam->step>=0,"Adam provenance");
        for(int j=0;j<N;j++) check(isfinite(adam->m[j]) && isfinite(adam->v[j]) && adam->v[j]>=0,"Adam finite");
    } else check(gen==source->base.generation,"missing moments");
    Batch batch(argc-6);
    double sum=0;
    for(int i=6;i<argc;i++) {
        auto& e=batch[i-6]; e.load(argv[i],*current); sum+=e.h.total_reward;
    }
    for(auto& e:batch)
        e.adv=(e.h.total_reward-(sum-e.h.total_reward)/(batch.size()-1))/3.9;
    Trace old=evaluate(*current,batch,true);
    Trace baseline=gen==source->base.generation?old:evaluate(*source,batch);
    Stats st=update(batch,old,baseline,*source,*current,*adam);
    if(!st.epochs) st.anchor=baseline.kl(old,false);
    else {
        JHeader h{J_MAGIC,side,gen+1,N};
        adam->gen=h.gen; adam->side=side;
        write_new(argv[4],&h,sizeof(h),current.get());
        write_new(argv[5],adam.get(),sizeof(Adam));
    }
    report(st,old);
    return 0;
} catch(const exception& ex) {
    fprintf(stderr,"joint_ppo: %s\n",ex.what());
    return 2;
}
