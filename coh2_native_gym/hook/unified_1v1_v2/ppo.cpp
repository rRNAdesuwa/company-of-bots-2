// One joint PPO update. C11 CfC/MoE differentiation with native C++ storage.
// Policy order in reports: macro, micro, point, gates, conditional tactics.
#include <algorithm>
#include <array>
#include <charconv>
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
static_assert(B==97961 && sizeof(JDecision)==804 && sizeof(GymTrajHeader)==128);
static void check(bool ok,const char* msg) { if(!ok) throw runtime_error(msg); }
struct Model {
    Coh2LnnMoeModel base{};
    JActions act{};
    float& at(int i) { return i<B?base.w[i]:act.w[(i-B)/J_DIM][(i-B)%J_DIM]; }
    void load(const char* file) { check(j_load(file,&base,&act),"bad U1 policy"); }
};
struct Adam {
    int magic=0x32414a55,side=0,gen=0,step=0;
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
            check(j_allowed(k,h.faction) && r.sid>0 && r.frame>0 && r.frame<=h.n_mac &&
                  r.sec==m[r.frame-1].t_sec && r.x[159]==1 &&
                  (r.action==0?r.status==0:r.action==k && (r.status==2||r.status==3||r.status==5)),
                  "decision linkage");
            for(float x:r.x) check(isfinite(x),"nonfinite input");
        }
    }
};
struct Distribution {
    int head,n,family;
    double prob[20]{};
};
struct Trace {
    vector<Distribution> rows;
    array<int,5> decisions{};
    // Four inherited factors only. Each conditional Bernoulli family has
    // its own step trust region, including rare engineering decisions.
    Rates trunk(const Trace& q) const {
        check(rows.size()==q.rows.size() && decisions==q.decisions,"KL support");
        Rates result{};
        for(size_t i=0;i<rows.size();++i) {
            auto& a=rows[i]; auto& b=q.rows[i];
            check(a.head==b.head && a.n==b.n && a.family==b.family,"KL mask");
            if(a.head==4) continue;
            result[a.head]+=divergence(a,b);
        }
        for(int j=0;j<4;j++) result[j]/=max(1,decisions[j]);
        return result;
    }
    static double divergence(const Distribution& a,const Distribution& b) {
        double d=0;
        for(int j=0;j<a.n;j++) d+=a.prob[j]*log(a.prob[j]/b.prob[j]);
        check(isfinite(d),"nonfinite KL");
        return max(0.,d);
    }
    struct Movement {
        int count=0;
        double step=0,before=0,after=0,absolute=0;
        int positiveBefore=0,positiveAfter=0;
        int support[2]{},previous[2]{},lost[2]{};
        bool collapse() const {
            // Both modes, all families. Do not pin a single observation.
            // On a new batch the parent may already exceed the bound.
            for(int i=0;i<2;i++)
                if(support[i]>=2 && lost[i]>max(previous[i],support[i]/2)) return true;
            return false;
        }
    };
    using Moves=array<Movement,J_HEADS>;
    Moves movement(const Trace& q,const Trace* reference=nullptr) const {
        Moves out{};
        for(size_t i=0;i<rows.size();++i) if(rows[i].head==4) {
            auto &a=rows[i], &b=q.rows.at(i);
            check(a.family>0 && a.family<=J_HEADS && b.family==a.family,"family");
            auto& m=out[a.family-1];
            const int from=a.prob[1]>a.prob[0],to=b.prob[1]>b.prob[0];
            m.positiveBefore+=from; m.positiveAfter+=to;
            if(reference) {
                const auto& r=reference->rows.at(i);
                check(r.head==4 && r.family==a.family,"reference mask");
                const int mode=r.prob[1]>r.prob[0];
                m.support[mode]++;
                m.previous[mode]+=from!=mode;
                m.lost[mode]+=to!=mode;
            }
            m.count++; m.step+=divergence(a,b);
            m.before+=a.prob[1]; m.after+=b.prob[1];
            m.absolute+=abs(a.prob[1]-b.prob[1]);
        }
        for(auto& m:out) if(m.count) {
            m.step/=m.count; m.before/=m.count; m.after/=m.count; m.absolute/=m.count;
        }
        return out;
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
    double factor(int head,int n,const T* scores,double temp,int choice,float* ds,double& lp,int family=0) {
        if(n<2) return 0;
        Distribution d{head,n,family};
        T top=*max_element(scores,scores+n);
        double sum=0;
        for(int j=0;j<n;j++) {
            check(isfinite(scores[j]) && isfinite(temp),"nonfinite score");
            sum+=d.prob[j]=exp(max(-40.,(scores[j]-top)/temp));
        }
        for(int j=0;j<n;j++) d.prob[j]/=sum;
        if(checkGreedy) check(choice==max_element(scores,scores+n)-scores,"greedy choice mismatch");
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
            // A fight can yield many correlated decisions with one terminal
            // return. Regularize the live Bernoulli distribution symmetrically.
            // There is no tactical anchor or reward for issuing a command.
            if(head==4) {
                constexpr double beta=.04;
                double elog=0;
                for(int j=0;j<n;j++) elog+=d.prob[j]*log(d.prob[j]);
                loss+=beta*weight*elog;
                if(grad) for(int j=0;j<n;j++)
                    ds[j]+=float(beta*weight/temp*d.prob[j]*(log(d.prob[j])-elog));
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
                double z=j_score(&model.act,k,x);
                double s[]={0,clamp(z,-20.,20.)};
                float g[2]{};
                lp=0;
                factor(4,2,s,1.,row.action!=0,g,lp,k);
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
    bool checkGreedy=false;
};

using Batch=vector<BatchItem>;
struct Stats {
    Rates kl{},anchor{},initial{};
    double limit=.01, peak=0.;
    Trace::Moves moves{};
    int epochs=0,retries=0,projections=0,greedyRetries=0;
    bool guarded=false;
};
static double total(const Rates& x) { return accumulate(x.begin(),x.end(),0.); }
static void report(const Stats& st,const Trace& trace) {
    printf("{\"epochs\":%d,\"backtracks\":%d,\"projections\":%d,\"kl\":[",
           st.epochs,st.retries,st.projections);
    for(int j=0;j<5;j++) printf("%s%.12g",j?",":"",st.kl[j]);
    printf("],\"anchor\":[");
    for(int j=0;j<5;j++) printf("%s%.12g",j?",":"",st.anchor[j]);
    printf("],\"backbone_anchor_kl\":%.17g,\"peak_trial_anchor\":%.12g,\"parent_anchor\":[",st.limit,st.peak);
    for(int j=0;j<5;j++) printf("%s%.12g",j?",":"",st.initial[j]);
    printf("],\"greedy_reference\":%s,\"greedy_backtracks\":%d,\"counts\":[",
           st.guarded?"true":"false",st.greedyRetries);
    for(int j=0;j<5;j++) printf("%s%d",j?",":"",trace.decisions[j]);
    printf("],\"tactics\":[");
    for(int j=0;j<J_HEADS;j++) {
        const auto& m=st.moves[j];
        printf("%s{\"n\":%d,\"step\":%.12g,\"before\":%.12g,\"after\":%.12g,\"mean_abs\":%.12g,"
               "\"greedy_before\":%d,\"greedy_after\":%d,\"reference\":[%d,%d],"
               "\"disagree_before\":[%d,%d],\"disagree_after\":[%d,%d]}",
               j?",":"",m.count,m.step,m.before,m.after,m.absolute,m.positiveBefore,m.positiveAfter,
               m.support[0],m.support[1],m.previous[0],m.previous[1],m.lost[0],m.lost[1]);
    }
    printf("]}\n");
}
static Trace evaluate(const Model& a,const Batch& batch,bool verify=false,bool sample=true) {
    Pass pass{a};
    pass.verify=verify; pass.checkGreedy=verify && !sample;
    for(auto& e:batch) pass.run(e);
    return move(pass.policy);
}
static double lr(int i) {
    // Slow common movement/combat logits. Retain the faster cold start
    // for rare purchases and mine placements.
    if(i>=B) {
        int k=1+(i-B)/J_DIM;
        if(k==2 || k==6 || k==23 || k==24) return .00125;
    }
    return i<MAC_PARAMS?.000025:(i<COH2_BASE_PARAMS?.000045:
           (i<B?.00010:(i<B+7*J_DIM?.0020:.0080)));
}
static Stats update(const Batch& batch,const Trace& old,const Trace& anchor,const Model& source,Model& current,
                    Adam& state,int epochs=3,double lrScale=1.,double limit=.01,const Trace* reference=nullptr) {
    Stats stats;
    stats.guarded=reference!=nullptr;
    stats.moves=old.movement(old,reference);
    stats.limit=limit;
    stats.initial=anchor.trunk(old);
    // Legacy projection begins at 70% of the joint anchor budget.
    // The parent-to-child step and conditional family limits are independent.
    const double trigger=limit==.01?.007:.7*limit;
    const double target=.5*limit;
    auto next=make_unique<Model>();
    auto trial=make_unique<Adam>();
    vector<float> g(N),step(N);
    array<bool,J_HEADS> sampled{};
    for(const auto& r:old.rows) if(r.head==4) {
        check(r.family>0 && r.family<=J_HEADS,"invalid family");
        sampled[r.family-1]=true;
    }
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
        double scale=1.;
        array<double,J_HEADS> rowScale;
        rowScale.fill(1.);
        for(int attempt=0;attempt<8;attempt++) {
            *next=current;
            for(int j=0;j<N;j++) {
                // No samples means no measurable conditional KL. Let Adam
                // moments decay, but do not apply their drift to an unseen row.
                if(j>=B && !sampled[(j-B)/J_DIM]) continue;
                double s=j<B?scale:rowScale[(j-B)/J_DIM];
                next->at(j)-=float(s*step[j]);
            }
            Trace q=evaluate(*next,batch);
            auto base=anchor.trunk(q);
            stats.peak=max(stats.peak,total(base));
            if(total(base)>trigger) {
                double keep=sqrt(target/total(base));
                for(int j=0;j<B;j++) {
                    float w=source.base.w[j];
                    next->at(j)=float(w+keep*(next->at(j)-w));
                }
                q=evaluate(*next,batch);
                base=anchor.trunk(q);
                stats.projections++;
            }
            auto kl=old.trunk(q);
            auto moves=old.movement(q,reference);
            bool trunkOK=total(kl)<=.00999999 && total(base)<=limit*.999999;
            bool ok=trunkOK, cliff=false;
            for(int j=0;j<J_HEADS;j++) {
                const bool flip=moves[j].collapse();
                cliff|=flip;
                if(flip || moves[j].step>.02499999) {
                    rowScale[j]*=.5;
                    ok=false;
                }
            }
            // The shared recurrent state can move a logit across zero too.
            if(!trunkOK || cliff) scale*=.5;
            stats.greedyRetries+=cliff;
            if(ok) {
                current=*next; state=*trial;
                stats.kl=kl; stats.anchor=base; stats.moves=moves; stats.epochs++;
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
        for(int k=1;k<=J_HEADS;k++) if(j_allowed(k,e.h.faction)) {
            d.mask=1|(1<<k); d.action=k;
            for(int j=160;j<J_DIM;j++) d.x[j]=float(j-159)/24;
            e.d.push_back(d);
        }
    }
    Batch batch{e};
    Trace old=evaluate(*model,batch);
    auto det=evaluate(*model,batch,false,false);
    check(old.decisions==det.decisions && old.rows.size()==det.rows.size(),"policy support");
    for(size_t i=0;i<old.rows.size();i++) {
        auto& x=old.rows[i]; auto& y=det.rows[i];
        check(x.head==y.head && x.family==y.family && x.n==y.n &&
              equal(x.prob,x.prob+x.n,y.prob),"train/eval probabilities");
    }
    // A tiny KL can hide a complete greedy reversal, in either direction.
    for(int k=1;k<=J_HEADS;k++) for(int sign:{1,-1}) {
        Trace ref,q;
        double p=.5+.001*sign;
        for(int i=0;i<4;i++) {
            ref.rows.push_back({4,2,k,{1-p,p}});
            q.rows.push_back({4,2,k,{p,1-p}});
        }
        auto move=ref.movement(q,&ref)[k-1];
        check(move.step<.00001 && move.collapse(),"greedy cliff");
        check(!q.movement(q,&ref)[k-1].collapse(),"preexisting drift");
        q.rows[0]=q.rows[1]=ref.rows[0];
        check(!ref.movement(q,&ref)[k-1].collapse(),"partial turnover");
        check(!q.movement(ref,&ref)[k-1].collapse(),"allow recovery");
    }
    for(int mode:{4,-1}) {
        vector<float> g(N);
        Pass pass{*model,&old,g.data(),false,mode};
        pass.run(e);
        for(int k=1;k<=J_HEADS;k++) if(j_allowed(k,e.h.faction))
            for(int j=160;j<J_DIM;j++) check(abs(g[B+(k-1)*J_DIM+j])>1.e-10,"extension gradient");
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
    for(int i=0;i<4;i++) check(st.kl[i]>0,"missing trunk change");
    for(auto& m:st.moves) if(m.count) check(m.step>0 && m.step<=.025,"family step");
    check(memcmp(before->base.w,model->base.w,MAC_PARAMS*4) &&
          memcmp(before->base.w+MAC_PARAMS,model->base.w+MAC_PARAMS,MIC_PARAMS*4) &&
          memcmp(&before->act,&model->act,sizeof(JActions)),"joint step");
    report(st,old);
    // On the same recurrent batch, compare a legacy step and a wider
    // cumulative budget. A wider anchor must never relax the step cap.
    auto wide=make_unique<Model>(*before);
    auto moments=make_unique<Adam>();
    bool crossedLegacy=false;
    for(int i=0;i<24;i++) {
        auto prior=evaluate(*wide,batch);
        auto legacy=make_unique<Model>(*wide);
        auto legacyMoments=make_unique<Adam>(*moments);
        auto strict=update(batch,prior,old,*before,*legacy,*legacyMoments,1);
        auto relaxed=update(batch,prior,old,*before,*wide,*moments,1,1.,.04);
        check(relaxed.epochs==1 && total(relaxed.kl)<=.01 && total(relaxed.anchor)<=.04,"relaxed step");
        if(total(relaxed.anchor)>.01) {
            check(strict.projections && total(strict.anchor)<=.01,"legacy projection");
            printf("wide_anchor=%.8f step=%.8f legacy_anchor=%.8f\n",total(relaxed.anchor),total(relaxed.kl),total(strict.anchor));
            crossedLegacy=true;
            break;
        }
    }
    check(crossedLegacy,"configurable backbone anchor");
    // Real recurrent pass, Adam and trust regions, with positive advantage.
    // Deliberately force trunk projection so an accidental global projection
    // fails even if the small normal update never hits the trunk bound.
    auto learner=make_unique<Model>(*before);
    auto positive=make_unique<Adam>();
    auto fixed=make_unique<Model>(*before);
    const int k=e.h.faction?20:18;
    fixed->act.w[k-1][159]=-2.3f;
    *learner=*fixed;
    Batch pos=batch;
    auto& rows=pos.front().d;
    rows.erase(remove_if(rows.begin(),rows.end(),[&](auto& d){return d.action!=k;}),rows.end());
    // Re-use real nonzero moments from an all-head batch on a sparse
    // batch. The missing rows must remain byte-identical across epochs.
    auto sparse=make_unique<Model>(*model);
    auto prior=evaluate(*sparse,pos);
    check(adam->m[B+5*J_DIM+159]!=0,"repair missing previous momentum");
    auto partial=update(pos,prior,prior,*model,*sparse,*adam,2);
    check(partial.epochs && !partial.moves[5].count && partial.moves[k-1].step>0,"sparse PPO");
    for(int row=0;row<J_HEADS;row++) if(row!=k-1)
        check(!memcmp(sparse->act.w[row],model->act.w[row],J_DIM*sizeof(float)),"unseen row drift");
    printf("unsampled_rows=%d drift=0 sampled_family=%d\n",J_HEADS-1,k);
    auto anchor=evaluate(*fixed,pos);
    double start=anchor.rows.back().prob[1],end=start,maxStep=0;
    int crossed=0,projected=0;
    for(int i=1;i<=16;i++) {
        auto prev=evaluate(*learner,pos);
        auto s=update(pos,prev,anchor,*fixed,*learner,*positive,1);
        check(s.epochs && total(s.anchor)<=.01 && total(s.kl)<=.01,"tactical progress");
        projected+=s.projections;
        maxStep=max(maxStep,s.moves[k-1].step);
        auto det=evaluate(*learner,pos,false,false);
        end=1;
        bool took=true;
        for(auto& r:det.rows) if(r.head==4) {
            end=min(end,r.prob[1]);
            took &= j_greedy(k,log(r.prob[1]/r.prob[0]))==k;
        }
        if(took && !crossed) crossed=i;
        if(crossed) check(took,"greedy fell back");
        if(crossed && i>=crossed+2) break;
    }
    printf("family=%d begin=%.6f crossed=%d end=%.6f peak_step=%.8f projections=%d\n",k,start,crossed,end,maxStep,projected);
    check(start<.1 && crossed && crossed<=14 && end>.5 && projected && maxStep<=.025,"greedy crossing");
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
    // Match the host game's non-FMA CRT math. A single ULP of tanhf/expf
    // divergence can grow over thousands of recurrent steps. Keep the
    // original state and log-probability checks, including in --verify.
    _set_FMA3_enable(0);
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
    double limit=.01;
    if(argc>=3 && string(argv[1])=="--backbone-anchor-kl") {
        const char *v=argv[2], *end=v+strlen(v);
        auto parsed=from_chars(v,end,limit);
        check(parsed.ec==errc{} && parsed.ptr==end && isfinite(limit) && limit>0,
              "invalid backbone anchor KL");
        argc-=2; argv+=2;
    }
    const char* referencePath=nullptr;
    if(argc>=3 && string(argv[1])=="--greedy-reference") {
        referencePath=argv[2]; argc-=2; argv+=2;
    }
    check(argc>=8 && argc<=70,"[--backbone-anchor-kl K] [--greedy-reference BIN] anchor parent state|- candidate new_state episodes...");
    auto source=make_unique<Model>();
    source->load(argv[1]); current->load(argv[2]);
    int side=current->base.faction,gen=current->base.generation;
    check(source->base.faction==side && source->base.generation==(side?1645:1639),"U1V1 anchor");
    auto adam=make_unique<Adam>();
    if(string(argv[3])!="-") {
        unique_ptr<FILE,decltype(&fclose)> f(fopen(argv[3],"rb"),fclose);
        check(f && fread(adam.get(),sizeof(Adam),1,f.get())==1 && fgetc(f.get())==EOF &&
              adam->magic==0x32414a55 && adam->gen==gen && adam->side==side && adam->step>=0,"Adam provenance");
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
    Trace reference;
    if(referencePath) {
        auto ref=make_unique<Model>();
        ref->load(referencePath);
        check(ref->base.faction==side && ref->base.generation<=gen,"greedy reference provenance");
        reference=evaluate(*ref,batch);
    }
    Stats st=update(batch,old,baseline,*source,*current,*adam,batch.size()<9?1:3,1.,limit,
                    referencePath?&reference:nullptr);
    if(!st.epochs) st.anchor=baseline.trunk(old);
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
