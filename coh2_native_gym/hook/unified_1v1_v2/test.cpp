#include "gym_engine.h"
#include <chrono>
#include <filesystem>
#include <iostream>
using namespace gym_engine;
using namespace std;
namespace fs=std::filesystem;
#define CHECK(x) do {if(!(x)){cerr<<"failed line "<<__LINE__<<" "<<#x<<"\n";return 1;}}while(0)
static Coh2LnnMoeModel original;
static double maxError=0;
static void compare(const float* x,const float* y,int n) {
    for(int j=0;j<n;j++) {
        if(!isfinite(x[j])||!isfinite(y[j])) abort();
        maxError=max(maxError,abs(double(x[j])-y[j]));
    }
}
int main(int argc,char** argv) {
    _set_FMA3_enable(0);
    CHECK(argc==2);
    if(string(argv[1])=="--wire") {
        string line;
        while(getline(cin,line)) {
            if(line.starts_with("R1|")) {
                string frame=line;
                while(getline(cin,line)&&!line.empty()) frame+="\n"+line;
                size_t count=g_macSteps.size();
                string cmd=RunGymStep(frame.c_str());
                CHECK(g_epActive && !wire.failed && g_macSteps.size()==count+1);
                cout<<cmd<<endl;
            } else if(line.starts_with("END|")) {
                int win,ok,fail,buildings,units; float own,enemy,sec;
                CHECK(sscanf(line.c_str(),"END|%d|%f|%f|%f|%d|%d|%d|%d",&win,&own,&enemy,&sec,
                             &buildings,&units,&ok,&fail)==8);
                CHECK(FinishEpisode(win,0,own,enemy,sec,buildings,units,ok,fail));
                cout<<"OK"<<endl;
            } else {
                string reply=tactical.request(line.c_str());
                CHECK(!reply.empty()); cout<<reply<<endl;
            }
        }
        return 0;
    }
    g_lastStepSec=20.f;
    tactical.actors.insert(17);
    g_faction=COH2_FAC_GERMAN;
    g_home.snareUntil[17]=41.f;
    CHECK(!tactical.reconcile(42,11,0) && !tactical.reconcile(17,11,2));
    CHECK(tactical.reconcile(17,9,0) && g_home.snareUntil.at(17)==41.f);
    g_lastStepSec=21.5f;
    CHECK(!tactical.reconcile(17,11,0) && g_home.snareUntil.at(17)==41.f);
    g_lastStepSec=20.f;
    g_faction=COH2_FAC_SOVIET;
    CHECK(!tactical.reconcile(17,11,0) && g_home.snareUntil.at(17)==41.f);
    g_faction=COH2_FAC_GERMAN;
    CHECK(tactical.reconcile(17,11,0) && !g_home.snareUntil.count(17));
    CHECK(!tactical.reconcile(17,11,0));
    {
        GymObs o{};
        o.t_sec=20.f; o.bldg_done_mask=3; o.phase_done_mask=4; o.muni=130.f;
        GymOwnSquad gren{};
        gren.uidx=1; gren.sq_id=17; gren.models=4; gren.hp_frac=1.f;
        o.own.push_back(gren);
        GymEnemySquad car{};
        car.is_veh=1; car.x=34.f; o.en.push_back(car);
        CHECK(!tactical.closeArmor(o));
        o.en[0].x=33.f;
        CHECK(tactical.closeArmor(o));
        g_home.snareUntil[17]=21.f;
        CHECK(!tactical.closeArmor(o));
        g_home.snareUntil.erase(17);
        o.own[0].retreating=1;
        CHECK(!tactical.closeArmor(o));
        o.own[0].retreating=0;
        g_faction=COH2_FAC_SOVIET;
        CHECK(!tactical.closeArmor(o));
        g_faction=COH2_FAC_GERMAN;
        int ammo=130;
        g_cmdBuf.clear();
        Equipment(o,false,0,ammo,tactical.closeArmor(o));
        CHECK(ammo==130 && g_cmdBuf.empty());
        Equipment(o,false,0,ammo,false);
        CHECK(ammo==70 && !g_cmdBuf.empty());
        g_cmdBuf.clear();
        auto pg=gren;
        pg.uidx=5; pg.sq_id=18; o.own.push_back(pg);
        ammo=130;
        Equipment(o,false,0,ammo,tactical.closeArmor(o));
        CHECK(ammo==30 && g_cmdBuf.find("SQUPG|18|5;")!=std::string::npos);
        g_cmdBuf.clear();
    }
    CHECK(!tactical.reconcile(42,10,11168) && !tactical.reconcile(17,10,0));
    CHECK(tactical.reconcile(17,10,11168) && tactical.blocked(17,11168,31.99f));
    CHECK(!tactical.blocked(42,11168,21.f) && !tactical.blocked(17,11287,21.f));
    g_lastStepSec=26.f;
    CHECK(tactical.reconcile(17,10,11168) && !tactical.blocked(17,11168,32.f));
    CHECK(tactical.reconcile(17,10,11287) && tactical.blocked(17,11287,32.f));
    GymObs tick{}; tick.t_sec=32.f; tactical.observe(tick);
    CHECK(tactical.denied.size()==1);
    tactical.begin(false);
    CHECK(tactical.denied.empty());
    g_lastStepSec=0.f;
    fs::path inputs=fs::path(argv[1]);
    for(int side:{0,1}) {
        string host=side?"german":"soviet";
        auto source=inputs/(host+".v1");
        FILE* f=fopen(source.string().c_str(),"rb"); JHeader h; float priorW[7][160];
        CHECK(f && fread(&h,sizeof h,1,f)==1 && h.magic==0x31563155 && h.count==99081 && h.side==side);
        CHECK(fread(original.w,sizeof original.w,1,f)==1 && fread(priorW,sizeof priorW,1,f)==1);
        CHECK(fgetc(f)==EOF && !fclose(f)); original.generation=h.gen; original.faction=h.side;
        CHECK(!j_load(source.string().c_str(),&g_model,&g_actions));
        CHECK(j_load((host+".bin").c_str(),&g_model,&g_actions));
        CHECK(!memcmp(original.w,g_model.w,sizeof(original.w)) && original.generation==g_model.generation);
        g_explore=false; g_faction=side;
        Coh2MacroState a{},b{};
        Coh2MicroState c{},d{};
        float x[MAC_IN],y[MIC_IN],pt[16],o[30],v[30];
        for(int i=0;i<256;i++) {
            for(int j=0;j<MAC_IN;j++) x[j]=float(sin(i*.05+j*.17)*3.5);
            for(int j=0;j<MIC_IN;j++) y[j]=float(cos(i*.22+j)*2);
            for(int j=0;j<16;j++) pt[j]=float(sin(i+j));
            float dt=i%10+.1f;
            coh2_macro_step(&original,&a,x,dt,o,nullptr);
            coh2_macro_step(&g_model,&b,x,dt,v,nullptr);
            compare(o,v,MAC_OUT); compare(a.h,b.h,MAC_H);
            coh2_micro_step(&original,&c,y,dt,o,nullptr);
            coh2_micro_step(&g_model,&d,y,dt,v,nullptr);
            compare(o,v,MIC_OUT); compare(c.h,d.h,MIC_H);
            o[0]=coh2_point_score_residual(&original,c.h,pt);
            v[0]=coh2_point_score_residual(&g_model,d.h,pt);
            compare(o,v,1);
            for(int k=1;k<=(side?6:7);k++) {
                JDecision r{}; r.mask=1|(1<<k); r.x[159]=1;
                copy_n(b.h,64,r.x); copy_n(d.h,44,r.x+64);
                for(int j=108;j<J_DIM;j++) if(j!=159 && j!=178 && j!=179) r.x[j]=float(sin(i+j*.5));
                // Compare the unmodified V1 inputs before enabling the two
                // calibrated repair observations. Test both effects below.
                if(k==6) r.x[166]=r.x[168]=0.f;
                CHECK(tactical.choose(r));
                double before=0;
                for(int j=0;j<160;j++) before+=double(priorW[k-1][j])*r.x[j];
                CHECK(before==j_score(&g_actions,k,r.x) && r.action==(before>0?k:0));
                if(k==6) for(int flags=1;flags<=3;flags++) {
                    JDecision damaged{};
                    damaged.mask=r.mask;
                    copy_n(r.x,J_DIM,damaged.x);
                    damaged.x[166]=float(flags&1);
                    damaged.x[168]=float(flags>>1);
                    const double expected=before+double(.65f)*damaged.x[166]+double(.55f)*damaged.x[168];
                    CHECK(tactical.choose(damaged));
                    CHECK(expected==j_score(&g_actions,k,damaged.x) && damaged.action==(expected>0?k:0));
                }
            }
        }
        CHECK(maxError==0);
        for(int k=8;k<=J_HEADS;k++) if(j_allowed(k,side)) {
            JDecision r{}; r.mask=1|(1<<k); r.x[159]=1;
            CHECK(tactical.choose(r) && !r.action);
            g_explore=true;
            double p=1./(1.+exp(-j_score(&g_actions,k,r.x)));
            CHECK(p>=.03 && p<.5);
            CHECK(tactical.choose(r) && abs(exp(r.logp)-(r.action?p:1-p))<1e-6);
            if(k==23) {
                CHECK(abs(p-.26)<1e-6);
                r.x[119]=1; r.x[176]=1;
                CHECK(j_score(&g_actions,k,r.x)>-.41);
            }
            g_explore=false;
        }
        // Check all legal Bernoulli heads on both sides of the greedy tie.
        // The action can differ. Its saved likelihood must use the same odds.
        for(int k=1;k<=J_HEADS;k++) if(j_allowed(k,side)) {
            float& bias=g_actions.w[k-1][159]; float prior=bias;
            for(float z:{-25.f,-.001f,0.f,.001f,.6f,25.f}) {
                JDecision r{}; r.mask=1|(1<<k); r.x[159]=1;
                bias=z;
                const double p=1./(1.+exp(-clamp(double(z),-20.,20.)));
                for(bool sampling:{true,false}) {
                    g_explore=sampling;
                    auto rng=g_rngState;
                    auto preview=tactical.budget(r);
                    if(k==8 || k==9 || k==11 || k==13 || k==14)
                        CHECK(preview==(z>0?"1":"0"));
                    else CHECK(preview.empty());
                    CHECK(g_rngState==rng && tactical.choose(r));
                    CHECK(abs(exp(r.logp)-(r.action?p:1-p))<1.e-6);
                    if(!sampling) CHECK(g_rngState==rng && r.action==(z>0?k:0));
                }
            }
            bias=prior;
        }
        for(bool sampling:{true,false}) {
            float lp=0;
            float logits[]={-.4f,.2f,.2f};
            for(float temp:{.65f,.50f,.60f}) {
                int j=SampleSoftmax(logits,3,temp,sampling,&lp);
                CHECK(sampling || j==1);
                double low=exp(double(logits[0]-logits[1])/temp);
                CHECK(abs(exp(lp)-(j==0?low:1.)/(2.+low))<1.e-6);
            }
            bool take=SampleBernoulli(0.f,.35f,sampling,&lp);
            CHECK((sampling || !take) && abs(exp(lp)-.5)<1.e-6);
        }
        // All allowed rows must be selectable through the native policy. This
        // synthetic bias sweep tests wiring, never writes a trained policy.
        for(int k=1;k<=J_HEADS;k++) {
            JDecision r{}; r.mask=1|(1<<k); r.x[159]=1;
            float& bias=g_actions.w[k-1][159]; float prior=bias;
            bias=2;
            if(!j_allowed(k,side)) CHECK(!tactical.choose(r));
            else CHECK(tactical.choose(r) && r.action==k && r.logp<0);
            bias=prior;
        }
        for(int mask:{0,1,2,7,33554433}) {
            JDecision r{}; r.mask=mask;
            CHECK(!tactical.choose(r));
        }
        // Single policy call, excluding world queries, candidate search and I/O.
        auto start=chrono::steady_clock::now();
        double acc=0;
        for(int i=0;i<5000;i++) {
            x[0]=float(i%11)/10;
            coh2_macro_step(&g_model,&b,x,1.5f,v,nullptr); acc+=v[i%30];
            coh2_micro_step(&g_model,&d,y,1.5f,v,nullptr); acc+=v[i%16];
            for(int j=0;j<20;j++) {
                pt[0]=j*.05f;
                acc+=coh2_point_score_residual(&g_model,d.h,pt);
            }
            JDecision r{}; r.mask=3; r.x[159]=1;
            copy_n(b.h,64,r.x); copy_n(d.h,44,r.x+64);
            CHECK(tactical.choose(r)); acc+=r.logp;
        }
        double ms=chrono::duration<double,milli>(chrono::steady_clock::now()-start).count()/5000;
        cout<<host<<" max_error="<<maxError<<" mean_ms="<<ms<<" checksum="<<acc<<endl;
        CHECK(ms<.5 && isfinite(acc));
    }
    return 0;
}
