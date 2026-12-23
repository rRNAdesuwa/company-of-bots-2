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
    fs::path p5=fs::path(argv[1])/"checkpoints_p5/p5_main";
    for(int side:{0,1}) {
        string host=side?"german":"soviet";
        string version=side?"31681f9fa85c4b6186bc6a3c96a1c594":"53981b4b0955452bb372d97ef73d24ce";
        auto source=p5/host/"versions"/version/"model.bin";
        CHECK(coh2_model_load(source.string().c_str(),&original));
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
                CHECK(tactical.choose(r) && !r.action);
            }
        }
        CHECK(maxError<1.e-5);
        // All seven rows must be selectable through the native policy. This
        // synthetic bias sweep tests wiring, never writes a trained policy.
        for(int k=1;k<=7;k++) {
            JDecision r{}; r.mask=1|(1<<k); r.x[159]=1;
            float& bias=g_actions.w[k-1][159]; float prior=bias;
            bias=2;
            if(k==7 && side) CHECK(!tactical.choose(r));
            else CHECK(tactical.choose(r) && r.action==k && r.logp<0);
            bias=prior;
        }
        for(int mask:{0,1,2,7,257}) {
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
