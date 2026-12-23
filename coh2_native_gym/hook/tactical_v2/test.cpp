#include "gym_engine.h"
#include <cstdarg>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace gym_engine;
namespace fs=std::filesystem;
#define CHECK(x) do {if (!(x)) {std::cerr<<"failed line "<<__LINE__<<" "<<#x<<"\n"; return 1;}} while(0)

static void logLine(const char* fmt,...) {
    va_list args;
    va_start(args,fmt);
    std::vfprintf(stderr,fmt,args);
    va_end(args);
    std::fputc('\n',stderr);
}

int main(int argc,char** argv) {
    // In stream mode Python supplies the exact champion, TTC2 and an isolated output path.
    const bool wire=argc==2 && std::string(argv[1])=="--wire";
    if (argc==1 || wire) {
        if (wire) g_log=logLine;  // one synchronous reply on stdout per Lua request
        std::string line;
        while (std::getline(std::cin,line)) {
            if (line.starts_with("H|")) {
                std::string frame=line+"\n";
                while (std::getline(std::cin,line) && !line.empty()) frame+=line+"\n";
                const auto before=g_macSteps.size();
                auto orders=RunGymStep(frame.c_str());
                CHECK(g_epActive && g_macSteps.size()==before+1);
                std::cout<<orders<<"\n";
                if (wire) continue;
                for (auto& r:g_micSteps) if (r.t_sec==g_lastStepSec)
                    std::cout<<"mask "<<r.sq_id<<" "<<r.ord_mask<<"\n";
            } else if (wire && line.starts_with("END|")) {
                int wt,ot,bd,ud,ok,fail;
                float vp,other,sec;
                CHECK(std::sscanf(line.c_str()+4,"%d|%d|%f|%f|%f|%d|%d|%d|%d",
                      &wt,&ot,&vp,&other,&sec,&bd,&ud,&ok,&fail)==9);
                CHECK(FinishEpisode(wt,ot,vp,other,sec,bd,ud,ok,fail));
                std::cout<<"OK\n";
            } else if (line=="END") {
                CHECK(FinishEpisode(0,0,200,0,g_lastStepSec+1,0,1,1,0));
            } else {
                auto reply=tactical.request(line.c_str());
                CHECK(!reply.empty());
                std::cout<<reply<<"\n";
            }
        }
        return 0;
    }
#ifdef COH2_GYM_TACTICAL
    return 1; // P4 is a wire-mode reference only.
#else
    GymObs o{};
    {
        std::ifstream file(fs::path(argv[1])/"hook/tactical_v2/m1128.txt");
        std::ostringstream stream;
        stream<<file.rdbuf();
        auto frame=stream.str();
        CHECK(ParseObs(frame.c_str(),o));
        CHECK(o.pts.size()==17 && o.bldg_done_mask==29 && o.bldg_eid[0]==180346);
        CHECK(o.buildings[4].eid==180601 && o.bldg_done_cnt==3 && o.units_done_cnt==15);
        for (auto& s:o.own) o.views[s.sq_id]={};
        CHECK(TacticalV2::valid(o));
        TacticalV2 tracker{};
        CHECK(tracker.observe(o));
        o.units_done_cnt=0;
        CHECK(!tracker.observe(o));
        o.units_done_cnt=15;
        o.bldg_done_mask=0;
        CHECK(!TacticalV2::valid(o));
        std::fill_n(o.bldg_eid,5,0);
        CHECK(TacticalV2::valid(o));
        CHECK(!tracker.observe(o));
        g_macSteps.resize(30);
        CHECK(tracker.observe(o));  // valid late HQ destruction
        g_macSteps.clear();
        o.pts.clear();
        CHECK(!TacticalV2::valid(o));
        CHECK(!ParseObs(frame.substr(0,frame.find("|15|948|")).c_str(),o));
        CHECK(!ParseObs((frame+"\nP|3|0|1.0|2.0").c_str(),o));
        CHECK(!ParseObs((frame+"\nQ|1|0."+std::string(512,'0')).c_str(),o));
    }
    o={};
    o.bldg_done_mask=1; o.bldg_eid[0]=100;
    GymOwnSquad s{};
    s.sq_id=9; s.models=5; s.supp=.67f;
    o.own.push_back(s); o.views[9]={};
    o.pts.push_back({3,-1,4,0,42,1});
    g_lastIssuedOp[9]=1; g_lastIssuedArg[9]=42; g_captureOrders[9]={0,0,0,0};
    g_lastTargetPt[9]=7; g_lastIssuedSec[9]=12; g_recover[9]={12,.5f,12};
    o.t_sec=40; o.progress[42]=.2f;
    for (int i=0;i<10;++i) {
        o.t_sec+=1.5f;
        o.views[9].pinned=i%2;
        o.views[9].mg=1;
        CHECK(tactical.observe(o));
        CHECK(tactical.reconcile(9,1,42) && !tactical.reconcile(9,1,99));
        for (int op=2;op<=8;++op) CHECK(tactical.reconcile(9,op,0));
        CHECK(g_lastIssuedOp.at(9)==1 && g_lastIssuedArg.at(9)==42);
        CHECK(g_lastIssuedSec.at(9)==12 && g_lastTargetPt.at(9)==7);
        CHECK(g_captureOrders.count(9) && g_recover.count(9));
    }
    CHECK(tactical.reconcile(9,9,0) && g_captureOrders.empty() &&
          !g_lastTargetPt.count(9) && !g_recover.count(9));
    o.own.clear(); o.views.clear();
    CHECK(tactical.observe(o) && !tactical.reconcile(9,9,0));
    TacticalV2::Decision d{};
    d.mask=255; d.x[156]=1; tactical.head.temp=1;
    CHECK(tactical.choose(d) && d.action==0 && std::abs(d.logp+std::log(8.))<1e-6);
    tactical.model.w[7][156]=2;
    CHECK(tactical.choose(d) && d.action==7);
    d.mask=2;
    CHECK(!tactical.choose(d));
    Coh2LnnMoeModel base{};
    CHECK(coh2_model_load((fs::path(argv[1])/"checkpoints_sov_d3_unsat_20261215_120759/best_soviet_lnn_moe.bin").string().c_str(),&base) && base.generation==1587);
    CHECK(coh2_model_load((fs::path(argv[1])/"checkpoints_ost_d3_duel_r5_20261216_021816_400/ostheer_lnn_moe.bin").string().c_str(),&base) && base.generation==1595);
    const auto p5=fs::path(argv[1])/"checkpoints_p5/p5_main";
    CHECK(coh2_model_load((p5/"soviet/versions/53981b4b0955452bb372d97ef73d24ce/model.bin").string().c_str(),&base)
          && base.faction==0 && base.generation==1591);
    CHECK(coh2_model_load((p5/"german/versions/31681f9fa85c4b6186bc6a3c96a1c594/model.bin").string().c_str(),&base)
          && base.faction==1 && base.generation==1599);
#endif
}
