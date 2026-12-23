// Feed synthetic R6 frames into the very same policy and V6 writer as the bridge.
// This target has no game bootstrap, process control, or Lua registration.
#include "gym_engine.h"
#include <iostream>
using namespace gym_engine;

int main() {
    static_assert(MAC_IN==GYM_MAC_IN && MAC_H==GYM_MAC_H);
    static_assert(MIC_IN==GYM_MIC_IN && MIC_H==GYM_MIC_H && PT_FEAT==GYM_PT_FEAT);
    std::string obs,line;
    while(std::getline(std::cin,line)) {
        if(line.empty()) {
            RunGymStep<>(obs.c_str());
            if(wire.failed) return 3;
            obs.clear();
        } else {
            if (!obs.empty()) obs+="\n";
            obs+=line;
        }
    }
    if(!obs.empty() || wire.seq<2 || int(g_macSteps.size())!=wire.seq || g_micSteps.empty()) return 4;
    for(const auto& s:g_micSteps) if(s.sq_id!=50001) return 5;
    if(!FinishEpisode(0,0,456,0,g_lastStepSec,0,0,1,0)) return 6;
    std::cout<<wire.seq<<" "<<g_micSteps.size()<<" "<<g_ptSteps.size()<<"\n";
}
