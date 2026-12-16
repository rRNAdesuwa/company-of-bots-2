#pragma once
#include "gym_engine.h"

struct GymEnd {
    int winner, team;
    float own, other, seconds;
    int buildings, units, ok, fail;
    bool decode(const char* s) {
        return s && std::sscanf(s,"%d|%d|%f|%f|%f|%d|%d|%d|%d",&winner,&team,&own,&other,
            &seconds,&buildings,&units,&ok,&fail)==9 && winner>=0 && winner<=1 &&
            own>=0 && own<=500 && other>=0 && other<=500 && seconds>0 && ok>0 && fail>=0;
    }
};
struct GymSeat {
    bool (*begin)(void (*)(const char*,...));
    bool (*step)(const char*, std::string&, float&);
    bool (*finish)(const GymEnd&);
#ifdef COH2_GYM_TACTICAL
    std::string (*tactic)(const char*);
#endif
};
const GymSeat& GermanSeat();

#ifdef GYM_SECOND_SEAT
namespace gym_german {
#else
namespace gym_engine {
#endif
template<class Observer = gym_engine::NoShadow>
inline const GymSeat seat{
    [](LogFn log) {
        g_log=log;
        return ResetEpisode(true);
    },
    [](const char* obs, std::string& action, float& sec) {
        size_t frames=g_macSteps.size();
        if (!obs || std::strncmp(obs,"H|",2)) return false;
        action=RunGymStep<true,Observer>(obs);
        sec=g_lastStepSec;
        return g_macSteps.size()==frames+1;
    },
    [](const GymEnd& e) {
        return FinishEpisode(e.winner,e.team,e.own,e.other,e.seconds,e.buildings,e.units,e.ok,e.fail,true);
    },
#ifdef COH2_GYM_TACTICAL
    [](const char* s) { return tactical.request(s); },
#endif
};
}
