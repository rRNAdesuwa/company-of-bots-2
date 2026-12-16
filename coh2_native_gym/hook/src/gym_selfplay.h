#pragma once
#include "gym_seat.h"

namespace gym_engine {
inline std::string controllers;
inline unsigned pairedFrames{};
inline const char* Argument(void* L,int index) {
    uint32_t len=0;
    return reinterpret_cast<LuaToLStringFn>(g_base+kLuaToLStringRva)(L,index,&len);
}
inline void Push(void* L,const std::string& s) {
    reinterpret_cast<LuaPushLStringFn>(g_base+kLuaPushLStringRva)(L,s.data(),s.size());
}
inline bool VerifyOpening(const char* proof, std::string& ids) {
    int a,b,ai0,ai1,d0,d1,t0,t1;
    float r0,r1;
    if (!proof || std::sscanf(proof,"%d|%d|%d|%d|%d|%d|%f|%f|%d|%d",
        &a,&b,&ai0,&ai1,&d0,&d1,&r0,&r1,&t0,&t1)!=10) return false;
    ids=std::to_string(a)+"|"+std::to_string(b)+"|0|0";
    return a>0 && b>0 && a!=b && !ai0 && !ai1 && d0==0 && d1==1 &&
           std::abs(r0-4.f)<=.02f && std::abs(r1-4.f)<=.02f && t0==500 && t1==500;
}
inline int PairBegin(void* L) {
    const char* proof=Argument(L,1);
    controllers.clear();
    std::string ids;
    if (!VerifyOpening(proof,ids) || !seat<>.begin(g_log) || !GermanSeat().begin(g_log)) return 0;
    controllers=ids;
    pairedFrames=0;
    if (g_log) g_log("SELFPLAY_VERIFIED native ep=%d ids|ai|diff|fuel|vp=%s",g_episodeCounter,proof);
    Push(L,"OK");
    return 1;
}
inline bool CheckPair(void* L) {
    auto ids=Argument(L,1);
    return ids && !controllers.empty() && controllers==ids;
}
template<class Observer>
inline int PairStep(void* L) {
    std::string a,b;
    float ta,tb;
    if (!CheckPair(L) || !seat<Observer>.step(Argument(L,2),a,ta) ||
        !GermanSeat().step(Argument(L,3),b,tb) || ta!=tb) return 0;
    ++pairedFrames;
    Push(L,a);
    Push(L,b);
    return 2;
}
inline int PairEnd(void* L) {
    GymEnd a{},b{};
    if (!CheckPair(L) || !pairedFrames || !a.decode(Argument(L,2)) || !b.decode(Argument(L,3))
        || a.team!=0 || b.team!=1 || a.winner!=b.winner || a.seconds!=b.seconds
        || a.own!=b.other || b.own!=a.other) return 0;
    controllers.clear();
    if (!seat<>.finish(a) || !GermanSeat().finish(b)) return 0;
    if (g_log) g_log("SELFPLAY_COMMIT ep=%d verified_frames=%u",g_episodeCounter,pairedFrames);
    Push(L,"OK");
    return 1;
}
#ifdef COH2_GYM_TACTICAL
inline int TacticalRequest(void* L) {
    const char* msg=Argument(L,1);
    if (!msg || !msg[0] || msg[1]!='|') return 0;
    const bool german=msg[0]=='1';
    if ((!german && msg[0]!='0') || (controllers.empty() && g_faction!=int(german))) return 0;
    const auto& s=german && !controllers.empty() ? GermanSeat() : seat<>;
    const auto result=s.tactic(msg+2);
    if (result.empty()) return 0;
    Push(L,result);
    return 1;
}
#endif
inline bool RegisterGym(uintptr_t base,uintptr_t lua,LogFn log) {
#ifdef COH2_GYM_TACTICAL
    if (!base || !lua) return false;
    void* state=reinterpret_cast<void*>(lua);
    reinterpret_cast<LuaPushCClosureFn>(base+kLuaPushCClosureRva)(state,TacticalRequest,0);
    reinterpret_cast<LuaSetFieldFn>(base+kLuaSetFieldRva)(state,kLuaGlobalsIndex,"Gym_Tactical");
#endif
    char flag[8]{}, name[128]{};
    bool shadow=GetEnvironmentVariableA("COH2_GYM_SHADOW_QUEUE",name,sizeof(name))>0;
    if (shadow && !Shadow::Open(name)) {
        if (log) log("FATAL_SHADOW_QUEUE");
        return false;
    }
    if (!GetEnvironmentVariableA("COH2_GYM_SELFPLAY",flag,sizeof(flag)) || flag[0]!='1')
        return RegisterLuaFunctions(base,lua,log,shadow);
    if (!base || !lua) return false;
    g_log=log;
    g_base=base;
    controllers.clear();
    auto bind=[&](const char* name,int(*fn)(void*)) {
        void* L=reinterpret_cast<void*>(lua);
        reinterpret_cast<LuaPushCClosureFn>(base+kLuaPushCClosureRva)(L,fn,0);
        reinterpret_cast<LuaSetFieldFn>(base+kLuaSetFieldRva)(L,kLuaGlobalsIndex,name);
    };
    bind("Gym_Log",Lua_GymLog);
    bind("Gym_PairBegin",PairBegin);
    bind("Gym_PairStep",shadow ? PairStep<Shadow> : PairStep<NoShadow>);
    bind("Gym_PairEnd",PairEnd);
    return true;
}
}
