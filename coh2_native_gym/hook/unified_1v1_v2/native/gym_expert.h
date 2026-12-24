#pragma once
// Expert-only execution constraints. Consume the same fog-filtered feed as the policy.
struct ExpertState {
    int repairing{};
    float repairHp{}, repairProgress{};
    struct Return { float start, progress; int count; };
    std::unordered_map<int, Return> waiting;
    std::unordered_map<int, float> cast, grenade;
};
inline ExpertState g_expert{};

// Share the HQ recovery threshold with the reservation and order masks. A
// Soviet 3/6 or 3/7 crew can otherwise wait at HQ with manpower and no queue
// until the hold expires. Other profiles keep the original two-member cutoff.
inline bool DepletedCrew(const GymOwnSquad& s) {
    return s.models<=2 || (g_faction==COH2_FAC_SOVIET && g_diff==3 && s.models<=s.max_models/2);
}

// The reinforcement queue and actual headcount are independent. Time out if
// a blocked squad cannot reinforce here (e.g. edge of the HQ radius).
inline bool RecoverCrew(const GymObs& o, const GymOwnSquad& s, float d, bool emergency) {
    auto& wait = g_expert.waiting;
    if (!s.can_reinf || d>31.f || emergency || s.models>=s.max_models) {
        wait.erase(s.sq_id);
        return false;
    }
    auto& v = wait.try_emplace(s.sq_id, ExpertState::Return{o.t_sec,o.t_sec,s.models}).first->second;
    if (v.count!=s.models) {
        v.count=s.models;
        v.progress=o.t_sec;
    }
    // Use the existing extended grace period for a depleted Soviet squad or
    // a live queue. Keep both timeouts, including for a stuck queue.
    if (g_diff==3 && o.bldg_eid[0] &&
        (g_faction==COH2_FAC_GERMAN || DepletedCrew(s) || s.queue>0))
        return o.t_sec-v.start<60.f && (s.queue>0 || o.t_sec-v.progress<(DepletedCrew(s) ? 36.f : 19.f));
    return o.t_sec-v.start<50.f && (s.queue>0 || o.t_sec-v.progress<(s.models<=2 ? 26.f : 12.f));
}

// Avoid alternating between several equally damaged vehicles as the lowest
// HP changes each tick. A destroyed, stalled or departing target is released.
inline void ContinueRepair(const GymObs& o, HomeStatus& home) {
    auto& r = g_expert;
    if (!home.repairer || home.building || !home.vehicleRepair) {
        r.repairing=0;
        return;
    }
    for (const auto& v:o.own) if (v.sq_id==r.repairing && v.hp_frac<0.88f &&
        Dist2D(v.x,v.z,o.own_hq_x,o.own_hq_z)<50.f) {
        if (v.hp_frac>r.repairHp+.005f) r.repairProgress=o.t_sec;
        r.repairHp=v.hp_frac;
        if (o.t_sec-r.repairProgress<35.f) {
            home.vehicleRepair=r.repairing;
            return;
        }
    }
    r.repairing=home.vehicleRepair;
    r.repairProgress=o.t_sec;
    for (const auto& v:o.own) if (v.sq_id==r.repairing) r.repairHp=v.hp_frac;
}

inline int EquipmentCost(bool sov, int id) {
    if (sov) return id==0 ? 60 : id==1 ? 50 : 0;
    switch (id) {
    case 0: case 1: return 60;
    case 5: return 100;
    default: return 0;
    }
}

inline void Equipment(const GymObs& o, bool sov, int busy, int& ammo, bool protectFaust) {
    const GymOwnSquad* best=nullptr;
    int score=-1;
    bool saveAT=false;
    if (!sov) for (const auto& s:o.own)
        if (s.uidx==5 && !s.has_upg && !s.blocked && !s.retreating && s.models>=3) saveAT=true;
    for (const auto& s:o.own) {
        int cost=EquipmentCost(sov,s.uidx);
        if (!cost || cost>ammo || s.has_upg || s.blocked || s.retreating ||
            s.busy_build || busy==s.sq_id || s.queue>0 || s.in_combat) continue;
        if (s.uidx==1 && (sov ? (!o.can_mobilize || s.max_models>=7 || s.models<4)
                               : !(o.phase_done_mask & 4))) continue;
        if (saveAT && s.uidx!=5 && ammo<150) continue;
        if (!sov && !s.uidx && ammo<145) continue;
        // Preserve the next mobile upgrade while the HQ has a squad in production.
        if (!sov && s.uidx==1 && o.t_sec>335.f && o.t_sec<475.f && ammo<120 && o.q_len>0) continue;
        int priority=(s.uidx==5 ? 12 : s.uidx==1 ? 7 : 2)
                    + (s.near_hq ? 3 : 0) + (s.vet>0);
        if (priority>score) { best=&s; score=priority; }
    }
    if (!best) return;
    if (protectFaust && best->uidx!=5) {
        if(g_log) g_log("GYM_FAUST_HOLD t=%.1f op=SQUPG sid=%d",o.t_sec,best->sq_id);
        return;
    }
    char msg[80];
    std::snprintf(msg,sizeof(msg),"SQUPG|%d|%d;",best->sq_id,best->uidx);
    g_cmdBuf+=msg;
    ammo-=EquipmentCost(sov,best->uidx);
}

// Engine-targeted actions use a currently visible squad. Position-targeted
// actions require a crew or cluster and a clear area around the target.
inline int AreaTarget(const GymObs& o, const GymOwnSquad& s, bool sov, int ammo) {
    if (sov ? (s.uidx!=1 || !o.upg_snare) :
        ((s.uidx!=1 && s.uidx!=5) || !(o.phase_done_mask&4))) return -1;
    if (ammo<(sov ? 20 : s.uidx==1 ? 30 : 35)+25 || s.models<3 ||
        s.supp>=0.5f || s.hp_frac<0.48f || g_expert.grenade[s.sq_id]>o.t_sec) return -1;
    int best=-1, score=0;
    for (int i=0;i<int(o.en.size());++i) {
        const auto& e=o.en[i];
        float d=Dist2D(e.x,e.z,s.x,s.z);
        bool ranged=!sov && s.uidx==1;
        if (e.is_veh || d<(ranged ? 16.f : 8.f) || d>(ranged ? 29.f : 19.f)) continue;
        int v=e.is_hmg || e.is_at || e.is_mortar ? 3 : 0;
        for (const auto& a:o.en) if (!a.is_veh && Dist2D(a.x,a.z,e.x,e.z)<8.f) ++v;
        for (const auto& a:o.own) if (Dist2D(a.x,a.z,e.x,e.z)<8.2f) v=-10;
        for (const auto& a:o.ally) if (Dist2D(a.x,a.z,e.x,e.z)<8.2f) v=-10;
        if (v>score && (v>=2 || ammo>=95)) { best=i; score=v; }
    }
    return best;
}
