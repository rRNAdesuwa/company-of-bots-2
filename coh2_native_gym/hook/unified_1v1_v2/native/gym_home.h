#pragma once
// Included in gym_engine after GymObs and Dist2D. Unit indices differ by faction.
// State refers to the player's own structures and currently visible game squads.
struct HomeWatch {
    float hp[5]{}, low[5]{};
    int eid[5]{}, focus{}, guard{};
    float hitUntil{}, alertUntil{}, armorUntil{}, pressure{}, damageCost{};
    std::unordered_map<int,float> snareUntil;
};
inline HomeWatch g_home{};

struct HomeStatus {
    bool alert{}, hit{}, armor{};
    int vehicle{-1}, infantry{-1}, escort{}, repairer{}, building{}, vehicleRepair{}, responder{};
    int vehicleCount{};
    float hqLoss{}, techLoss{}, delta{};
};

inline HomeStatus ObserveHome(const GymObs& o) {
    HomeStatus a;
    // Both expert profiles observe the same perimeter around owned buildings.
    const bool expert = g_diff==3;
    float severity = 0.f;
    for (int t=0; t<=4; ++t) {
        int id = o.bldg_eid[t];
        if (!id && !g_home.eid[t]) continue;
        float full = COH2_BLDGS[g_faction][t].hp;
        float hp = id ? (t ? o.buildings[t].hp : o.hq_hp) : 0.f;
        if (t && id && o.buildings[t].eid != id) continue; // missing reading
        float ratio = std::clamp(hp / full, 0.f, 1.f);
        if (g_home.eid[t] && (!id || (id == g_home.eid[t] && ratio + 0.0001f < g_home.hp[t])))
            g_home.hitUntil = o.t_sec + 15.f;
        g_home.hp[t] = ratio;
        g_home.eid[t] = id;
        if (id && ratio < 0.97f) {
            float rank = (1.f-ratio) + (t==0 ? 0.38f : t==4 ? 0.23f : t==2 ? 0.15f : 0.f);
            if (rank > severity) { severity = rank; a.building = id; }
        }
        // Charge only a new low per tier. Repair/rebuild cycles cannot farm return.
        float loss = 1.f - ratio;
        if (loss > g_home.low[t]) {
            float cost = (loss-g_home.low[t]) * (t ? 0.025f : 0.08f);
            a.delta -= cost;
            g_home.damageCost += cost;
            g_home.low[t] = loss;
        }
    }
    a.hqLoss = o.bldg_eid[0] ? 1.f-g_home.hp[0] : 1.f;
    for (int t=1; t<=4; ++t) {
        if (o.bldg_eid[t]) a.techLoss = std::max(a.techLoss, 1.f-g_home.hp[t]);
        else if (g_home.low[t] >= 1.f) a.techLoss = 1.f;
    }
    a.hit = o.t_sec < g_home.hitUntil;
    float bestVeh = 1e9f, bestInf = 1e9f;
    for (int i=0; i<int(o.en.size()); ++i) {
        const auto& e = o.en[i];
        float d = Dist2D(e.x,e.z,o.own_hq_x,o.own_hq_z);
        float db = d;
        for (const auto& b : o.buildings) if (b.eid)
            db = std::min(db, Dist2D(e.x,e.z,b.x,b.z));
        float score = db + 24.f*e.hp_frac - (e.sq_id == g_home.focus ? 14.f : 0.f);
        if (e.is_veh && (d < 82.f || (expert ? db <= 60.f : db < 60.f) || (a.hit && db < 85.f))) {
            ++a.vehicleCount;
            if (score < bestVeh) { bestVeh = score; a.vehicle = i; }
        }
        if (!e.is_veh && (d < 48.f || db < 38.f || (expert && db<=60.f) || (a.hit && db < 62.f)) && score < bestInf) {
            bestInf = score;
            a.infantry = i;
        }
    }
    if (a.vehicle >= 0) g_home.armorUntil = o.t_sec + 18.f;
    if (a.hit || a.vehicle >= 0 || a.infantry >= 0) g_home.alertUntil = o.t_sec + 12.f;
    a.armor = o.t_sec < g_home.armorUntil;
    a.alert = a.armor || o.t_sec < g_home.alertUntil;
    g_home.focus = a.vehicle < 0 ? 0 : o.en[a.vehicle].sq_id;
    // A bounded potential penalizes an unresolved breach, reversing on clearance.
    float pressure = a.armor ? 0.025f : a.alert ? 0.01f : 0.f;
    a.delta += g_home.pressure - pressure;
    g_home.pressure = pressure;
    return a;
}

inline void AssignHome(const GymObs& o, HomeStatus& a, int busy, int resume) {
    const bool ost = g_faction==COH2_FAC_GERMAN && g_diff==3;
    float bestGuard=1e9f, bestEscort=1e9f, bestEng=1e9f, mostDamage=0.f;
    int guard=0;
    float responseCost=1e9f;
    for (const auto& s : o.own) {
        if (s.retreating || s.busy_build || s.sq_id==busy || s.sq_id==resume || s.garrisoned) continue;
        float d = Dist2D(s.x,s.z,o.own_hq_x,o.own_hq_z);
        if (s.uidx<0 || s.uidx>=COH2_NUM_UNITS) continue;
        const auto& unit = COH2_UNITS[g_faction][s.uidx];
        if (unit.role == ROLE_AT_GUN) {
            float score = d - (s.sq_id==g_home.guard ? 90.f : 0.f);
            if (score < bestGuard) { bestGuard = score; guard = s.sq_id; }
        }
        const bool sov = g_faction == COH2_FAC_SOVIET;
        const bool antiArmor = sov ? s.uidx==12 : (s.uidx==5 && s.has_upg);
        // German snares use T1. The HQ grenade-package bit only exists for Soviets.
        const bool faust = ost && a.armor && s.uidx==1 && (o.bldg_done_mask&2) && o.muni>=25;
        if (a.alert && (a.infantry>=0 || a.hit || o.upg_snare || antiArmor || faust) &&
            unit.role==ROLE_INF && s.models>=3 && s.hp_frac>=0.45f) {
            float cost = d + 30.f*s.capturing + 40.f*s.in_combat - (antiArmor ? 50.f : 0.f);
            if (ost && a.armor) cost-=antiArmor ? 110.f : faust ? 50.f : 0.f;
            if (cost < bestEscort) { bestEscort = cost; a.escort = s.sq_id; }
        }
        if (s.uidx == 0 && s.models>=2 && s.hp_frac>=0.32f && s.supp<0.65f) {
            float cost = d + 40.f*s.in_combat - (g_lastIssuedOp[s.sq_id]==6 ? 35.f : 0.f);
            if (ost && s.models<3) cost+=70.f;
            if (cost < bestEng) { bestEng = cost; a.repairer = s.sq_id; }
        }
        if (unit.is_vehicle) {
            float cost = d + 110.f*(1.f-s.hp_frac) + 80.f*(s.hp_frac<0.55f);
            if (ost && a.armor && s.uidx==7) cost+=180.f;
            if (cost < responseCost) { responseCost = cost; a.responder = s.sq_id; }
            if (d<50.f && s.hp_frac<0.90f && 1.f-s.hp_frac>mostDamage) {
                mostDamage = 1.f-s.hp_frac;
                a.vehicleRepair = s.sq_id;
            }
        }
    }
    g_home.guard = guard;
    if (a.vehicleRepair && !(a.building && (ost || a.hqLoss>0.48f || a.techLoss>0.65f) && a.hit))
        a.building = 0;
    if (!a.vehicleRepair && !a.building) a.repairer = 0;
}

// A virtual defend objective. It is never sent to SCAR as an entity or CAP.
// Keep one gun on the inner approach. During an alert, use the visible contact
// only to choose a position between that contact and the base.
inline GymPoint HomePoint(const GymObs& o, const HomeStatus& a, const Coh2UnitSpec& u, float ux, float uz) {
    float reach = u.role==ROLE_AT_GUN ? 28.f : 20.f;
    const bool guard = g_faction==COH2_FAC_GERMAN && g_diff==3 && u.role==ROLE_AT_GUN;
    if (guard) reach=22.f;
    if (guard && !a.alert) {
        // Cover a connected approach without going beyond the HQ perimeter.
        float best=0.f;
        for (const auto& p:o.pts) if (p.kind==0 && p.owner==0 && p.in_supply) {
            const float dx=p.x-o.own_hq_x, dz=p.z-o.own_hq_z;
            const float d=std::max(1.f,Dist2D(p.x,p.z,o.own_hq_x,o.own_hq_z));
            const float front=(dx*ux+dz*uz)/d;
            if (d>48.f && d<117.f && front>.55f && front>best) {
                reach=std::min(45.f,d*.57f);
                best=front;
            }
        }
    }
    int target = a.vehicle >= 0 ? a.vehicle : a.infantry;
    if (target >= 0) {
        const auto& e = o.en[target];
        float d = std::max(1.f,Dist2D(e.x,e.z,o.own_hq_x,o.own_hq_z));
        ux = (e.x-o.own_hq_x)/d;
        uz = (e.z-o.own_hq_z)/d;
        float stand = u.role==ROLE_AT_GUN || u.role==ROLE_TD ? 48.f : u.is_vehicle ? 32.f : 18.f;
        reach = std::clamp(d-stand, 7.f, 38.f);
        if (guard) reach=std::clamp(d-stand,12.f,25.f);
    }
    return {4,0,o.own_hq_x+ux*reach,o.own_hq_z+uz*reach,-1,0};
}
