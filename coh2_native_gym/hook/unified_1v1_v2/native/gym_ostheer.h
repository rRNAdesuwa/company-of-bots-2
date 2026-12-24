#pragma once
// Ostheer expert only. The training record contains the adjusted candidates,
// not a second set of actions substituted after the network has sampled.
// Positive observations of independent supply or reconnection, keyed by
// fixed spawn and sector coordinates. Generated from sectors.csv, no results
// or enemy telemetry. Unknown spawns use only the current episode's evidence.
inline float SupplyPrior(const GymObs& o,const GymPoint& p) {
    if (p.kind!=0) return 0;
    struct Link { float hx,hz,x,z; int cut; };
    constexpr Link links[]={
        {-189.5f,-2.5f,-118.4f,-74.6f,1}, {-189.5f,-2.5f,-96.4f,37.3f,0},
        {69.5f,103.5f,30.7f,59.2f,9}, {69.5f,103.5f,49.9f,12.5f,5},
        {125.5f,138.5f,5.f,135.5f,0}, {125.5f,138.5f,43.f,55.9f,31},
        {-90.5f,151.5f,-25.7f,70.9f,1}, {-90.5f,151.5f,11.9f,51.f,22},
        {-153.5f,45.5f,-129.6f,-22.7f,3}, {-153.5f,45.5f,-60.1f,55.2f,13},
        {-171.5f,-72.5f,-126.7f,29.5f,1}, {-171.5f,-72.5f,-103.2f,-24.9f,6},
        {-47.5f,-161.5f,-106.4f,-93.5f,0}, {-47.5f,-161.5f,26.8f,-91.3f,4},
        {147.5f,-50.5f,22.7f,-94.6f,0}, {147.5f,-50.5f,36.9f,-47.5f,47}
    };
    for (const auto& l:links)
        if (std::abs(o.own_hq_x-l.hx)<.5f && std::abs(o.own_hq_z-l.hz)<.5f &&
            std::abs(p.x-l.x)<.5f && std::abs(p.z-l.z)<.5f)
            return 4.f+std::min(2.f,.16f*l.cut);
    return 0;
}

struct OstheerState {
    int produced[COH2_NUM_UNITS]{};
    float last[COH2_NUM_UNITS]{};
    float lastGunOut{};
    bool hadGun{};
    float phaseStart{}, phaseReady{};
    int builder{};
    int previousPhase{};
    unsigned routeMask{};
    int hqHp{}, buildings{}, lastFocus{}, innerFrames{}, armorFrames{}, unguarded{};
    bool lastHit{};
    float nextLog{};
    float dangerUntil[kPointLimit]{};
    float cutUntil[kPointLimit]{};
    int previousOwner[kPointLimit]{};
    int previousId[kPointLimit]{};
    bool supplied[kPointLimit]{};
    float junction[kPointLimit]{};
    int trunk{-1}, firstOpp{-1};
    float previousRate{};
    void Observe(const GymObs& o) {
        if (!(o.phase_done_mask & 8) || !(o.bldg_done_mask & 1)) phaseReady=0;
        else if (!phaseReady) phaseReady=o.t_sec;
        if ((o.phase_done_mask & 8) || !(o.bldg_done_mask & 1) ||
            (!(o.blocked_phases&8) && o.phase_prog!=3)) phaseStart=0;
        else if (!phaseStart || (!(previousPhase&8) && (o.blocked_phases&8))) phaseStart=o.t_sec;
        previousPhase=o.blocked_phases;
        routeMask=0;
        for (const auto& p:o.pts) if (p.kind!=3 && p.owner!=0) {
            // 1: economic territory or fuel, 2: munitions, 3: contested territory.
            routeMask |= p.kind==2 ? 4u : 2u;
            if (p.owner==1) routeMask|=8u;
        }
        const int count=int(o.pts.size());
        int changes=0, offline=0, online=0;
        for (int i=0;i<count;++i) {
            const auto& p=o.pts[i];
            if (previousId[i]!=p.eid) {
                previousId[i]=p.eid;
                previousOwner[i]=-1;
                supplied[i]=false;
                junction[i]=SupplyPrior(o,p);
                cutUntil[i]=dangerUntil[i]=0;
            }
            if (p.kind==3) continue;
            changes+=(previousOwner[i]==0)!=(p.owner==0);
            if (p.owner==0 && p.kind<2) {
                offline+=supplied[i] && !p.in_supply;
                online+=p.in_supply!=0;
            }
        }
        // Infer high-impact links only from our own changes in supply.
        // A nearby point with no evidence is just an opening estimate.
        float best=-1e9f;
        trunk=-1;
        for (int i=0; i<count; ++i) {
            const auto& p=o.pts[i];
            if (p.kind!=3 && supplied[i] && p.owner!=0 && previousRate>o.fuel_rate+2.5f) {
                cutUntil[i]=o.t_sec+165.f;
                if (changes==1 && offline) junction[i]=std::max(junction[i],4.f+std::min(offline,4));
            }
            if (p.kind==0) {
                if (p.owner==0 && !p.in_supply) junction[i]=0;
                if (p.owner==1 && firstOpp<0 && o.t_sec<180.f) firstOpp=i;
                if (p.owner==0 && p.in_supply && online==1)
                    junction[i]=std::max(junction[i],2.f);
                float d=Dist2D(p.x,p.z,o.own_hq_x,o.own_hq_z);
                float across=Dist2D(p.x,p.z,o.opp_hq_x,o.opp_hq_z);
                float score=junction[i]-.041f*d-.023f*(d+across);
                if (score>best) { best=score; trunk=i; }
            }
            previousOwner[i]=p.owner;
            supplied[i]=p.owner==0 && p.in_supply;
            for (const auto& a:o.en)
                if ((a.is_veh || a.is_hmg) && Dist2D(p.x,p.z,a.x,a.z)<38.f)
                    dangerUntil[i]=o.t_sec+24.f;
        }
        previousRate=o.fuel_rate;
    }
    void RecordHome(const GymObs& o,const HomeStatus& h) {
        hqHp=int(o.hq_hp);
        buildings=o.bldg_done_mask;
        int inside=0,vehicles=0;
        for (const auto& e:o.en) {
            float d=Dist2D(e.x,e.z,o.own_hq_x,o.own_hq_z);
            for (const auto& b:o.buildings) if (b.eid) d=std::min(d,Dist2D(e.x,e.z,b.x,b.z));
            if (d<=60.f) { ++inside; vehicles+=e.is_veh!=0; }
        }
        innerFrames+=inside>0;
        armorFrames+=vehicles>0;
        unguarded+=vehicles && !g_home.guard;
        if (g_log && (lastHit!=h.hit || lastFocus!=g_home.focus || (h.alert && o.t_sec>=nextLog))) {
            int setup=0,dist=-1;
            for (const auto& u:o.own) if (u.sq_id==g_home.guard) {
                setup=u.setup;dist=int(Dist2D(u.x,u.z,o.own_hq_x,o.own_hq_z));
            }
            g_log("GYM_OST_HOME t=%.1f hp=%d mask=%x within60=%d veh60=%d hit=%d focus=%d guard=%d distance=%d setup=%d escort=%d responder=%d pio=%d bldg=%d",
                o.t_sec,hqHp,buildings,inside,vehicles,h.hit,g_home.focus,g_home.guard,dist,setup,h.escort,h.responder,h.repairer,h.building);
            nextLog=o.t_sec+15.f;
        }
        lastHit=h.hit;
        lastFocus=g_home.focus;
    }
};
inline OstheerState g_ost{};

struct OstheerBudget {
    int n[COH2_NUM_UNITS]{};
    int relief{}, secondVehicle{}, keeper{}, flag{-1};
    bool mobile{}, emergency{}, firstGun{}, gunAllowed{}, saveMedium{}, staging{}, fundThird{}, deferSecond{};
    int reserveEscort{};
    void Update(const GymObs& o, const HomeStatus& h) {
        g_ost.Observe(o);
        for (const auto& s:o.own) if(s.uidx>=0 && s.uidx<COH2_NUM_UNITS) {
            ++n[s.uidx];
            mobile |= s.uidx==5 && s.has_upg && s.models>=3;
        }
        emergency = h.hit || h.vehicleCount>=2;
        deferSecond = (o.phase_done_mask&4) && !(o.phase_done_mask&8) &&
            !h.hit && !h.armor && o.t_sec<390.f && o.phase_prog!=3;
        firstGun = !g_ost.produced[6];
        if (g_ost.hadGun && !n[6]) g_ost.lastGunOut=o.t_sec;
        g_ost.hadGun=n[6]!=0;
        // Permit the emergency backup requested by needBackup even if the
        // first crew is still present. Replace a lost crew on a new breach.
        const bool backup = emergency && h.armor && n[6]==1 && !n[9] && !n[8] && !n[11] &&
            o.t_sec-g_ost.last[6]>60.f;
        const bool replace = o.t_sec-g_ost.last[6]>240.f && o.t_sec-g_ost.lastGunOut>=75.f &&
            (emergency || (n[0]+n[1]+n[5]>=5 && !mobile && !n[8] && !n[9] && !n[11]));
        const bool breach = h.armor && o.t_sec-g_ost.lastGunOut>(emergency ? 15.f : 35.f) &&
            (emergency || (!n[9] && !n[13] && !n[8] && !n[11]));
        gunAllowed = backup || (!n[6] && (breach || (g_ost.produced[6]<2 && (firstGun || replace))));
        saveMedium = !n[9] && !n[11] && !n[8] && !emergency;
        // A paid phase normally lasts 60s. Do not park a builder after a
        // rejected order, a dead HQ, or when construction is already underway.
        const bool research=g_ost.phaseStart && o.t_sec-g_ost.phaseStart<67.f;
        const bool ready=g_ost.phaseReady && o.t_sec-g_ost.phaseReady<45.f;
        // Keep the 140 MP construction budget through the handoff from BP2.
        // End it on observed construction, loss of the builder or a breach.
        fundThird = n[0] && !h.hit && !h.armor && !(o.bldg_prog_mask&8) &&
            !o.build_pending && !(o.bldg_done_mask&8) && (research || ready);
        staging = fundThird && (ready || o.t_sec-g_ost.phaseStart>=30.f);
        bool present=false;
        for (const auto& s:o.own) if (s.uidx==0 && s.sq_id==g_ost.builder) present=true;
        if (!staging || !present) g_ost.builder=0;
    }
    void Assign(const GymObs& o,const HomeStatus& h,int busy,int resume,int held) {
        if (h.armor && (h.hit || h.vehicleCount>1)) {
            float best=1e9f;
            for (const auto& v:o.own) {
                if (v.sq_id==h.escort || v.retreating || v.garrisoned || v.models<3 ||
                    v.hp_frac<.55f || !((v.uidx==5 && v.has_upg) ||
                    (v.uidx==1 && o.muni>=25 && (o.bldg_done_mask&2)))) continue;
                float d=Dist2D(v.x,v.z,o.own_hq_x,o.own_hq_z);
                if (v.uidx==5) d-=100.f;
                if (d<best) { best=d; reserveEscort=v.sq_id; }
            }
        }
        // Two damaged vehicles can use separate available pioneers at home.
        // Do not recall a field squad to help with the second repair.
        if (h.vehicleRepair && h.repairer && !h.building && !h.hit) {
            float best=1e9f;
            for (const auto& v:o.own) {
                if ((v.uidx!=8 && v.uidx!=9 && v.uidx!=11) || v.sq_id==h.vehicleRepair ||
                    v.hp_frac>=.88f || Dist2D(v.x,v.z,o.own_hq_x,o.own_hq_z)>43.f) continue;
                for (const auto& p:o.own) {
                    if (p.uidx || p.retreating || p.busy_build || p.in_combat || p.models<3 ||
                        p.sq_id==busy || p.sq_id==resume || p.sq_id==h.repairer ||
                        Dist2D(p.x,p.z,o.own_hq_x,o.own_hq_z)>42.f) continue;
                    float cost=Dist2D(p.x,p.z,v.x,v.z)+v.hp_frac*30.f;
                    if (g_lastIssuedOp[p.sq_id]==6 && g_lastIssuedArg[p.sq_id]==v.sq_id) cost-=60.f;
                    if (cost<best) { best=cost; relief=p.sq_id; secondVehicle=v.sq_id; }
                }
            }
        }
        if (o.t_sec<465.f || !held || h.hit) return;
        // One healthy squad can cover the more exposed of the held flags.
        // Leave the other squads available for a new capture or reconnection.
        float best=1e9f;
        for (int i=0;i<int(o.pts.size());++i) {
            const auto& q=o.pts[i];
            if (q.kind!=3 || q.owner!=0) continue;
            bool pressure=false;
            for (const auto& e:o.en) if (Dist2D(q.x,q.z,e.x,e.z)<37.f) pressure=true;
            if (!pressure && (held<2 || o.fuel_rate<13.f)) continue;
            for (const auto& a:o.own) {
                if ((a.uidx!=1 && a.uidx!=5) || a.retreating || a.models<3 || a.hp_frac<.55f ||
                    a.sq_id==h.escort || a.sq_id==reserveEscort || a.busy_build) continue;
                float dist=Dist2D(a.x,a.z,q.x,q.z);
                if (dist>(pressure ? 85.f : 40.f)) continue;
                float score=dist-(pressure ? 95.f : 0.f)-(a.target_pt==i ? 12.f : 0.f);
                if (score<best) { best=score; keeper=a.sq_id; flag=i; }
            }
        }
    }
    // A missing sector between a supplied point and an isolated group
    // is a candidate, not a known link in the map's territory graph.
    float Reconnect(const GymObs& o,const GymPoint& pt) const {
        float front=Dist2D(pt.x,pt.z,o.own_hq_x,o.own_hq_z);
        float value=0;
        for (const auto& q:o.pts) if (q.owner==0 && q.kind!=3) {
            float gap=Dist2D(pt.x,pt.z,q.x,q.z);
            if (q.in_supply) front=std::min(front,gap);
            else if (gap<120.f) value+=(q.kind==1 ? 2.f : .9f)*(1.f-gap/145.f);
        }
        return std::min(3.2f,value)*std::clamp((160.f-front)/70.f,0.f,1.f);
    }
    bool AllowTech(const GymObs& o,int t) const {
        if (t==1 && o.t_sec<4.f) return false;
        // BP2 can be researched directly at HQ. Preserve 20 fuel on an
        // unpressured opening. Release T2 on pressure or a stalled BP2.
        if (t==2 && deferSecond) return false;
        if (t==4 && !(o.phase_done_mask&16)) {
            // A first vehicle and enough income for the next one before BP3.
            if (emergency || !(n[9]+n[13]) || (n[9]+n[13]+n[8]<2 && o.fuel<65.f)) return false;
        }
        return true;
    }
    bool AllowUnit(const GymObs& o,int u) const {
        switch(u) {
        case 0: return n[0]<(o.t_sec<420.f ? 2 : 3);
        case 1: return n[1]<(o.t_sec<225.f ? 2 : 4);
        case 2: return n[1]>=2 && !n[2] && (!g_ost.produced[2] ||
            (g_ost.produced[2]<2 && n[1]>=3 && !emergency && !fundThird &&
             o.t_sec-g_ost.last[2]>180.f && (n[6] || n[9] || n[13])));
        case 3: return false;
        case 5: return !n[5] && (emergency || (n[1]>=2 && o.t_sec>205.f));
        case 6: return gunAllowed;
        case 7: return false;
        case 8: return !n[8] && (emergency || n[9] || n[13] || o.t_sec>=960.f ||
                (o.fuel_rate<=7.f && !n[6] && !mobile)) && (!saveMedium || (o.fuel_rate<13.f && !n[6] && !mobile) ||
            (o.fuel>=90.f && o.fuel<120.f && o.fuel_rate<=10.f));
        case 10:return false;
        default:return true;
        }
    }
    float UnitBias(const GymObs& o,int u) const {
        switch(u) {
        case 0: return n[0]<2 ? 22.f : n[0]<3 && n[1]>=2 ? 10.f : 1.f;
        case 1: return n[1]<2 ? 16.f : n[1]<3 && o.fuel_rate>=20.f && o.t_sec>=300.f ? 12.f : n[1]<3 ? 6.f : 0.f;
        case 2: return 14.f;
        case 5: return emergency ? 28.f : 21.f;
        case 6: return 10.f;
        case 8: return 10.f;
        case 9: return 14.f;
        case 11:return 18.f;
        default:return 0.f;
        }
    }
};
