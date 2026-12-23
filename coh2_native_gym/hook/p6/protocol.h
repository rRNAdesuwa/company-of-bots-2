// Included inside the seat namespace. No fixed length copy, partial reads or
// trailing fields. The sender uses Lua's byte length, not Unicode code points.
constexpr int kPointLimit=128;
struct Fields {
    std::string_view tail;
    bool more=true;
    template<class T> bool take(T& v) {
        if (!more) return false;
        auto i=tail.find('|');
        auto part=tail.substr(0,i);
        more=i!=tail.npos;
        if (more) tail.remove_prefix(i+1);
        if (part.empty() || part.size()>32) return false;
        auto end=part.data()+part.size();
        auto r=std::from_chars(part.data(),end,v);
        return r.ec==std::errc{} && r.ptr==end && std::isfinite(double(v))
            && std::abs(double(v))<=100000000.;
    }
    template<class... T> bool all(T&... v) { return (take(v) && ...) && !more; }
};

struct Wire {
    unsigned difficulties{};
    int teamSize{};
    int seq{}, reduced{}, maxBytes{}, maxPoints{}, maxOwn{}, maxAlly{}, maxEnemy{}, maxFort{};
    std::vector<int> keys;
    bool failed=false;
    bool accept(std::string_view text, std::string_view digest, int slots, const char* raw, GymObs& o) {
        unsigned code=0;
        if(!decodeDifficulties(raw,slots,code) || (seq && code!=difficulties)) {
            failed=true;
            return false;
        }
        difficulties=code;
        return parse(text,digest,slots/2,o);
    }
    bool parse(std::string_view text, std::string_view digest, int seats, GymObs& o) {
        if(failed) return false;
        failed=true;
        if (text.empty() || text.size()>2*1024*1024 || text.find('\0')!=text.npos ||
            text.back()=='\n' || digest.size()!=64 || seats<2 || seats>4) return false;
        auto line=[&](){
            auto nl=text.find('\n');
            auto part=text.substr(0,nl);
            text.remove_prefix(nl==text.npos?text.size():nl+1);
            return part;
        };
        auto head=line();
        if (!head.starts_with("R6|") || head.substr(3,64)!=digest || head.size()<69 || head[67]!='|') return false;
        int frame,n,b,p,s,a,e,f;
        o=GymObs{};
        if (!Fields{head.substr(68)}.all(frame,o.seats,n,b,p,s,a,e,f) || o.seats!=seats ||
            n!=text.size() || frame!=seq+1 || p<3 || p>kPointLimit || s>512 || a>2048 ||
            e>2048 || f>1024 || b>128 || std::min({b,s,a,e,f})<0) return false;
        std::unordered_set<int> squads,entities;
        int phase=0,stars=0;
        while(!text.empty()) {
            auto row=line();
            if (row.size()<3 || row.size()>4096 || row[1]!='|') return false;
            Fields r{row.substr(2)};
            if (phase<3 && row[0]!="HXT"[phase]) return false;
            switch(row[0]){
            case 'H':
                if (phase++!=0 || !r.all(o.t_sec,o.mp,o.fuel,o.muni,o.mp_rate,o.fuel_rate,o.muni_rate,
                    o.pop,o.pop_cap,o.own_vp,o.opp_vp,o.hq_hp,o.own_hq_x,o.own_hq_z,o.opp_hq_x,o.opp_hq_z,
                    o.bldg_done_mask,o.bldg_prog_mask,o.bldg_eid[0],o.bldg_eid[1],o.bldg_eid[2],o.bldg_eid[3],o.bldg_eid[4],
                    o.phase_done_mask,o.phase_prog,o.bunker_done_eid,o.bunker_prog,o.inc_bldg_eid,o.inc_bldg_x,o.inc_bldg_z,
                    o.upg_heal,o.upg_snare,o.q_len,o.k_sq,o.l_sq,o.k_veh,o.bldg_done_cnt,o.units_done_cnt,o.cmds_ok,o.cmds_fail)
                    || o.t_sec<=0 || o.pop_cap!=100 || o.own_vp<0 || o.own_vp>500 || o.opp_vp<0 || o.opp_vp>500) return false;
                break;
            case 'X':
                if (phase++!=1 || !r.all(o.blocked_units,o.blocked_phases,o.build_pending,o.upgrade_pending,o.can_mobilize)) return false;
                break;
            case 'T':
                if(phase++!=2 || !r.all(o.allyPop[0],o.allyPop[1],o.allyPop[2])) return false;
                for(int i=0;i<3;++i) if(o.allyPop[i]<0 || o.allyPop[i]>200 ||
                    (i>=seats-1 && o.allyPop[i]!=0)) return false;
                break;
            case 'B': {
                int t;
                GymObs::Building v{};
                if (--b<0 || !r.all(t,v.eid,v.x,v.z,v.hp) || t<1 || t>4 || v.eid<=0 ||
                    v.eid!=o.bldg_eid[t] || !entities.insert(v.eid).second) return false;
                o.buildings[t]=v;
                break;
            }
            case 'P': {
                GymPoint v{};
                if (--p<0 || !r.all(v.kind,v.owner,v.x,v.z,v.eid,v.in_supply,v.contributor,v.ownerSlot) ||
                    v.ownerSlot < -2 || v.ownerSlot>=2*seats ||
                    (v.ownerSlot<0 ? v.owner!=-1 : v.ownerSlot%2!=v.owner) ||
                    (v.contributor && v.ownerSlot!=0) ||
                    v.kind<0 || v.kind>3 || v.owner < -1 || v.owner>1 || v.eid<=0 ||
                    v.in_supply<0 || v.in_supply>1 || v.contributor<0 || (v.contributor && v.owner!=0) ||
                    !entities.insert(v.eid).second) return false;
                stars+=v.kind==3;
                o.pts.push_back(v);
                break;
            }
            case 'S': {
                GymOwnSquad v{};
                if (--s<0 || !r.all(v.sq_id,v.uidx,v.x,v.z,v.hp_frac,v.models,v.max_models,v.supp,
                    v.retreating,v.in_combat,v.in_cover,v.moving,v.capturing,v.garrisoned,v.vet,v.has_upg,
                    v.can_reinf,v.near_hq,v.busy_build,v.blocked,v.queue,v.setup,v.role)
                    || v.uidx < -1 || v.uidx>=15 || v.role < -1 || v.role>=10 || v.sq_id<=0 ||
                    !squads.insert(v.sq_id).second) return false;
                v.assigned_ord=v.target_pt=-1;
                o.own.push_back(v);
                break;
            }
            case 'F':
            case 'A':
            case 'E': {
                GymEnemySquad v{};
                v.uidx=-1;
                const bool ally=row[0]=='A', fort=row[0]=='F';
                if (--(ally?a:fort?f:e)<0 || !r.take(v.sq_id) || !r.take(v.role)
                    || !r.take(v.x) || !r.take(v.z) || !r.take(v.hp_frac) || !r.take(v.is_veh)
                    || !r.take(v.is_hmg) || !r.take(v.is_at) || !r.take(v.is_mortar) || !r.take(v.supp)
                    || v.hp_frac<0 || v.hp_frac>1.01f || v.is_veh<0 || v.is_veh>1 ||
                    (ally ? (!r.all(v.allySlot,v.retreat,v.underFire,v.alive,v.capacity) ||
                        v.allySlot<2 || v.allySlot>=2*seats || v.allySlot%2 ||
                        v.retreat<0 || v.retreat>1 || v.underFire<0 || v.underFire>1 ||
                        v.capacity<=0 || v.capacity>128 || v.alive<0 || v.alive>v.capacity) : r.more) ||
                    v.role < 0 || v.role>=10 || v.sq_id<=0 || (ally && seats==1) ||
                    !(fort?entities:squads).insert(v.sq_id).second) return false;
                (ally?(v.retreat?o.withdrawing:o.ally):fort?o.fort:o.en).push_back(v);
                break;
            }
            default: return false;
            }
        }
        if(phase!=3 || b || p || s || a || e || f || stars!=3) return false;
        std::sort(o.pts.begin(),o.pts.end(),[](auto& l,auto& r){return l.eid<r.eid;});
        std::vector<int> ids;
        for(const auto& pt:o.pts) ids.push_back(pt.eid);
        if(seq && ids!=keys) return false; // fixed map, stable EID history including all sectors
        keys=ids;
        if(seq && teamSize!=seats) return false;
        teamSize=seats;
        ++seq;
        maxBytes=std::max(maxBytes,n);
        maxPoints=std::max(maxPoints,int(keys.size()));
        maxOwn=std::max(maxOwn,int(o.own.size()));
        maxAlly=std::max(maxAlly,int(o.ally.size()+o.withdrawing.size()));
        maxEnemy=std::max(maxEnemy,int(o.en.size()));
        maxFort=std::max(maxFort,int(o.fort.size()));
        failed=false;
        return true;
    }
};
inline Wire wire;

// Called only after the action-specific legality filter. The virtual home
// point, all legal VP, the committed destination and supply links take priority.
template<class Key>
bool reducePoints(std::vector<int>& legal, Key key, int& removed) {
    if (legal.size()<=GYM_MAX_PT_CANDS) return true;
    std::sort(legal.begin(),legal.end(),[&](int l,int r){return key(l)<key(r);});
    if (!std::get<0>(key(legal[GYM_MAX_PT_CANDS]))) return false;
    removed+=int(legal.size())-GYM_MAX_PT_CANDS;
    legal.resize(GYM_MAX_PT_CANDS);
    return true;
}
inline float readPower(const GymEnemySquad& v) {
    return (v.is_veh ? 2.5f : 1.f)*std::clamp(v.hp_frac,.2f,1.f);
}
inline bool personalConversion(const GymPoint& p,int sid) {
    return p.owner==0 && sid>0 && p.contributor==sid;
}
