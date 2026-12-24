// Included inside the seat namespace. SCAR supplies feasibility, never weights.
inline JActions g_actions{};
struct JointDecision {
    using Decision=JDecision;
    static constexpr int Dim=J_DIM;
    std::unordered_set<int> actors;
    std::vector<Decision> rows;
    std::vector<int> pointOwner;
    float population{},freePop{},teams{},margin{};
    bool protectFaust{};

    // A new optics/infantry upgrade ties up the ammunition ledger for
    // 21–31 seconds. Use the existing 34 m exposure radius, never extend
    // the actual 17.5 m firing range. Only visible vehicles are in o.en.
    bool closeArmor(const GymObs& o) const {
        if(g_faction!=COH2_FAC_GERMAN || !(o.bldg_done_mask&2) || o.muni<25.f) return false;
        for(const auto& s:o.own) {
            if(s.uidx!=1 || s.models<2 || s.retreating || s.garrisoned || s.busy_build ||
               s.hp_frac<.35f || s.supp>=.5f) continue;
            auto it=g_home.snareUntil.find(s.sq_id);
            if(it!=g_home.snareUntil.end() && it->second>o.t_sec) continue;
            for(const auto& e:o.en)
                if(e.is_veh && Dist2D(s.x,s.z,e.x,e.z)<34.f) return true;
        }
        return false;
    }

    // A blocked approach is local to one squad. Do not poison the point
    // for another squad coming from a different direction.
    struct Route { int sid,point; float until; };
    std::vector<Route> denied;
    bool blocked(int sid,int point,float now) const {
        for(const auto& r:denied)
            if(r.sid==sid && r.point==point && now<r.until) return true;
        return false;
    }
    bool rejectRoute(int sid,int point) {
        if(!actors.count(sid) || point<=0) return false;
        if(!blocked(sid,point,g_lastStepSec))
            denied.push_back({sid,point,g_lastStepSec+12.f});
        return true;
    }
    // The ledger removed this frame's German SNARE before engine dispatch.
    // Undo just that predicted timer. Normal range, ammo, visibility and
    // ability checks must run again before any subsequent attempt.
    bool unsentFaust(int sid,int arg) {
        if(arg || g_faction!=COH2_FAC_GERMAN || !actors.count(sid)) return false;
        auto it=g_home.snareUntil.find(sid);
        if(it==g_home.snareUntil.end() || it->second!=g_lastStepSec+21.f) return false;
        g_home.snareUntil.erase(it);
        return true;
    }

    bool begin(bool pair) {
        protectFaust=false;
        rows.clear(); actors.clear(); pointOwner.clear(); denied.clear();
        return !pair && g_diff==3;
    }
    void observe(const GymObs& o) {
        protectFaust=closeArmor(o);
        actors.clear();
        denied.erase(std::remove_if(denied.begin(),denied.end(),
            [&](const Route& r){ return r.until<=o.t_sec; }),denied.end());
        population=o.pop/std::max(1.f,o.pop_cap);
        freePop=std::clamp((o.pop_cap-o.pop)/20.f,0.f,1.f);
        teams=0;
        margin=o.own_vp-o.opp_vp;
        for(const auto& s:o.own) {
            actors.insert(s.sq_id);
            if(s.uidx>=0 && s.uidx<COH2_NUM_UNITS && COH2_UNITS[g_faction][s.uidx].is_team_weapon)
                teams+=.125f;
        }
        teams=std::min(teams,1.f);
    }
    std::string budget(Decision& r) const {
        int k=j_family(r.mask);
        if(!j_allowed(k,g_faction) || !(k==8 || k==9 || k==11 || k==13 || k==14)) return {};
        r.x[156]=population; r.x[157]=freePop; r.x[158]=teams;
        double z=j_score(&g_actions,k,r.x);
        if(!std::isfinite(z)) return {};
        // Preview is not a sampled decision and has no trajectory row.
        return j_greedy(k,z) ? "1" : "0";
    }
    bool choose(Decision& r) {
        const int k=j_family(r.mask);
        if(!j_allowed(k,g_faction)) return false;
        r.x[156]=population; r.x[157]=freePop; r.x[158]=teams;
        double score=j_score(&g_actions,k,r.x);
        if(!std::isfinite(score)) return false;
        // One policy RNG and one sample per conditional choice.
        double z=std::clamp(score,-20.,20.);
        double p=1./(1.+std::exp(-double(z)));
        r.action=g_explore ? (Rng01()<p ? k : 0) : j_greedy(k,score);
        r.logp=float(std::log(r.action?p:1.-p));
        return true;
    }
    bool append(FILE* f) {
        if(pointOwner.size()!=g_ptSteps.size()) return false;
        for(const auto& r:rows)
            if(r.alive==-2 || (r.action && r.status!=2 && r.status!=3 && r.status!=5)) return false;
        JSuffix h{J_TRAJ,int(GetCurrentProcessId()),int(g_explore),int(rows.size())};
        return std::fwrite(&h,sizeof(h),1,f)==1 &&
            (pointOwner.empty() || std::fwrite(pointOwner.data(),4,pointOwner.size(),f)==pointOwner.size()) &&
            (rows.empty() || std::fwrite(rows.data(),sizeof(Decision),rows.size(),f)==rows.size());
    }
    // Only the validated execution feedback parser is reused from TTC2.
#include "feedback.inc"
};
inline JointDecision tactical;
