// Included inside the seat namespace. SCAR supplies feasibility, never weights.
inline JActions g_actions{};
struct JointDecision {
    using Decision=JDecision;
    static constexpr int Dim=J_DIM;
    std::unordered_set<int> actors;
    std::vector<Decision> rows;
    std::vector<int> pointOwner;
    float population{},freePop{},teams{},margin{};

    bool begin(bool pair) {
        rows.clear(); actors.clear(); pointOwner.clear();
        return !pair && g_diff==3;
    }
    void observe(const GymObs& o) {
        actors.clear();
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
    bool choose(Decision& r) {
        const int k=j_family(r.mask);
        if(!k || (k==7 && g_faction!=0)) return false;
        r.x[156]=population; r.x[157]=freePop; r.x[158]=teams;
        double score=j_score(&g_actions,k,r.x);
        if(!std::isfinite(score)) return false;
        // One policy RNG and one sample per conditional choice.
        double z=std::clamp(score-(g_explore?1.:0.),-20.,20.);
        double p=1./(1.+std::exp(-double(z)));
        r.action=(g_explore ? Rng01()<p : score>0) ? k : 0;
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
