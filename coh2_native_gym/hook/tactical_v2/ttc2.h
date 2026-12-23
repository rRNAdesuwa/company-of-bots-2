// Included in each private policy namespace. Shared wire format in tactical_v2_ppo.py.
#ifndef COH2_GYM_TACTICAL_V2
#error TTC2 is an isolated 1v1 policy
#endif
struct TacticalV2 {
    static constexpr int Dim=MAC_H+MIC_H+48+1;
    struct Weights {
        int magic,side,generation,dim;
        float w[9][Dim]; // eight actor heads + training-only value
    } model{};
    struct Header {
        int magic,side,base,generation,worker,pid,ep,map,diff,sign,count,sample;
        float own,other,seconds,hold,temp;
    } head{};
    struct Decision {
        int frame,sid,mask,action,status,target,point,alive; // -2 pending, -1 unknown
        float sec,logp,margin,hold,readSec,endSec,hp0,hp1,progress,x[Dim];
    };
    static_assert(Dim==157 && sizeof(Weights)==5668 && sizeof(Header)==68 && sizeof(Decision)==696);
    std::unordered_set<int> actors;
    std::vector<Decision> rows;
    uint64_t rng{};
    float margin{};
    size_t pointCount{};
    int buildingsDone{}, unitsDone{};

    bool begin(bool pair) {
        rows.clear();
        actors.clear();
        pointCount=0;
        buildingsDone=unitsDone=0;
        char path[4096]{},temp[64]{},sample[8]{},seed[32]{};
        auto n=GetEnvironmentVariableA(g_faction ? "COH2_TACTICAL_GERMAN" : "COH2_TACTICAL_SOVIET",path,sizeof(path));
        if (pair || !n || n>=sizeof(path) || !GetEnvironmentVariableA("COH2_TACTICAL_TEMP",temp,sizeof(temp)) ||
            !GetEnvironmentVariableA("COH2_TACTICAL_SAMPLE",sample,sizeof(sample))) return false;
        if (std::strcmp(path,":all-KEEP:")==0) {
            if (sample[0]!='0') return false;
            // Read-only control. No checkpoint or temporary weight file is needed.
            model={0x32435454,g_faction,0,Dim};
            // Same softmax as the original control, shifted by -1 for every action.
            for (int a=1;a<8;++a) model.w[a][Dim-1]=-1.f;
        } else {
            FILE* f=_fsopen(path,"rb",_SH_DENYWR);
            if (!f) return false;
            bool ok=std::fread(&model,sizeof(model),1,f)==1 && std::fgetc(f)==EOF;
            std::fclose(f);
            if (!ok) return false;
        }
        if (model.magic!=0x32435454 || model.side!=g_faction || model.dim!=Dim ||
            model.generation<0 || g_explore || g_diff!=3) return false;
        for (const auto& row:model.w) for (float v:row) if (!std::isfinite(v)) return false;
        head={0x32525454,g_faction,g_model.generation,model.generation,g_workerId,int(GetCurrentProcessId()),
              g_episodeCounter,g_mapIdx,g_diff,0,0,int(sample[0]=='1'),0,0,0,0,float(std::atof(temp))};
        if (!(head.temp>=.05f && head.temp<=100)) return false;
        GetEnvironmentVariableA("COH2_TACTICAL_SEED",seed,sizeof(seed));
        const auto policySeed=std::strtoull(seed,nullptr,10);
        rng=policySeed ^ (uint64_t(head.worker+1)*0x9e3779b97f4a7c15ULL)
            ^ (uint64_t(head.ep)*0xd1342543de82ef95ULL) ^ (uint64_t(head.side)<<63);
        if (g_log) {
            g_log("TTC2_POLICY_SEED seed=%llu worker=%d",policySeed,head.worker);
            g_log("TTC2_MODEL path=%s dim=%d map=%d",path,Dim,g_mapIdx);
            g_log("TACTICAL_LOAD ep=%d fac=%d base=%d gen=%d sample=%d temp=%.6f",
                head.ep,head.side,head.base,head.generation,head.sample,head.temp);
        }
        return true;
    }
    static bool valid(const GymObs& o) {
        if (o.pts.empty() || o.views.size()!=o.own.size()) return false;
        for (int t=0; t<=4; ++t)
            if (bool(o.bldg_done_mask & (1<<t)) != (o.bldg_eid[t]>0)) return false;
        for (const auto& s:o.own) {
            if (!o.views.count(s.sq_id)) return false;
            const auto& v=o.views.at(s.sq_id);
            if (v.cover< -1 || v.cover>2 || v.engineer<0 || v.engineer==s.sq_id ||
                (v.engineer && !o.views.count(v.engineer))) return false;
            for (int flag:{v.pinned,v.suppressed,v.smg,v.mg,v.fort}) if (flag<0 || flag>1) return false;
        }
        return true;
    }
    bool observe(const GymObs& o) {
        // Map sizes vary. Buildings can be destroyed, cumulative totals cannot fall.
        if ((pointCount && o.pts.size()!=pointCount) ||
            (g_macSteps.size()<30 && !(o.bldg_done_mask&1)) ||
            o.bldg_done_cnt<buildingsDone || o.units_done_cnt<unitsDone) {
            if (g_log) g_log("FATAL_TTC2_OBS step=%zu pts=%zu/%zu bDone=0x%x hq=%d bldg=%d/%d units=%d/%d",
                g_macSteps.size()+1,o.pts.size(),pointCount,o.bldg_done_mask,o.bldg_eid[0],
                o.bldg_done_cnt,buildingsDone,o.units_done_cnt,unitsDone);
            return false;
        }
        pointCount=o.pts.size();
        buildingsDone=o.bldg_done_cnt;
        unitsDone=o.units_done_cnt;
        actors.clear();
        for (const auto& s:o.own) actors.insert(s.sq_id);
        return true;
    }
    void frame(float dvp,int points,float dt) {
        margin=dvp;
        if (!g_macSteps.empty()) head.hold=std::clamp(head.hold+points*dt*.0002f,-.45f,.45f);
    }
    // SplitMix64 stream belongs exclusively to TTC2.
    double draw() {
        uint64_t z=(rng+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return double((z^(z>>31))>>11)*0x1p-53;
    }
    bool choose(Decision& r) {
        if (r.mask<1 || r.mask>255 || !(r.mask&1)) return false;
        double logits[8]{};
        int best=0;
        for (int a=0;a<8;++a) if (r.mask&(1<<a)) {
            for (int i=0;i<Dim;++i) logits[a]+=double(model.w[a][i])*r.x[i];
            logits[a]/=head.temp;
            if (!std::isfinite(logits[a])) return false;
            if (logits[a]>logits[best]) best=a;
        }
        double total=0;
        for (int a=0;a<8;++a) if (r.mask&(1<<a)) total+=std::exp(logits[a]-logits[best]);
        r.action=best; // zero initialization + exact ties keep the base
        if (head.sample) {
            double u=draw()*total;
            for (int a=0;a<8;++a) if (r.mask&(1<<a)) {
                if ((u-=std::exp(logits[a]-logits[best]))<0) { r.action=a; break; }
            }
        }
        r.logp=float(logits[r.action]-logits[best]-std::log(total));
        return std::isfinite(r.logp);
    }
    // Base dispatch is observational. Only a TTC2 replacement (including a
    // held helper or a rejected alternative) invalidates the predicted order.
    bool reconcile(int sid,int op,int target) {
        if (!actors.count(sid) || op<0 || op>9) return false;
        if (op==1) {
            const auto code=g_lastIssuedOp.find(sid), arg=g_lastIssuedArg.find(sid);
            return target>0 && code!=g_lastIssuedOp.end() && code->second==1 &&
                   arg!=g_lastIssuedArg.end() && arg->second==target;
        }
        if (op==0 || op==9) {
            g_captureOrders.erase(sid);
            g_lastOrd.erase(sid);
            g_lastTargetPt.erase(sid);
            g_recover.erase(sid);
            g_lastIssuedOp[sid]=op;
            g_lastIssuedArg[sid]=target;
            g_lastIssuedSec[sid]=op ? g_lastStepSec : 0;
        }
        return true;
    }
    std::string request(const char* s) {
        if (!g_epActive || g_macSteps.empty() || !s) return {};
        int id,sid,status,target,off=0;
        if (*s=='A') {
            if (std::sscanf(s,"A|%d|%d|%d%n",&sid,&status,&target,&off)!=3 || !off || s[off] ||
                !reconcile(sid,status,target)) return {};
            if (g_trace) std::fprintf(g_trace,"A|%d|%d|%d\n",sid,status,target);
            return "OK";
        }
        if (*s=='R' || *s=='W') {
            if (std::sscanf(s+1,"|%d|%d|%n",&id,&sid,&off)!=2 || !off || id<1 || size_t(id)>rows.size()) return {};
            auto& r=rows[id-1];
            if (r.sid!=sid) return {};
            const char* p=s+1+off;
            if (*s=='R') {
                if (std::sscanf(p,"%d|%d%n",&status,&target,&off)!=2 || p[off] || !r.action ||
                    status<1 || status>5 || target<0 || (status==4 && r.action!=4) ||
                    !(r.status==0 ? (status==1 || status==3) :
                      ((r.status==1 || r.status==4) && (status==2 || status==5 ||
                      (status==4 && r.status==1)) && target==r.target))) return {};
                r.status=status; r.target=target; r.readSec=g_lastStepSec;
            } else {
                int alive;
                float hp,delta,t;
                if (r.alive!=-2 || std::sscanf(p,"%d|%f|%f|%f%n",&alive,&hp,&delta,&t,&off)!=4 ||
                    p[off] || alive< -1 || alive>1 || !(hp>=0 && hp<=1) || !(std::abs(delta)<=2) ||
                    !(t>=r.sec-.06f && t<=g_lastStepSec+3.f)) return {};
                r.alive=alive; r.hp1=hp; r.progress=delta; r.endSec=t;
            }
            return "OK";
        }
        Decision r{};
        if (std::sscanf(s,"D|%d|%d|%d|%f|%n",&r.sid,&r.mask,&r.point,&r.hp0,&off)!=4 || !off ||
            !actors.count(r.sid) || r.point<0 || !(r.hp0>=0 && r.hp0<=1)) return {};
        r.frame=int(g_macSteps.size());
        r.sec=g_lastStepSec;
        r.margin=margin;
        r.hold=head.hold;
        r.alive=-2;
        std::copy_n(g_macState.h,MAC_H,r.x);
        auto it=g_micStates.find(r.sid);
        if (it!=g_micStates.end()) std::copy_n(it->second.h,MIC_H,r.x+MAC_H);
        const char* p=s+off;
        for (int i=MAC_H+MIC_H;i<Dim-1;++i) {
            char* end=nullptr;
            r.x[i]=std::strtof(p,&end);
            if (end==p || !std::isfinite(r.x[i]) || *end!=(i==Dim-2 ? '\0' : '|')) return {};
            p=end+1;
        }
        r.x[Dim-1]=1;
        if (!choose(r)) return {};
        rows.push_back(r);
        return std::to_string(rows.size())+"|"+std::to_string(r.action)+"|"+std::to_string(r.logp);
    }
    bool commit(int sign,float own,float other,float sec) {
        head.sign=sign; head.own=own; head.other=other; head.seconds=sec; head.count=int(rows.size());
        for (const auto& r:rows) if ((r.action && !r.status) || r.alive==-2) return false;
        char dest[4096];
        std::snprintf(dest,sizeof(dest),"%s\\tac_w%02d_p%d_e%04d.ttraj",g_trajDir,head.worker,head.pid,head.ep);
        std::string tmp=std::string(dest)+".tmp";
        FILE* f=_fsopen(tmp.c_str(),"wb",_SH_DENYWR);
        if (!f) return false;
        bool ok=std::fwrite(&head,sizeof(head),1,f)==1 &&
            (rows.empty() || std::fwrite(rows.data(),sizeof(Decision),rows.size(),f)==rows.size());
        if (std::fclose(f) || !ok || !MoveFileA(tmp.c_str(),dest)) {
            DeleteFileA(tmp.c_str());
            return false;
        }
        if (g_log) g_log("TACTICAL_COMMIT ep=%d fac=%d gen=%d decisions=%d",head.ep,head.side,head.generation,head.count);
        return true;
    }
};
inline TacticalV2 tactical;
