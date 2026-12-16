// Included separately in each policy namespace. No references to the base RNG.
// Little-endian disk layout shared with tactical_ppo_update.py.
struct TacticalBranch {
    static constexpr int Dim=MAC_H+MIC_H+32+1;
    struct Weights {
        int magic, side, generation, dim;
        float w[5][Dim];  // four logits and a train-only baseline
    } model;
    struct Header {
        int magic,side,base,generation,worker,pid,ep,map,diff,sign,count,sample;
        float own,other,seconds,hold,temp;
    } head;
    struct Decision {
        int frame,sid,mask,action,status,target;
        float sec,logp,margin,hold,readSec,x[Dim];
    };
    static_assert(Dim==141 && sizeof(Weights)==2836 && sizeof(Header)==68 && sizeof(Decision)==608);
    std::vector<Decision> rows;
    uint64_t rng;
    float margin;

    bool begin(bool pair) {
        rows.clear();
        char path[4096]{},temp[64]{},sample[8]{},seed[32]{};
        auto n=GetEnvironmentVariableA(g_faction ? "COH2_TACTICAL_GERMAN" : "COH2_TACTICAL_SOVIET",path,sizeof(path));
        if (!n || n>=sizeof(path) || !GetEnvironmentVariableA("COH2_TACTICAL_TEMP",temp,sizeof(temp)) ||
            !GetEnvironmentVariableA("COH2_TACTICAL_SAMPLE",sample,sizeof(sample))) return false;
        FILE* f=_fsopen(path,"rb",_SH_DENYWR);
        if (!f) return false;
        bool ok=std::fread(&model,sizeof(model),1,f)==1 && std::fgetc(f)==EOF;
        std::fclose(f);
        if (!ok || model.magic!=0x31435454 || model.side!=g_faction || model.dim!=Dim ||
            model.generation<0 || g_explore || g_diff!=3) return false;
        for (const auto& row:model.w) for (float v:row) if (!std::isfinite(v)) return false;
        head={0x31525454,g_faction,g_model.generation,model.generation,g_workerId,int(GetCurrentProcessId()),
              g_episodeCounter,g_mapIdx,pair ? GYM_SELFPLAY_DIFF : g_diff,0,0,int(sample[0]=='1'),
              0,0,0,0,float(std::atof(temp))};
        if (!(head.temp>=.05f && head.temp<=100)) return false;
        GetEnvironmentVariableA("COH2_TACTICAL_SEED",seed,sizeof(seed));
        rng=std::strtoull(seed,nullptr,10) ^ (uint64_t(head.worker+1)*0x9e3779b97f4a7c15ULL)
            ^ (uint64_t(head.ep)*0xd1342543de82ef95ULL) ^ (uint64_t(head.side)<<63);
        if (g_log) g_log("TACTICAL_LOAD ep=%d fac=%d base=%d gen=%d sample=%d temp=%.6f",
            head.ep,head.side,head.base,head.generation,head.sample,head.temp);
        return true;
    }
    void frame(float dvp,int points,float dt) {
        margin=dvp;
        if (!g_macSteps.empty())
            head.hold=std::clamp(head.hold+points*dt*.0002f,-.45f,.45f);
    }
    // SplitMix64 stream belongs exclusively to this seat.
    double draw() {
        uint64_t z=(rng+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return double((z^(z>>31))>>11)*0x1p-53;
    }
    std::string request(const char* s) {
        if (!g_epActive || g_macSteps.empty()) return {};
        if (*s=='R') {
            int id,sid,status;
            if (std::sscanf(s,"R|%d|%d|%d",&id,&sid,&status)!=3 || id<1 || size_t(id)>rows.size()) return {};
            auto& r=rows[id-1];
            if (r.sid!=sid || !r.action || status<1 || status>5 ||
                !(r.status==0 || r.status==1 || (r.status==4 && status==2))) return {};
            r.status=status;
            r.readSec=g_lastStepSec;
            return "OK";
        }
        Decision r{};
        int off=0;
        if (std::sscanf(s,"D|%d|%d|%d|%n",&r.sid,&r.mask,&r.target,&off)!=3 || !off ||
            r.sid<=0 || r.target<0 || (r.mask!=3 && r.mask!=5 && r.mask!=9)) return {};
        r.frame=int(g_macSteps.size());
        r.sec=g_lastStepSec;
        r.margin=margin;
        r.hold=head.hold;
        std::copy_n(g_macState.h,MAC_H,r.x);
        const auto it=g_micStates.find(r.sid);
        if (it!=g_micStates.end()) std::copy_n(it->second.h,MIC_H,r.x+MAC_H);
        const char* p=s+off;
        for (int i=MAC_H+MIC_H;i<Dim-1;++i) {
            char* end=nullptr;
            r.x[i]=std::strtof(p,&end);
            if (end==p || !std::isfinite(r.x[i]) || *end!=(i==Dim-2 ? '\0' : '|')) return {};
            p=end+1;
        }
        r.x[Dim-1]=1;
        // Disjoint unit/intent gates allow at most one alternative to KEEP.
        int alt=r.mask==3 ? 1 : r.mask==5 ? 2 : 3;
        double gap=0;
        for (int i=0;i<Dim;++i) gap+=(double(model.w[alt][i])-model.w[0][i])*r.x[i];
        gap/=head.temp;
        if (!std::isfinite(gap)) return {};
        double lse=std::max(0.,gap)+std::log1p(std::exp(-std::abs(gap)));
        bool take=head.sample ? draw()<std::exp(gap-lse) : gap>0;
        r.action=take ? alt : 0;
        r.logp=float((take ? gap : 0)-lse);
        rows.push_back(r);
        return std::to_string(rows.size())+"|"+std::to_string(r.action)+"|"+std::to_string(r.logp);
    }
    bool commit(int sign,float own,float other,float sec) {
        head.sign=sign;
        head.own=own;
        head.other=other;
        head.seconds=sec;
        head.count=int(rows.size());
        for (const auto& r:rows) if (r.action && !r.status) return false;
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
inline TacticalBranch tactical;
