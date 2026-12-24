    bool reconcile(int sid,int op,int target) {
        if (op==11) return unsentFaust(sid,target);
        if (op==10) return rejectRoute(sid,target);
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
        if (s[0]=='F' && !s[1]) return protectFaust ? "1" : "0";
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
        const bool preview=*s=='B';
        if (std::sscanf(s,preview?"B|%d|%d|%d|%f|%n":"D|%d|%d|%d|%f|%n",&r.sid,&r.mask,&r.point,&r.hp0,&off)!=4 || !off ||
            !actors.count(r.sid) || r.point<0 || !(r.hp0>=0 && r.hp0<=1)) return {};
        r.frame=int(g_macSteps.size());
        r.sec=g_lastStepSec;
        r.margin=margin;
        r.hold=0;
        r.alive=-2;
        std::copy_n(g_macState.h,MAC_H,r.x);
        auto it=g_micStates.find(r.sid);
        if (it!=g_micStates.end()) std::copy_n(it->second.h,MIC_H,r.x+MAC_H);
        const char* p=s+off;
        for (int i=MAC_H+MIC_H;i<Dim;++i) {
            if(i>=156 && i<160) continue; char* end=nullptr;
            r.x[i]=std::strtof(p,&end);
            if (end==p || !std::isfinite(r.x[i]) || *end!=(i==Dim-1 ? '\0' : '|')) return {};
            p=end+1;
        }
        r.x[159]=1;
        if (preview) return budget(r);
        if (!choose(r)) return {};
        rows.push_back(r);
        return std::to_string(rows.size())+"|"+std::to_string(r.action)+"|"+std::to_string(r.logp);
    }
