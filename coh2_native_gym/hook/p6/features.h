// Only the validated observation crosses this boundary. No engine handles.
// Delta features use the preceding tick of this episode, keyed by sorted point ID.
struct TeamFeatures {
    float previousTime{}, tickets[2]{}, bleed[2]{}, prevPressure[kPointLimit]{};
    float sectors[kPointLimit][16]{};

    static float clip(float x) { return std::clamp(x,-1.f,1.f); }
    static bool inRadius(float x,float z,float a,float b) {
        return (x-a)*(x-a)+(z-b)*(z-b)<=42.f*42.f;
    }
    static float pressure(const float *v) { return v[2]-v[1]-v[0]; }

    // 0..8 local self/ally/enemy strength, allied AT/armor/wounded/
    // withdrawing/hit, visible enemy armor. Withdrawals do not count as cover.
    static void forces(const GymObs& o,float x,float z,float* v) {
        for(const auto& s:o.own) if(!s.retreating && inRadius(x,z,s.x,s.z))
            v[0]+=std::clamp(s.hp_frac,.2f,1.f)*(s.role>=5?2.5f:1.f);
        for(const auto& s:o.ally) if(inRadius(x,z,s.x,s.z)) {
            v[1]+=readPower(s);
            v[3]+=s.is_at || s.role==7;
            v[4]+=s.role==6 || s.role==8;
            v[5]+=s.hp_frac<.45f;
            v[7]+=s.underFire;
        }
        for(const auto& s:o.withdrawing) if(inRadius(x,z,s.x,s.z)) v[6]++;
        for(const auto& s:o.en) if(inRadius(x,z,s.x,s.z)) {
            v[2]+=readPower(s);
            v[8]+=s.role==6 || s.role==7 || s.role==8;
        }
        for(const auto& s:o.fort) if(inRadius(x,z,s.x,s.z)) v[2]+=readPower(s);
        for(int j=0;j<9;j++) v[j]=clip(v[j]/(j<3?8.f:4.f));
    }

    void encode(const GymObs& o,float* x) {
        std::fill_n(x,64,0.f);
        float dt=o.t_sec-previousTime;
        for(int j=0;j<2;j++) {
            float now=j?o.opp_vp:o.own_vp;
            if(previousTime>0 && dt>0) {
                float k=1.f-std::exp(-dt/15.f);
                bleed[j]+=k*((tickets[j]-now)/dt-bleed[j]);
            }
            tickets[j]=now;
            x[60+j]=clip(bleed[j]/2.f);
        }
        float weakest=1;
        for(int i=0;i<o.seats-1;i++) {
            float *v=x+14*i;
            float count=0, capacity=0, active=0;
            auto accumulate=[&](const GymEnemySquad& s) {
                if(s.allySlot!=2*(i+1)) return;
                count++;
                v[0]+=s.role<=1;
                v[1]+=s.role==4 || s.role==7;
                v[2]+=s.role==6 || s.role==8;
                v[3]+=s.role==2 || s.role==3 || s.role==9;
                v[5]+=s.alive;
                capacity+=s.capacity;
                v[8]+=s.hp_frac<.45f;
                v[9]+=s.retreat;
                v[10]+=s.underFire;
                if(!s.retreat) {
                    v[6]+=s.x; v[7]+=s.z;
                    v[11]+=readPower(s);
                    active++;
                }
            };
            for(const auto& s:o.ally) accumulate(s);
            for(const auto& s:o.withdrawing) accumulate(s);
            for(int j=0;j<4;++j) v[j]=clip(v[j]/(j?4.f:10.f));
            v[4]=clip(o.allyPop[i]/100.f);
            v[5]/=std::max(capacity,1.f);
            v[6]=clip(v[6]/(400.f*std::max(active,1.f)));
            v[7]=clip(v[7]/(400.f*std::max(active,1.f)));
            for(int j=8;j<=10;j++) v[j]/=std::max(count,1.f);
            v[11]=clip(v[11]/16.f);
            v[12]=clip(active/14.f);
            v[13]=1;
            x[62]+=v[4]/(o.seats-1);
            weakest=std::min(weakest,v[11]);
        }
        x[63]=weakest;

        // Project on the lateral axis relative to home. Do not consult a hidden HQ.
        float dx=o.opp_hq_x-o.own_hq_x, dz=o.opp_hq_z-o.own_hq_z;
        float norm=std::max(1.f,std::sqrt(dx*dx+dz*dz)), extent=1;
        auto lateral=[&](const GymPoint& p){return (p.z*dx-p.x*dz)/norm;};
        for(const auto& p:o.pts) extent=std::max(extent,std::abs(lateral(p)));
        int counts[3]{};
        for(int i=0;i<int(o.pts.size());i++) {
            const auto& p=o.pts[i];
            float *v=sectors[i];
            std::fill_n(v,16,0.f);
            forces(o,p.x,p.z,v);
            v[9]=p.ownerSlot==0;
            v[10]=p.ownerSlot>0 && p.owner==0;
            v[11]=p.owner==1;
            v[12]=p.ownerSlot==-2;
            v[13]=clip(pressure(v));
            v[14]=previousTime?clip(v[13]-prevPressure[i]):0;
            v[15]=(v[1]+v[6]>0 && (v[13]>.05f || v[6]+v[7]>0 || v[14]>.2f));
            prevPressure[i]=v[13];
            float side=lateral(p)/extent;
            int lane=side<-.33f?0:side>.33f?2:1;
            float *f=x+42+6*lane;
            ++counts[lane];
            for(int k=0;k<3;k++) f[k]+=v[k];
            f[3]=std::max(f[3],v[15]);
            f[4]+=v[10] && v[1]>v[2] && !v[15];
            f[5]+=v[0]+v[1]==0;
        }
        for(int i=0;i<3;i++) for(int k=0;k<6;k++)
            if(k!=3) x[42+6*i+k]/=std::max(1,counts[i]);
        previousTime=o.t_sec;
    }
    void point(int index,float* v) const { std::copy_n(sectors[index],16,v); }
    void local(const GymObs& o,float x,float z,float* v) const {
        std::fill_n(v,16,0.f);
        forces(o,x,z,v);
        v[9]=clip(pressure(v));
        v[10]=clip(bleed[0]/2.f);
        v[11]=clip(bleed[1]/2.f);
        float nearest=1e30f;
        for(int i=0;i<int(o.pts.size());i++) {
            const float *f=sectors[i];
            float a=o.pts[i].x-x,b=o.pts[i].z-z,d=a*a+b*b;
            if(f[15] && d<nearest) {
                nearest=d; v[12]=clip(a/300.f); v[13]=clip(b/300.f);
                v[14]=1; v[15]=f[13];
            }
        }
    }
};
inline TeamFeatures features;
