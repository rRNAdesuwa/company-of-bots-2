#include <algorithm>
#include <charconv>
#include <cmath>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <vector>
#include "gym_traj.h"
#include "slots.h"
#include "../build/p6/private/types.h"
#include "protocol.h"
#include "features.h"
#include <iostream>
#define CHECK(x) if(!(x)){std::cerr<<__LINE__<<": "<<#x<<"\n";return 1;}
int main(){
    std::string digest(64,'f'),header="H|3.0|300|1|1|1|1|1|1|100|500|500|3000";
    for(int i=12;i<40;++i)header+="|0";
    header+="\nX|0|0|0|0|0\nT|55|30|0";
    std::string pts;
    for(int i=0;i<128;++i)pts+="\nP|"+std::to_string(i>=125?3:0)+"|-1|2.0|3.0|"+std::to_string(200-i)+"|0|0|-1";
    auto parse=[&](std::string body,int s=0,int e=0,int length=0,int a=0){
        Wire w; GymObs o;
        std::string frame="R6|"+digest+"|1|4|"+std::to_string(body.size()+length)+"|0|128|"+std::to_string(s)+"|"+std::to_string(a)+"|"+std::to_string(e)+"|0\n"+body;
        return w.parse(frame,digest,4,o);
    };
    auto body=header+pts;
    unsigned code=0;
    CHECK(decodeDifficulties("03333323",8,code) && level(code,6)==2 && level(code,7)==3);
    CHECK(decodeDifficulties("03030303",8,code) && level(code,6)==0);
    for(auto bad:{"03030302","0303030","03","03033333x","03133403","03230301","1333"})
        CHECK(!decodeDifficulties(bad,int(std::string(bad).size()),code));
    CHECK(parse(body));
    std::string ally="\nA|77|6|1|2|0.4|1|0|0|0|0|";
    CHECK(parse(body+ally+"2|0|1|2|4",0,0,0,1));
    CHECK(!parse(body+ally+"1|0|1|2|4",0,0,0,1));
    CHECK(!parse(body+ally+"2|0|1|6|4",0,0,0,1));
    TeamFeatures ft{};
    GymObs o{};
    o.seats=4; o.t_sec=1; o.allyPop[0]=55; o.own_vp=o.opp_vp=500;
    o.own_hq_z=-100; o.opp_hq_z=100;
    GymEnemySquad v{};
    v.allySlot=2; v.hp_frac=.4f; v.role=6; v.is_veh=1;
    v.alive=2; v.capacity=4; v.underFire=1; o.ally.push_back(v);
    v.allySlot=4; v.retreat=1; o.withdrawing.push_back(v);
    GymPoint pt{}; pt.owner=0; pt.ownerSlot=2; o.pts.push_back(pt);
    float mac[65]{},mic[17]{},pf[17]{};
    mac[64]=mic[16]=pf[16]=42;
    ft.encode(o,mac); ft.local(o,0,0,mic); ft.point(0,pf);
    CHECK(mac[2]>0 && mac[4]==.55f && mac[5]==.5f && mac[8]==1 && mac[23]==1);
    CHECK(pf[1]>0 && pf[6]>0 && pf[7]>0 && pf[10]==1 && pf[9]==0 && pf[15]==1 && mic[14]==1);
    CHECK(mac[60]==0 && mac[51]==1);
    o.own_vp-=5; o.t_sec+=2; o.en.push_back(v);
    ft.encode(o,mac); ft.point(0,pf);
    CHECK(mac[60]>0 && mac[61]==0 && pf[14]>0);
    CHECK(mac[64]==42 && pf[16]==42 && mic[16]==42);
    for(int j=0;j<64;j++) CHECK(std::isfinite(mac[j]) && std::abs(mac[j])<=1);
    CHECK(!parse(body,0,0,1));
    CHECK(!parse(body.substr(0,body.size()-2)));
    CHECK(!parse(body+pts));
    CHECK(!parse(body+"\n?"));
    CHECK(!parse(body+std::string(1,'\0')));
    CHECK(!parse(body+"\nE|4|1|nan|1|1|0|0|0|0|0",0,1));
    for(int n:{510,511,512,4096}) CHECK(!parse(body+std::string(n,'0')));
    for(int i=1;i<=512;++i)body+="\nS|"+std::to_string(i)+"|0|1|1|1|4|4|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|1";
    for(int i=1;i<=2048;++i)body+="\nE|"+std::to_string(5000+i)+"|1|1|1|1|0|0|0|0|0";
    CHECK(parse(body,512,2048));
    CHECK(!parse(body,512,2049));
    for(int n:{19,20,21,32,33,128}){
        std::vector<int> v;
        for(int i=0;i<n;++i)v.push_back(i);
        int reduced=0;
        CHECK(reducePoints(v,[=](int i){return std::tuple(i<n-3,i);},reduced));
        CHECK(reduced==std::max(0,n-20) && std::find(v.begin(),v.end(),n-1)!=v.end());
    }
    std::vector<int> all(21);
    int reduced=0;
    CHECK(!reducePoints(all,[](int i){return std::tuple(false,i);},reduced));
    GymPoint p{};p.contributor=1004;
    CHECK(!personalConversion(p,1006) && personalConversion(p,1004));
    return 0;
}
