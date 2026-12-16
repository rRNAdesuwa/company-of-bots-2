#include <algorithm>
#include <charconv>
#include <cmath>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <vector>
#include "../src/gym_traj.h"
#include "../build/p5/private/types.h"
#include "protocol.h"
#include <iostream>
#define CHECK(x) if(!(x)){std::cerr<<__LINE__<<": "<<#x<<"\n";return 1;}
int main(){
    std::string digest(64,'f'),header="H|3.0|300|1|1|1|1|1|1|100|500|500|3000";
    for(int i=12;i<40;++i)header+="|0";
    header+="\nX|0|0|0|0|0";
    std::string pts;
    for(int i=0;i<128;++i)pts+="\nP|"+std::to_string(i>=125?3:0)+"|-1|2.0|3.0|"+std::to_string(200-i)+"|0|0";
    auto parse=[&](std::string body,int s=0,int e=0,int length=0){
        Wire w; GymObs o;
        std::string frame="R1|"+digest+"|1|4|"+std::to_string(body.size()+length)+"|0|128|"+std::to_string(s)+"|0|"+std::to_string(e)+"|0\n"+body;
        return w.parse(frame,digest,4,o);
    };
    auto body=header+pts;
    CHECK(parse(body));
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
