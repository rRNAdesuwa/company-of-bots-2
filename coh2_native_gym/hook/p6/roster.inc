// Phase 6, isolated local match process only. One new process per case.
// Supply an optional race candidate to the existing resolver. Never override
// its return value or change its validation, ownership, fallback or local host.
#include "slots.h"
namespace p6_roster {
unsigned difficulties;
uintptr_t baseAddr;
int count;
char plan[10]{};
const char* name(char key) {
    switch (key) {
        case 'S':return "soviet"; case 'G':return "german"; case 'W':return "west_german";
        case 'A':return "aef"; case 'B':return "british"; default:return nullptr;
    }
}
bool allied(char key){return key=='S'||key=='A'||key=='B';}
thread_local int choosing=0;
unsigned chosen=0,matched=0;
using Lookup=void*(*)(void*,int,const char*);
using Resolve=void*(*)(void*,void*,unsigned,void*);
void* Candidate(void* settings,void* slot,unsigned mode,void* orig) {
    auto real=reinterpret_cast<Resolve>(baseAddr+0x507810);
    if(choosing<=0||choosing>=count||orig||GetCurrentThreadId()!=g_targetThreadId.load())
        return real(settings,slot,mode,orig);
    auto races=*reinterpret_cast<void**>(baseAddr+0x2dc84e8);
    const char* wanted=name(plan[choosing]);
    void* input=races?reinterpret_cast<Lookup>(baseAddr+0xf3cc50)(races,5,wanted):nullptr;
    void* result=real(settings,slot,mode,input);
    if(input && input==result) matched|=(1u<<choosing); else matched|=1;
    if(g_logger)g_logger("P6 native slot=%d candidate=%s found=%d accepted=%d",choosing,wanted,input!=nullptr,input && input==result);
    return result;
}
void SelectSlot(void* service,int index) {
    if(index>0 && index<count && GetCurrentThreadId()==g_targetThreadId.load()) {
        choosing=index;
        reinterpret_cast<void(*)(void*,int,int)>(baseAddr+kSetPartySlotAiRva)(service,index,level(difficulties,index));
        if(g_logger) g_logger("P6_SET slot=%d race=%s requested=%d",index,name(plan[index]),level(difficulties,index));
        chosen|=(1u<<index);
        choosing=0;
    } else reinterpret_cast<void(*)(void*,int)>(baseAddr+kClosePartySlotRva)(service,index);
}
const unsigned char orig[3][5]={{0xe8,0x6e,0x4f,0xf9,0xff},{0xe8,0x87,0x5c,0xf8,0xff},{0xe8,8,0x1f,0xff,0xff}};
constexpr uintptr_t calls[]={0x5807fd,0x580804,0x515903};
int installed=0;
bool restore(){
    bool ok=true;
    const int sites=installed;
    while(installed>0){
        int i=--installed;
        auto site=reinterpret_cast<unsigned char*>(baseAddr+calls[i]);
        DWORD prot=0,unused=0;
        if(!VirtualProtect(site,5,PAGE_EXECUTE_READWRITE,&prot)){ok=false;continue;}
        std::memcpy(site,orig[i],5);
        if(!VirtualProtect(site,5,prot,&unused)||!FlushInstructionCache(GetCurrentProcess(),site,5)||std::memcmp(site,orig[i],5))ok=false;
    }
    if(g_logger)g_logger("P6 restore=%d chosen=%x accepted=%x sites=%d",ok,chosen,matched,sites);
    return ok && chosen==matched && chosen==((1u<<count)-2);
}
bool install(uintptr_t base){
    auto one=[](const char* key){char v[4]{};return GetEnvironmentVariableA(key,v,sizeof(v))==1 && v[0]=='1';};
    char scenario[192]{}, schema[16]{}, faction[16]{}, digest[66]{};
    auto exact=[](const char* key,auto& buf,const char* expected){
        auto len=GetEnvironmentVariableA(key,buf,sizeof(buf));
        return len && len<sizeof(buf) && !std::strcmp(buf,expected);
    };
    if(!exact("COH2_P6_SCHEMA",schema,"RosterV2") ||
       !exact("COH2_P6_SCENARIO",scenario,g_customScenario) ||
       GetEnvironmentVariableA("COH2_P6_DIGEST",digest,sizeof(digest))!=64 ||
       std::strspn(digest,"0123456789abcdef")!=64) return false;
    wchar_t path[1024]{};
    if(!GetModuleFileNameW(nullptr,path,1024)||!wcsstr(path,L"\\.gym_pool_p6_") ||
        !UseLocalBattleParty() || !PrivateBootstrapDesktop() ||!one("COH2_LOOP_LOCAL_PARTY")||
        !one("COH2_LOOP_LOCAL_ONLY")||!one("COH2_LOOP_OFFLINE")||GermanDuelRequested()||
        GetModuleHandleW(L"Coh2Battle.exe")!=reinterpret_cast<HMODULE>(base) ||
        !GetEnvironmentVariableA("COH2_GYM_ARCHIVES",nullptr,0) ||
        GetCurrentThreadId()!=g_targetThreadId.load() || installed)return false;
    baseAddr=base;
    count=GetEnvironmentVariableA("COH2_P6_SLOTS",plan,sizeof(plan));
    if(count<4||count>8||count%2||count!=2*g_customTeamSize||(plan[0]!='S'&&plan[0]!='G'))return false;
    char levels[10]{};
    if(GetEnvironmentVariableA("COH2_P6_DIFFS",levels,sizeof levels)!=count ||
       !decodeDifficulties(levels,count,difficulties)) return false;
    if(!exact("COH2_GYM_FACTION",faction,name(plan[0])))return false;
    for(int i=0;i<count;i++)if(!name(plan[i]) || (allied(plan[i])==allied(plan[0]))!=(i%2==0))return false;
    for(int i=0;i<3;i++)if(std::memcmp(reinterpret_cast<const void*>(base+calls[i]),orig[i],5))return false;
    for(int i=0;i<3;i++){
        void* callback=i==2?reinterpret_cast<void*>(&Candidate):reinterpret_cast<void*>(&SelectSlot);
        if(!fastsim_burst::PatchCallSite(base,calls[i],callback,nullptr)){restore();return false;}
        ++installed;
    }
    if(g_logger)g_logger("P6 private=1 local=1 offline=1 roster=%s digest=%s", plan,digest);
    return true;
}
}
