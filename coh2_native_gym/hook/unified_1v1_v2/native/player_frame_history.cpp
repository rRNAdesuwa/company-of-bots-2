#include "player_frame_history.h"
#include "hook_util.h"
#include <windows.h>
#include <cstring>
#include <cwchar>

namespace coh2hook {
namespace {
struct Header { uint32_t magic,version,slots,capacity,sequence,reserved[3]; };
struct Slot {
    uint32_t sequence,epoch,width,height,stride,format,size,flags;
    uint64_t filetime,qpc;
    uint32_t reserved[4];
};
static_assert(sizeof(Header)==32 && sizeof(Slot)==64);
HANDLE mapping=nullptr;
uint8_t* view=nullptr;
constexpr uint32_t slots=8;
}
PlayerCaptureAttempt::PlayerCaptureAttempt() {
    if(view)InterlockedIncrement(reinterpret_cast<volatile LONG*>(&reinterpret_cast<Header*>(view)->reserved[0]));
}
PlayerCaptureAttempt::~PlayerCaptureAttempt() {
    if(view && !succeeded)InterlockedIncrement(reinterpret_cast<volatile LONG*>(&reinterpret_cast<Header*>(view)->reserved[1]));
}
bool CreatePlayerHistory(uint32_t capacity) {
    char enabled[8]{};
    if(GetEnvironmentVariableA("COH2AILAB_PLAYER_FRAME_HISTORY_V24",enabled,sizeof(enabled))!=1 || enabled[0]!='1')return true;
    wchar_t name[128]{};
    swprintf_s(name,L"Local\\COH2AILAB_PLAYER_HISTORY_V24_%lu",GetCurrentProcessId());
    const uint64_t bytes=sizeof(Header)+uint64_t(slots)*(sizeof(Slot)+capacity);
    mapping=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,DWORD(bytes>>32),DWORD(bytes),name);
    if(!mapping)return false;
    view=static_cast<uint8_t*>(MapViewOfFile(mapping,FILE_MAP_ALL_ACCESS,0,0,size_t(bytes)));
    if(!view){CloseHandle(mapping);mapping=nullptr;return false;}
    std::memset(view,0,size_t(bytes));
    *reinterpret_cast<Header*>(view)=Header{0x34484f43u,24u,slots,capacity,0,{0,0,UINT32_MAX}};
    return true;
}
void ClosePlayerHistory() {
    if(view){UnmapViewOfFile(view);view=nullptr;}
    if(mapping){CloseHandle(mapping);mapping=nullptr;}
}
bool WritePlayerHistory(const uint8_t* pixels,uint32_t width,uint32_t height,uint32_t stride,uint32_t format) {
    if(!view)return true;
    auto* h=reinterpret_cast<Header*>(view);
    const uint64_t bytes=uint64_t(stride)*height;
    if(!pixels || !width || !height || width>16384 || height>16384 ||
       stride<uint64_t(width)*4 || bytes>h->capacity || format>1 || h->sequence==UINT32_MAX)return false;
    // Called under the V23 publication writer lock. A per-slot epoch lets
    // the consumer read another committed slot while this one is copied.
    const uint32_t next=h->sequence+1;
    const uint64_t waitStarted=Unix100NsNow();
    // Explicit registered-reader backpressure. Never overwrite a frame while
    // it is being copied; excessive wait fails capture instead of dropping it.
    auto* acknowledged=reinterpret_cast<volatile LONG*>(&h->reserved[2]);
    while(uint32_t(*acknowledged)!=UINT32_MAX && next-uint32_t(*acknowledged)>slots) {
        if((Unix100NsNow()-waitStarted)/10000>10000)return false;
        Sleep(1);
    }
    auto* s=reinterpret_cast<Slot*>(view+sizeof(Header)+size_t((next-1)%slots)*(sizeof(Slot)+h->capacity));
    auto* epoch=reinterpret_cast<volatile LONG*>(&s->epoch);
    InterlockedIncrement(epoch);
    s->flags=0;
    std::memcpy(reinterpret_cast<uint8_t*>(s)+sizeof(Slot),pixels,size_t(bytes));
    s->sequence=next;s->width=width;s->height=height;s->stride=stride;
    s->format=format;s->size=uint32_t(bytes);s->filetime=Unix100NsNow();s->qpc=QpcNow();
    s->reserved[0]=uint32_t((Unix100NsNow()-waitStarted)/10000);
    s->flags=1;
    InterlockedIncrement(epoch);
    InterlockedExchange(reinterpret_cast<volatile LONG*>(&h->sequence),LONG(next));
    return true;
}
}
