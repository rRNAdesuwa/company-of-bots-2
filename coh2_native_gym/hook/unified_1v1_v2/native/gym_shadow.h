#pragma once
#include "gym_queue.h"

namespace gym_engine {
// Selected once at Lua registration. Empty calls compile away in the normal policy.
struct NoShadow {
    static void Begin(int,int,const GymMacStep&) {}
    static void Micro(const GymMicStep&) {}
    static void Point(const GymPtStep&) {}
    static void Flush() {}
};
struct Shadow {
    static inline GymQueue* queue{};
    static inline GymEvent pending{};
    static bool Open(const char* name) {
        if (queue) return true;
        HANDLE h=OpenFileMappingA(FILE_MAP_WRITE,FALSE,name);
        if (!h) return false;
        queue=static_cast<GymQueue*>(MapViewOfFile(h,FILE_MAP_WRITE,0,0,sizeof(GymQueue)));
        CloseHandle(h);
        return queue!=nullptr;
    }
    static void Begin(int ep,int frame,const GymMacStep& macro) {
        pending.episode=ep;
        pending.frame=frame;
        pending.macro=macro;
        pending.has_micro=pending.has_point=0;
    }
    static void Micro(const GymMicStep& micro) {
        if (pending.has_micro) Flush();
        pending.micro=micro;
        pending.has_micro=1;
        pending.has_point=0;
    }
    static void Point(const GymPtStep& point) {
        pending.has_point=1;
        pending.point=point;
    }
    static void Flush() {
        LONG w=queue->produced;
        if (w-InterlockedCompareExchange(&queue->consumed,0,0)>=GYM_QUEUE_CAPACITY) {
            InterlockedIncrement(&queue->dropped);
            return; // never stall simulation if the reader falls behind
        }
        queue->ring[w%GYM_QUEUE_CAPACITY]=pending;
        InterlockedIncrement(&queue->produced);
    }
};
}
