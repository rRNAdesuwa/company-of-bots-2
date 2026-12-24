#pragma once
#include "gym_traj.h"
#include <windows.h>

// Single game writer -> single shadow consumer. No command path back into the game.
#define GYM_QUEUE_CAPACITY 1024
typedef struct {
    int episode, frame, has_micro, has_point;
    GymMacStep macro;
    GymMicStep micro;
    GymPtStep point;
} GymEvent;
typedef struct {
    volatile LONG produced, consumed, dropped;
    GymEvent ring[GYM_QUEUE_CAPACITY];
} GymQueue;
