#pragma once
#include <cstdint>

namespace coh2hook {
// A separate private protocol. The reviewed V23 latest-frame layout is intact.
bool CreatePlayerHistory(uint32_t capacity);
void ClosePlayerHistory();
bool WritePlayerHistory(const uint8_t* pixels, uint32_t width, uint32_t height,
                        uint32_t stride, uint32_t format);
// A failed backbuffer read must not become an invisible gap in the sequence.
struct PlayerCaptureAttempt {
    bool succeeded=false;
    PlayerCaptureAttempt();
    ~PlayerCaptureAttempt();
};
}
