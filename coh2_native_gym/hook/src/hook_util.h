#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cstdint>

namespace coh2hook {

// Replace the function pointer at vtable[index] for a COM object.
// On success the original function pointer is written to *original.
bool PatchVtable(void* object, unsigned index, void* hook, void** original);

// Redirect imported dll!funcName calls inside targetModule to hook.
bool PatchIat(HMODULE targetModule, const char* dllName, const char* funcName, void* hook, void** original);

// Iterate all modules in the current process and patch dll!funcName imports.
// Returns the number of successfully patched modules.
int PatchIatAllModules(const char* dllName, const char* funcName, void* hook, void** original);

// Get the base address of a loaded module by name.
HMODULE GetModuleBase(const wchar_t* name);

// Frame shared-memory layout. Must match Python coh2_ai_lab/game/frame_bridge.py.
constexpr uint32_t kFrameMagic = 0x32484F43u;  // b"COH2"
constexpr uint32_t kBridgeVersion = 23u;
constexpr uint32_t kFrameHeaderSize = 128u;
constexpr uint32_t kFrameSlotMetaSize = 32u;
constexpr uint32_t kDefaultSlotCount = 3u;
constexpr uint32_t kDefaultFrameBytes = 1920u * 1080u * 4u;

#pragma pack(push, 8)
struct FrameHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t slot_count;
    uint32_t slot_bytes;
    uint32_t sequence;
    uint32_t flags;       // bit0: capture enabled, bit1: suppress present
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t format;      // 0=B8G8R8A8_UNORM, 1=R8G8B8A8_UNORM, otherwise DXGI_FORMAT
    uint64_t timestamp_qpc;
    uint64_t timestamp_unix_100ns;
    uint32_t reserved[18]; // [0] global write epoch: odd while changing, even stable
};

struct FrameSlot {
    uint32_t sequence;
    uint32_t flags;       // bit0: ready
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t format;
    uint32_t size;
    uint32_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(FrameHeader) == kFrameHeaderSize, "FrameHeader size mismatch");
static_assert(sizeof(FrameSlot) == kFrameSlotMetaSize, "FrameSlot size mismatch");

bool CreateFrameMapping(uint32_t slotCount, uint32_t slotBytes);
void CloseFrameMapping();
bool WriteFrame(const uint8_t* pixels, uint32_t width, uint32_t height, uint32_t stride, uint32_t format);

uint64_t QpcNow();
uint64_t Unix100NsNow();

}  // namespace coh2hook
