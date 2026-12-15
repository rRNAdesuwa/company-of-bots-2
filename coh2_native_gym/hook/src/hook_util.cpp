#include "hook_util.h"
#include "player_frame_history.h"

#include <windows.h>
#include <tlhelp32.h>
#include <profileapi.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>

#ifndef IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT
#define IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT 13
#endif

namespace coh2hook {
namespace {

HANDLE g_frameMapping = nullptr;
uint8_t* g_frameView = nullptr;
uint32_t g_slotCount = 0;
uint32_t g_slotBytes = 0;

struct IatContext {
    const char* dllName = nullptr;
    const char* funcName = nullptr;
    void* hook = nullptr;
    void** original = nullptr;
    int patched = 0;
};

bool MemoryPatch(void* address, const void* data, size_t size) {
    DWORD old = 0;
    if (!VirtualProtect(address, size, PAGE_READWRITE, &old)) {
        return false;
    }
    std::memcpy(address, data, size);
    VirtualProtect(address, size, old, &old);
    return true;
}

bool PatchIatModule(HMODULE module, IatContext& ctx) {
    auto* base = reinterpret_cast<uint8_t*>(module);
    auto* dos = reinterpret_cast<IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) {
        return false;
    }
    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) {
        return false;
    }
    DWORD importRva = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT].VirtualAddress;
    DWORD importSize = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT].Size;
    bool modulePatched = false;
    if (importRva && importSize) {
        auto* importDir = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + importRva);
        for (size_t i = 0; importDir[i].Characteristics != 0; ++i) {
            const char* moduleName = reinterpret_cast<const char*>(base + importDir[i].Name);
            if (_stricmp(moduleName, ctx.dllName) != 0) {
                continue;
            }
            auto* thunk = reinterpret_cast<IMAGE_THUNK_DATA*>(base + importDir[i].OriginalFirstThunk);
            auto* iat = reinterpret_cast<IMAGE_THUNK_DATA*>(base + importDir[i].FirstThunk);
            for (size_t j = 0; thunk[j].u1.AddressOfData != 0; ++j) {
                if (IMAGE_SNAP_BY_ORDINAL(thunk[j].u1.Ordinal)) {
                    continue;
                }
                auto* byName = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + thunk[j].u1.AddressOfData);
                if (strcmp(byName->Name, ctx.funcName) != 0) {
                    continue;
                }
                void* oldValue = reinterpret_cast<void*>(iat[j].u1.Function);
                if (oldValue == ctx.hook) {
                    continue;
                }
                if (ctx.original) {
                    *ctx.original = oldValue;
                }
                void* slot = &iat[j].u1.Function;
                if (!MemoryPatch(slot, &ctx.hook, sizeof(ctx.hook))) {
                    continue;
                }
                ++ctx.patched;
                modulePatched = true;
            }
        }
    }
    // Delay-load imports: d3d9/d3d11/dxgi are commonly delay-loaded by games,
    // so their IAT entries are not visible in the normal import table at DLL load.
    struct DelayDescriptor {
        DWORD Attributes;
        DWORD DllNameRVA;
        DWORD ModuleHandleRVA;
        DWORD ImportAddressTableRVA;
        DWORD ImportNameTableRVA;
        DWORD BoundImportAddressTableRVA;
        DWORD UnloadInformationTableRVA;
        DWORD TimeDateStamp;
    };
    DWORD delayRva = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT].VirtualAddress;
    DWORD delaySize = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT].Size;
    if (delayRva && delaySize) {
        auto* delayDir = reinterpret_cast<DelayDescriptor*>(base + delayRva);
        for (size_t i = 0; delayDir[i].DllNameRVA != 0; ++i) {
            const char* moduleName = reinterpret_cast<const char*>(base + delayDir[i].DllNameRVA);
            if (_stricmp(moduleName, ctx.dllName) != 0) {
                continue;
            }
            auto* names = reinterpret_cast<IMAGE_THUNK_DATA*>(base + delayDir[i].ImportNameTableRVA);
            auto* iat = reinterpret_cast<IMAGE_THUNK_DATA*>(base + delayDir[i].ImportAddressTableRVA);
            for (size_t j = 0; names && names[j].u1.AddressOfData != 0; ++j) {
                if (IMAGE_SNAP_BY_ORDINAL(names[j].u1.Ordinal)) {
                    continue;
                }
                auto* byName = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + names[j].u1.AddressOfData);
                if (strcmp(byName->Name, ctx.funcName) != 0) {
                    continue;
                }
                void* oldValue = reinterpret_cast<void*>(iat[j].u1.Function);
                if (oldValue == ctx.hook) {
                    continue;
                }
                if (ctx.original && oldValue) {
                    *ctx.original = oldValue;
                }
                void* slot = &iat[j].u1.Function;
                if (!MemoryPatch(slot, &ctx.hook, sizeof(ctx.hook))) {
                    continue;
                }
                ++ctx.patched;
                modulePatched = true;
            }
        }
    }

    return modulePatched;
}

}  // namespace

bool PatchVtable(void* object, unsigned index, void* hook, void** original) {
    if (!object || !hook) {
        return false;
    }
    void** vtable = *reinterpret_cast<void***>(object);
    if (!vtable) {
        return false;
    }
    void* target = vtable[index];
    if (!target) {
        return false;
    }
    if (original) {
        *original = target;
    }
    return MemoryPatch(&vtable[index], &hook, sizeof(hook));
}

bool PatchIat(HMODULE targetModule, const char* dllName, const char* funcName, void* hook, void** original) {
    IatContext ctx{dllName, funcName, hook, original, 0};
    return PatchIatModule(targetModule, ctx);
}

int PatchIatAllModules(const char* dllName, const char* funcName, void* hook, void** original) {
    IatContext ctx{dllName, funcName, hook, original, 0};
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, GetCurrentProcessId());
    if (snap == INVALID_HANDLE_VALUE) {
        return 0;
    }
    MODULEENTRY32W me{};
    me.dwSize = sizeof(me);
    if (Module32FirstW(snap, &me)) {
        do {
            HMODULE mod = me.hModule;
            if (!mod) {
                mod = GetModuleHandleW(me.szModule);
            }
            if (mod) {
                PatchIatModule(mod, ctx);
            }
        } while (Module32NextW(snap, &me));
    }
    CloseHandle(snap);
    return ctx.patched;
}

HMODULE GetModuleBase(const wchar_t* name) {
    return GetModuleHandleW(name);
}

uint64_t QpcNow() {
    LARGE_INTEGER li{};
    QueryPerformanceCounter(&li);
    return static_cast<uint64_t>(li.QuadPart);
}

uint64_t Unix100NsNow() {
    FILETIME ft{};
    GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER ul;
    ul.LowPart = ft.dwLowDateTime;
    ul.HighPart = ft.dwHighDateTime;
    return ul.QuadPart;
}

bool CreateFrameMapping(uint32_t slotCount, uint32_t slotBytes) {
    if (g_frameView) {
        return true;
    }
    wchar_t name[128]{};
    swprintf_s(name, L"Local\\COH2AILAB_PLAYER_FRAME_V23_%lu", GetCurrentProcessId());

    const size_t size = kFrameHeaderSize + static_cast<size_t>(slotCount) * (kFrameSlotMetaSize + slotBytes);
    g_frameMapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                        static_cast<DWORD>(size >> 32), static_cast<DWORD>(size & 0xFFFFFFFF), name);
    if (!g_frameMapping) {
        return false;
    }
    g_frameView = static_cast<uint8_t*>(MapViewOfFile(g_frameMapping, FILE_MAP_ALL_ACCESS, 0, 0, size));
    if (!g_frameView) {
        CloseHandle(g_frameMapping);
        g_frameMapping = nullptr;
        return false;
    }
    g_slotCount = slotCount;
    g_slotBytes = slotBytes;

    auto* hdr = reinterpret_cast<FrameHeader*>(g_frameView);
    std::memset(g_frameView, 0, size);
    hdr->magic = kFrameMagic;
    hdr->version = kBridgeVersion;
    hdr->slot_count = slotCount;
    hdr->slot_bytes = slotBytes;
    hdr->sequence = 0;
    return CreatePlayerHistory(slotBytes);
}

void CloseFrameMapping() {
    ClosePlayerHistory();
    if (g_frameView) {
        UnmapViewOfFile(g_frameView);
        g_frameView = nullptr;
    }
    if (g_frameMapping) {
        CloseHandle(g_frameMapping);
        g_frameMapping = nullptr;
    }
}

bool WriteFrame(const uint8_t* pixels, uint32_t width, uint32_t height, uint32_t stride, uint32_t format) {
    if (!g_frameView || !pixels || width == 0 || height == 0) {
        return false;
    }
    auto* hdr = reinterpret_cast<FrameHeader*>(g_frameView);
    if (hdr->magic != kFrameMagic) {
        return false;
    }
    const uint64_t required = static_cast<uint64_t>(stride) * height;
    if (width > 16384 || height > 16384 || stride < static_cast<uint64_t>(width) * 4 ||
        required > g_slotBytes || required > UINT32_MAX || (format != 0 && format != 1)) return false;
    // A single global seqlock protects header, slot metadata AND pixels. Old
    // V1 left ready set while overwriting a slot, allowing torn observations.
    static SRWLOCK writer = SRWLOCK_INIT;
    AcquireSRWLockExclusive(&writer);
    auto* epoch = reinterpret_cast<volatile LONG*>(&hdr->reserved[0]);
    InterlockedIncrement(epoch); // odd before any write; full barrier
    const uint32_t bytes = static_cast<uint32_t>(required);
    uint32_t slot = hdr->sequence % std::max<uint32_t>(1u, g_slotCount);
    auto* meta = reinterpret_cast<FrameSlot*>(
        g_frameView + kFrameHeaderSize + static_cast<size_t>(slot) * (kFrameSlotMetaSize + g_slotBytes));
    uint8_t* dest = g_frameView + kFrameHeaderSize + static_cast<size_t>(slot) * (kFrameSlotMetaSize + g_slotBytes) + kFrameSlotMetaSize;

    meta->flags = 0;
    MemoryBarrier();
    std::memcpy(dest, pixels, bytes);
    meta->width = width;
    meta->height = height;
    meta->stride = stride;
    meta->format = format;
    meta->size = bytes;
    meta->reserved = 0;
    // 先写数据，最后置 ready 并递增全局序列。
    hdr->width = width;
    hdr->height = height;
    hdr->stride = stride;
    hdr->format = format;
    hdr->timestamp_qpc = QpcNow();
    hdr->timestamp_unix_100ns = Unix100NsNow();
    ++hdr->sequence;
    meta->sequence = hdr->sequence;
    MemoryBarrier();
    meta->flags = 1u;
    InterlockedIncrement(epoch); // even only after the complete publication
    const bool history_ok=WritePlayerHistory(pixels,width,height,stride,format);
    ReleaseSRWLockExclusive(&writer);
    return history_ok;
}

}  // namespace coh2hook
