#pragma once

#include <windows.h>
#include <cstdint>

namespace promoter_session {

enum class BootstrapState : uint32_t {
    Idle = 0,
    Requested = 1,
    Running = 2,
    Completed = 3,
    RejectedBuild = 4,
    RejectedSteamPath = 5,
    Faulted = 6,
};

using LogFn = void (*)(const char*, ...);

void SetLogger(LogFn logger);
bool RequestBootstrap(DWORD executionThreadId);
bool RequestRestart(const char* scenario);
// Only requests a normal native commander-selection command for the verified OWN player.
bool RequestOwnedCommander(uint32_t playerId);
void TickBootstrapOnConfiguredThread();
BootstrapState State();
DWORD ExecutionThreadId();

}  // namespace promoter_session
