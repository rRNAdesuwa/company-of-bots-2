# One-Click Unattended CPU Training Launcher for CoH2 High-Fidelity LNN-MoE Lab
# Zero raw match dumps on disk ("边打边训练，用过的数据直接清理") — only ~234 KB atomic checkpoints + CSV ledger!
param(
    [ValidateSet("both", "soviet", "german", "selfplay", "benchmark", "eval", "trace")]
    [string]$Mode = "both",
    [ValidateSet("easy", "standard", "hard", "expert", "selfplay")]
    [string]$MaxTier = "easy",
    [int]$MinTierGens = 25,
    [int]$Pop = 64,
    [int]$MaxGens = 300,
    [int]$SpRounds = 20,
    [int]$SpGens = 30,
    [double]$TargetExpertWR = 80.0,
    [int]$Threads = 24,
    [switch]$Fresh
)

$ErrorActionPreference = "Stop"
$LabDir  = $PSScriptRoot
$MapsDir = Join-Path $LabDir "maps"
$CkptDir = Join-Path $LabDir "checkpoints"
$ExePath = Join-Path $LabDir "coh2_trainer.exe"
$DllPath = Join-Path $LabDir "coh2_live_infer.dll"

# 1. Locate GCC (PATH or MSYS2 or WinLibs)
$gcc = (Get-Command gcc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1)
if (-not $gcc -and (Test-Path "C:\msys64\ucrt64\bin\gcc.exe")) { $gcc = "C:\msys64\ucrt64\bin\gcc.exe" }
if (-not $gcc) {
    $wl = Get-ChildItem (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\*WinLibs*\mingw64\bin\gcc.exe") -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($wl) { $gcc = $wl.FullName }
}
if (-not $gcc) { throw "GCC not found. Install WinLibs GCC or MSYS2 UCRT64." }

# 2. Build zero-warning optimized C11 trainer + live inference DLL
Write-Host "[build] Compiling CoH2 High-Fidelity LNN-MoE Trainer & Live DLL..." -ForegroundColor Cyan
& $gcc -std=c11 -O3 -march=native -ffast-math -Wall -Wextra -I $LabDir (Join-Path $LabDir "coh2_trainer.c") -o $ExePath -lm -static-libgcc
if ($LASTEXITCODE -ne 0) { throw "coh2_trainer.c compilation failed" }
& $gcc -std=c11 -O3 -march=native -ffast-math -shared -Wall -Wextra -I $LabDir (Join-Path $LabDir "coh2_live_dll.c") -o $DllPath -lm -static-libgcc
if ($LASTEXITCODE -ne 0) { throw "coh2_live_dll.c compilation failed" }

# 3. Launch training (resumes automatically unless -Fresh)
$argsList = @(
    "--maps-dir", $MapsDir,
    "--ckpt-dir", $CkptDir,
    "--mode", $Mode,
    "--max-tier", $MaxTier,
    "--min-tier-gens", $MinTierGens,
    "--threads", $Threads,
    "--pop", $Pop,
    "--max-gens", $MaxGens,
    "--sp-rounds", $SpRounds,
    "--sp-gens", $SpGens,
    "--target", $TargetExpertWR
)
if ($Fresh) { $argsList += "--fresh" }

Write-Host "[run] Mode=$Mode MaxTier=$MaxTier MinTierGens=$MinTierGens Threads=$Threads Pop=$Pop (Zero raw logs on disk)" -ForegroundColor Green
& $ExePath @argsList
