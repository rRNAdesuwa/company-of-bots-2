param([switch]$Before)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pub = 'verified/phase3'
function Get-JepaEvidence {
    $paths = @(Get-ChildItem -File -LiteralPath 'verified/phase2' -Recurse -Force)
    $paths += @(Get-ChildItem -File -LiteralPath '../coh2_native_gym' -Force)
    $paths += @(Get-ChildItem -File -LiteralPath '../coh2_native_gym/hook/src' -Recurse -Force)
    $paths += Get-Item -LiteralPath '../coh2_native_gym/hook/CMakeLists.txt','../coh2_native_gym/hook/build/bin/Release/coh2_fastsim_bridge.dll'
    $root = (Resolve-Path ..).Path
    $files = [ordered]@{}
    foreach ($p in ($paths | Sort-Object FullName)) {
        $files[$p.FullName.Substring($root.Length+1).Replace('\','/')] = @(
            (Get-FileHash -LiteralPath $p.FullName -Algorithm SHA256).Hash, $p.LastWriteTimeUtc.Ticks.ToString())
    }
    $git = @(git --no-optional-locks status --porcelain=v1 --untracked-files=normal -- ../coh2_native_gym verified/phase2)
    if ($LASTEXITCODE) { throw 'git status failed' }
    [ordered]@{utc=[DateTime]::UtcNow.ToString('o'); git=$git; files=$files}
}
$snap = Get-JepaEvidence
$start = "$pub/before.json"
if ($Before) {
    if (Test-Path -LiteralPath $start) { throw 'already recorded' }
    $snap | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 -LiteralPath $start
} else {
    $base = Get-Content -Encoding utf8 -Raw -LiteralPath $start | ConvertFrom-Json
    $snap.same = (($base.files | ConvertTo-Json -Depth 5 -Compress) -ceq ($snap.files | ConvertTo-Json -Depth 5 -Compress)) -and (($base.git -join ';') -ceq ($snap.git -join ';'))
    $snap | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 -LiteralPath "$pub/after.json"
    if (!$snap.same) { throw 'isolation check changed' }
}
$snap.git
$snap.files.Count
