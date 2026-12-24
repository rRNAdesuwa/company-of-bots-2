param(
    [string]$Python = (Get-Command python -ErrorAction Stop).Source,
    [ValidateRange(1, 64)][int]$Jobs = 2
)
$ErrorActionPreference='Stop'
foreach ($mode in 'OFF','ON') {
    $folder=if($mode -eq 'ON'){'realtime_unified_1v1_v2'}else{'unified_1v1_v2'}
    $dir=Join-Path $PSScriptRoot "../build/$folder"
    & cmake -S $PSScriptRoot -B $dir -G 'Visual Studio 17 2022' -A x64 "-DPython3_EXECUTABLE=$Python" "-DCOH2_GYM_VISIBLE_DUEL=$mode"
    if ($LASTEXITCODE) {throw "configure $folder"}
    & cmake --build $dir --config Release --parallel $Jobs
    if ($LASTEXITCODE) {throw "build $folder"}
    & ctest --test-dir $dir -C Release --output-on-failure
    if ($LASTEXITCODE) {throw "test $folder"}
}
