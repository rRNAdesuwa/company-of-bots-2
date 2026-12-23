$ErrorActionPreference='Stop'
$python='C:/Users/14108/.conda/envs/Promoter_COH2/python.exe'
foreach ($mode in 'OFF','ON') {
    $folder=if($mode -eq 'ON'){'realtime_unified_1v1_v2'}else{'unified_1v1_v2'}
    $dir=Join-Path $PSScriptRoot "../build/$folder"
    & cmake -S $PSScriptRoot -B $dir -G 'Visual Studio 17 2022' -A x64 "-DPython3_EXECUTABLE=$python" "-DCOH2_GYM_VISIBLE_DUEL=$mode"
    if ($LASTEXITCODE) {throw "configure $folder"}
    & cmake --build $dir --config Release --parallel 5
    if ($LASTEXITCODE) {throw "build $folder"}
    & ctest --test-dir $dir -C Release -V
    if ($LASTEXITCODE) {throw "test $folder"}
}
