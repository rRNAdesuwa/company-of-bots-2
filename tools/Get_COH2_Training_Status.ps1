$ErrorActionPreference = 'Stop'
$taskPython = 'C:\Users\14108\.conda\envs\Promoter_COH2\python.exe'
$taskInspector = Join-Path (Split-Path $PSScriptRoot -Parent) 'fresh_start_20261004\orchestrator\status.py'
& $taskPython -B $taskInspector
