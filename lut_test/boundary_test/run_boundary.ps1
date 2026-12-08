param(
    [ValidateSet("0","1","2","all")][string]$Stage="all",
    [string]$Python="D:\ProgramData\Miniconda3\envs\aichip\python.exe"
)
$env:PYTHONDONTWRITEBYTECODE="1"
& $Python -B (Join-Path $PSScriptRoot "run.py") --stage $Stage
exit $LASTEXITCODE
