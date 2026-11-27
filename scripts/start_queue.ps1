param([string]$Plan="configs/training.yaml")
$ErrorActionPreference="Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$pidFile="logs/queue.pid"
if (Test-Path $pidFile) {
    $prior=Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue
    if ($prior -and $prior.Path -eq (Resolve-Path .venv/Scripts/python.exe).Path) {
        throw "Queue already active at PID $($prior.Id)"
    }
}
$p=Start-Process -FilePath .venv/Scripts/python.exe -ArgumentList '-u','scripts/train_queue.py','--plan',$Plan -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -RedirectStandardOutput logs/queue.out -RedirectStandardError logs/queue.err -PassThru
$p.Id | Set-Content $pidFile
Write-Output "Queue PID $($p.Id)"
