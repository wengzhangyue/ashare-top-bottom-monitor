# Register Windows Scheduled Tasks for A-share Top/Bottom Monitor (V3)
# Runs Mon-Fri at 17:30 (primary) and 20:30 (fallback check with deduplication).

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = (Get-Command python).Source
$ScriptPath = Join-Path $ProjectDir "src\daily_push.py"
$WrapperBat = Join-Path $ProjectDir "run_daily_push.bat"

# Create a clean .bat wrapper so working directory & UTF-8 encoding are always preserved
@"
@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "$ProjectDir"
"$PythonExe" "$ScriptPath"
"@ | Set-Content -Path $WrapperBat -Encoding ASCII

$Tasks = @(
    @{ Name = "AStockMonitor_DailyPush_1730"; Time = "17:30" },
    @{ Name = "AStockMonitor_DailyPush_2030"; Time = "20:30" }
)

foreach ($t in $Tasks) {
    $name = $t.Name
    $time = $t.Time
    Write-Host "Registering scheduled task $name (Mon-Fri $time)..."
    & schtasks.exe /Create /F /SC WEEKLY /D MON,TUE,WED,THU,FRI /TN $name /TR "`"$WrapperBat`"" /ST $time
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create scheduled task $name (exit code $LASTEXITCODE)"
    }
}

Write-Host "`nVerifying registered tasks:"
foreach ($t in $Tasks) {
    & schtasks.exe /Query /TN $t.Name /FO LIST | Select-String -Pattern "TaskName|Next Run Time|Status|Task To Run|任务名|下次运行时间|状态|要运行的任务"
}
