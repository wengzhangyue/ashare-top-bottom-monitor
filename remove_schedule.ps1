# Remove Windows Scheduled Tasks for A-share Top/Bottom Monitor (V3)

foreach ($name in @("AStockMonitor_DailyPush_1730", "AStockMonitor_DailyPush_2030")) {
    Write-Host "Deleting scheduled task $name..."
    & schtasks.exe /Delete /TN $name /F
}
