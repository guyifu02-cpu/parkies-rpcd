# 演示脚本：自检 → E1 主对比 → E7 典型日轨迹 → A5 信号消融
# 用法：  .\demo.ps1
# 若被策略拦截： powershell -ExecutionPolicy Bypass -File .\demo.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$env:PYTHONIOENCODING = "utf-8"
$env:OMP_NUM_THREADS = "1"

$PY = "C:\Users\10078\anaconda3\python.exe"
if (-not (Test-Path $PY)) { $PY = "python" }

function Step($title, $block) {
    Write-Host ""
    Write-Host ("=" * 66) -ForegroundColor Cyan
    Write-Host ("  " + $title) -ForegroundColor Cyan
    Write-Host ("=" * 66) -ForegroundColor Cyan
    $t0 = Get-Date
    & $block
    Write-Host ("  -> yongshi {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds) -ForegroundColor Green
}

Step "1/4  zi-jian (smoke)" {
    & $PY main.py smoke
}

Step "2/4  E1 zhu-dui-bi: RPCD-LyDDPG vs Rule (20 lun / seed 2024)" {
    & $PY main.py run E1 --episodes 20 --eval-every 10 --seeds 2024 --methods "RPCD-LyDDPG" "Rule" --out demo_e1
}

Step "3/4  E7 dian-xing-ri gui-ji (30 lun / seed 2024)" {
    & $PY main.py run E7 --episodes 30 --eval-every 10 --seeds 2024 --out demo_e7
}

Step "4/4  A5 RPCD xin-hao xiao-rong (5 lun / seed 2024)" {
    & $PY main.py run A5 --episodes 5 --eval-every 5 --seeds 2024 --out demo_a5
}

Write-Host ""
Write-Host "DONE. Results:" -ForegroundColor Yellow
Write-Host "  demo_e1\E1_main_feasibility\E1_episode_metrics.csv"
Write-Host "  demo_e7\E7_queue_trace\E7_trace_timeseries.csv"
Write-Host "  demo_a5\*.csv"
