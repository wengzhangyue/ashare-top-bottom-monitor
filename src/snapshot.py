"""
High-DPI dashboard snapshot renderer for daily Feishu & Email push.

Uses local headless Microsoft Edge against the offline standalone HTML dashboard
so every snapshot is pixel-crisp (2x DPI) and requires zero external network/CDNs.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict

from backtest import OUT_DIR
from collect import ROOT_DIR

EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
SNAP_DIR = OUT_DIR / "snapshots"
SNAP_DIR.mkdir(parents=True, exist_ok=True)


def capture_daily_snapshots(trade_date: str) -> Dict[str, Path]:
    """
    Capture two crisp 2x-DPI PNG snapshots for the given trade_date:
      1) console_png : Live Monitoring Console (Action Banner + L2 Barometer + 7 Index Cards + Checklist + 31 SW Heatmap)
      2) chart_png   : Full V3 vs V2 Visual Overview (7-Index Matrix + CSI 300 Chart + ERP/Breadth + Equity Curve)
    """
    if not EDGE_EXE.exists():
        raise FileNotFoundError(f"Microsoft Edge not found at {EDGE_EXE}")

    live_html = ROOT_DIR / "监控看板.html"
    if not live_html.exists():
        live_html = OUT_DIR / "live_monitor_v3.html"
    if not live_html.exists():
        raise FileNotFoundError("Standalone monitor HTML not found; run monitor_data.py first.")

    overview_html = OUT_DIR / "dashboard_v3.html"

    console_png = SNAP_DIR / f"{trade_date}_monitor_console.png"
    chart_png = SNAP_DIR / f"{trade_date}_hs300_overview.png"

    jobs = [
        (live_html, console_png, "1560,2180"),
    ]
    if overview_html.exists():
        jobs.append((overview_html, chart_png, "1600,2150"))

    results: Dict[str, Path] = {}
    for src_html, dst_png, win_size in jobs:
        cmd = [
            str(EDGE_EXE),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={win_size}",
            "--virtual-time-budget=3500",
            f"--screenshot={dst_png.resolve()}",
            src_html.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if not dst_png.exists() or dst_png.stat().st_size < 10_000:
            raise RuntimeError(
                f"Edge snapshot failed for {src_html.name}: rc={res.returncode}, stderr={res.stderr[:240]}"
            )
        key = "console" if dst_png == console_png else "overview"
        results[key] = dst_png

    # Also update stable latest symlinks/copies for convenience
    for key, path in results.items():
        latest = SNAP_DIR / f"latest_{key}.png"
        latest.write_bytes(path.read_bytes())

    return results
