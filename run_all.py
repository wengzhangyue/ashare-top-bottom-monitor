"""
End-to-end runner for the A-share 7-Index Top/Bottom Monitor (V3).

Usage:
  python run_all.py             # Use cached ./data if present, run backtest + render HTML & PNG
  python run_all.py --refresh   # Re-fetch fresh data from AKShare before running
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from backtest import run_full_backtest  # noqa: E402
from collect import collect_all  # noqa: E402
from monitor_data import enrich_monitor_payload  # noqa: E402
from render_report import render_dashboard_and_pngs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A-share 7-Index Top/Bottom Monitor (V3)")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch fresh data from AKShare")
    args = parser.parse_args()

    collect_all(force=args.refresh)
    bt_res = run_full_backtest()
    enrich_monitor_payload(bt_res)
    outputs = render_dashboard_and_pngs(bt_res)

    print("\n================ LATEST 7-INDEX MONITOR SNAPSHOT ================")
    for idx in bt_res["regime"].tail(1).to_dict(orient="records"):
        print(
            f"Date: {str(idx['date'])[:10]} | Regime: {idx['market_regime']} | "
            f"BotWatch: {int(idx['bot_watch_cnt'])} | TopWatch: {int(idx['top_watch_cnt'])} | "
            f"Above MA60: {int(idx['above_ma60_cnt'])}/7"
        )
    print("\nGenerated artifacts:")
    for k, p in outputs.items():
        print(f"  {k:14s}: {p}")


if __name__ == "__main__":
    main()
