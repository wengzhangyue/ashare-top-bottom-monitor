"""
Build static GitHub Pages bundle under ./site/ for A-share 7-Index Top/Bottom Monitor (V3).

Usage:
  python src/build_pages.py                        # Build site/ from cached ./data
  python src/build_pages.py --refresh-best-effort  # Try refreshing AKShare; keep cached CSVs on any upstream error
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from backtest import run_full_backtest  # noqa: E402
from collect import (  # noqa: E402
    fetch_indices,
    fetch_market_and_valuation,
    fetch_sw_industries,
    write_manifest,
)
from monitor_data import enrich_monitor_payload  # noqa: E402

SITE_DIR = ROOT / "site"
WEB_HTML = ROOT / "web" / "monitor.html"


def refresh_best_effort() -> None:
    """Refresh each AKShare source independently; never fail the whole build if one source throttles overseas."""
    steps = [
        ("7 Target Indices", lambda: fetch_indices(force=True)),
        ("Market & Valuation Factors", lambda: fetch_market_and_valuation(force=True)),
        ("31 Shenwan Industries", lambda: fetch_sw_industries(force=True)),
    ]
    for label, fn in steps:
        try:
            print(f"[PagesBuild] Best-effort refresh: {label}...")
            fn()
        except Exception as exc:
            print(f"[PagesBuild] WARN skipped/partial failure in {label}: {type(exc).__name__}: {exc}")
    try:
        write_manifest()
    except Exception as exc:
        print(f"[PagesBuild] WARN manifest update skipped: {exc}")


def build_site(repo_slug: str = "wengzhangyue/ashare-top-bottom-monitor") -> Path:
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    bt_res = run_full_backtest()
    payload = enrich_monitor_payload(bt_res)

    payload["deploy_meta"] = {
        "built_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "repo": repo_slug,
        "actions_url": f"https://github.com/{repo_slug}/actions",
    }

    json_str = json.dumps(payload, ensure_ascii=False)
    ver_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M")

    (SITE_DIR / "monitor_payload.json").write_text(json_str, encoding="utf-8")
    (SITE_DIR / "monitor_data.js").write_text(
        f"window.__MONITOR_PAYLOAD__ = {json_str};\n", encoding="utf-8"
    )
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # Render static-friendly index.html referencing ./monitor_data.js with cache-busting query string
    tpl = WEB_HTML.read_text(encoding="utf-8")
    static_html = tpl.replace(
        '<script src="../output/monitor_data.js"></script>',
        f'<script src="./monitor_data.js?v={ver_tag}"></script>',
    )
    (SITE_DIR / "index.html").write_text(static_html, encoding="utf-8")

    print(
        f"[PagesBuild] Static site built -> {SITE_DIR} "
        f"(trade_date={payload['market']['date']}, regime={payload['market']['regime']})"
    )
    return SITE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GitHub Pages static monitor site")
    parser.add_argument(
        "--refresh-best-effort",
        action="store_true",
        help="Attempt AKShare refresh per source while preserving cached data on network errors",
    )
    parser.add_argument(
        "--repo",
        default="wengzhangyue/ashare-top-bottom-monitor",
        help="GitHub owner/repo slug for Actions link",
    )
    args = parser.parse_args()

    if args.refresh_best_effort:
        refresh_best_effort()
    build_site(repo_slug=args.repo)


if __name__ == "__main__":
    main()
