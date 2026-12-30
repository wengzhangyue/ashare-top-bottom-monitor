"""
Build rich live-monitoring JSON payload for the interactive A-share 7-Index Monitor Dashboard.

Includes:
- 7-index real-time traffic-light cards with exact Layer-1/2/3 checklists & confirm target prices
- 31 Shenwan Level-1 industry live heatmap (MA20/MA60 status, 20d return, 250d drawdown)
- Historical V3 vs V2 time series, episodes, backtest benchmarks, OOS split, and sensitivity grid
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from backtest import OUT_DIR, run_full_backtest
from collect import INDICES, SW_DIR
from render_report import build_payload


def _clean(v, d: int = 4):
    if v is None or pd.isna(v) or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    return round(float(v), d)


def build_sw_industry_snapshot() -> List[Dict]:
    """Compute latest status for all 31 Shenwan Level-1 industries from cached daily CSVs."""
    meta_path = SW_DIR / "_sw1_meta.csv"
    name_map: Dict[str, str] = {}
    if meta_path.exists():
        meta = pd.read_csv(meta_path, dtype=str)
        name_map = dict(zip(meta["指数代码"].astype(str), meta["指数名称"].astype(str)))

    rows: List[Dict] = []
    for p in sorted(SW_DIR.glob("801*.csv")):
        code = p.stem
        df = pd.read_csv(p, usecols=["日期", "收盘"])
        df["日期"] = pd.to_datetime(df["日期"])
        df["收盘"] = pd.to_numeric(df["收盘"], errors="coerce")
        df = df.dropna().sort_values("日期").reset_index(drop=True)
        if len(df) < 60:
            continue
        c = df["收盘"]
        last_c = float(c.iloc[-1])
        ma20 = float(c.rolling(20).mean().iloc[-1])
        ma60 = float(c.rolling(60).mean().iloc[-1])
        ret20 = float(c.iloc[-1] / c.iloc[-21] - 1.0) if len(c) > 21 else 0.0
        high250 = float(c.rolling(250, min_periods=120).max().iloc[-1])
        dd250 = last_c / high250 - 1.0
        rows.append(
            {
                "code": code,
                "name": name_map.get(code, code),
                "date": df["日期"].iloc[-1].strftime("%Y-%m-%d"),
                "close": round(last_c, 2),
                "above_ma20": last_c > ma20,
                "above_ma60": last_c > ma60,
                "ret20": round(ret20, 4),
                "dd250": round(dd250, 4),
            }
        )
    rows.sort(key=lambda r: r["dd250"])
    return rows


def enrich_monitor_payload(bt_res: Dict) -> Dict:
    payload = build_payload(bt_res)
    v3_frames: Dict[str, pd.DataFrame] = bt_res["v3_frames"]
    v3_eps: Dict[str, pd.DataFrame] = bt_res["v3_eps"]

    # Enrich each index with exact checklists, dynamic target prices, and last confirmed signal
    for item in payload["indices"]:
        code = item["code"]
        df = v3_frames[code]
        r = df.iloc[-1]
        close = float(r["close"])
        th = float(r["adaptive_thresh"])
        st = int(r["v3_state"])
        dyn_ext = _clean(r["v3_dyn_extreme"], 2)

        # Confirmation progress when in active Watch state
        watch_progress = None
        if st == 1 and dyn_ext is not None and dyn_ext > 0:
            rebound = close / dyn_ext - 1.0
            target_px = dyn_ext * (1.0 + th)
            watch_progress = {
                "type": "BOTTOM_WATCH",
                "extreme_close": dyn_ext,
                "current_move": round(rebound, 4),
                "required_move": round(th, 4),
                "target_close": round(target_px, 2),
                "gap_pct": round(target_px / close - 1.0, 4),
                "progress_pct": round(max(0.0, min(1.0, rebound / max(th, 1e-6))) * 100.0, 1),
                "ma20_ready": bool(close > float(r["ma20"])) if pd.notna(r["ma20"]) else False,
                "ma20": _clean(r["ma20"], 2),
            }
        elif st == -1 and dyn_ext is not None and dyn_ext > 0:
            pullback = 1.0 - close / dyn_ext
            target_px = dyn_ext * (1.0 - th)
            watch_progress = {
                "type": "TOP_WATCH",
                "extreme_close": dyn_ext,
                "current_move": round(pullback, 4),
                "required_move": round(th, 4),
                "target_close": round(target_px, 2),
                "gap_pct": round(target_px / close - 1.0, 4),
                "progress_pct": round(max(0.0, min(1.0, pullback / max(th, 1e-6))) * 100.0, 1),
                "ma20_ready": bool(close < float(r["ma20"])) if pd.notna(r["ma20"]) else False,
                "ma20": _clean(r["ma20"], 2),
            }

        # Exact Layer 1 & Layer 2 checklist items
        item["checks"] = {
            "bot_l1": [
                {
                    "label": "3Y+5Y ERP分位 ≥ 84% (或3Y ≥ 90%)",
                    "ok": bool(r["bot_l1_val"]),
                    "val": f"{r['erp_pct_blend']*100:.1f}%" if pd.notna(r["erp_pct_blend"]) else "—",
                },
                {
                    "label": f"500日回撤 ≤ {r['bot_dd_req']*100:.1f}%",
                    "ok": bool(r["bot_l1_dd"]),
                    "val": f"{r['dd_500']*100:.1f}%",
                },
                {
                    "label": "距250日低点 ≤ +4.5%",
                    "ok": bool(r["bot_l1_near"]),
                    "val": f"+{r['dist_low_250']*100:.1f}%",
                },
            ],
            "bot_l2": [
                {"label": "行业宽度出清 (MA60≤22% 或 行业回撤中位≤-22%)", "ok": bool(r["b_l2_breadth"])},
                {"label": "估值底验证 (破净分位≥75% 或 PB分位≤18%)", "ok": bool(r["b_l2_val_conf"])},
                {"label": "杠杆去化 (两融60日增速≤-4% 或 回落≥8%)", "ok": bool(r["b_l2_margin"])},
                {"label": "情绪极值 (缩量冷清 或 恐慌放量杀跌)", "ok": bool(r["b_l2_sentiment"])},
            ],
            "top_l1": [
                {
                    "label": "3Y+5Y ERP分位 ≤ 16% 且 5Y ≤ 22%",
                    "ok": bool(r["top_l1_val"]),
                    "val": f"{r['erp_pct_blend']*100:.1f}%" if pd.notna(r["erp_pct_blend"]) else "—",
                },
                {
                    "label": f"500日涨幅 ≥ +{r['top_rally_req']*100:.1f}%",
                    "ok": bool(r["top_l1_rally"]),
                    "val": f"+{r['rally_500']*100:.1f}%",
                },
                {
                    "label": "距250日高点 ≥ -4.0%",
                    "ok": bool(r["top_l1_near"]),
                    "val": f"{r['dist_high_250']*100:.1f}%",
                },
            ],
            "top_l2": [
                {"label": "行业宽度背离 (MA60占比自高点回落≥15%)", "ok": bool(r["t_l2_breadth"])},
                {"label": "交易拥挤过热 (拥挤度分位≥78% 或 放量≥1.55x)", "ok": bool(r["t_l2_crowd"])},
                {"label": "杠杆高位过热/见顶减速 (两融分位≥78%)", "ok": bool(r["t_l2_margin"])},
                {"label": "高位动量钝化滞涨 (20日动量回落+波动放大)", "ok": bool(r["t_l2_fade"])},
            ],
        }
        item["watch_progress"] = watch_progress
        item["ma20"] = _clean(r["ma20"], 2)
        item["ma60"] = _clean(r["ma60"], 2)
        item["natr20"] = _clean(r["natr20"], 4)

        # Last confirmed V3 signal
        ep_df = v3_eps[code]
        last_conf = None
        if ep_df is not None and not ep_df.empty:
            confs = ep_df[ep_df["confirmed"]]
            if not confs.empty:
                lc = confs.iloc[-1]
                ret_since = close / float(lc["end_close"]) - 1.0
                last_conf = {
                    "direction": str(lc["direction"]),
                    "date": pd.Timestamp(lc["end_date"]).strftime("%Y-%m-%d"),
                    "close": _clean(lc["end_close"], 2),
                    "ret_since": round(ret_since, 4),
                }
        item["last_confirmed"] = last_conf

    # Suggested portfolio action summary based on multi-index regime
    bot_watch_names = [x["name"] for x in payload["indices"] if x["state"] == 1]
    bot_conf_names = [x["name"] for x in payload["indices"] if x["state"] == 2]
    top_watch_names = [x["name"] for x in payload["indices"] if x["state"] == -1]
    top_conf_names = [x["name"] for x in payload["indices"] if x["state"] == -2]
    near_bot_names = [x["name"] for x in payload["indices"] if x["state"] == 0 and (x["bot_pressure"] or 0) >= 80]

    notes = []
    if bot_conf_names:
        notes.append(f"右侧底部已确认：{'、'.join(bot_conf_names)}（可逐步提升权益仓位至高配区间）")
    if bot_watch_names:
        notes.append(f"进入左侧底部警戒：{'、'.join(bot_watch_names)}（估值与行业宽度已充分出清，重点盯防 ATR 自适应反弹 + 站上 MA20 确认信号）")
    if near_bot_names:
        notes.append(f"临近底部警戒区：{'、'.join(near_bot_names)}（底部压力 ≥ 80，保持密切跟踪）")
    if top_conf_names:
        notes.append(f"右侧顶部已确认：{'、'.join(top_conf_names)}（建议果断防守降仓）")
    if top_watch_names:
        notes.append(f"进入顶部警戒区：{'、'.join(top_watch_names)}（允许顺趋势持有但收紧移动止盈，防范跌破自适应回落线）")
    if not notes:
        notes.append("七大指数均处于中性观望区，建议维持基准配置并跟踪跨风格强弱变化。")

    payload["action_summary"] = {
        "bot_watch_names": bot_watch_names,
        "bot_conf_names": bot_conf_names,
        "top_watch_names": top_watch_names,
        "top_conf_names": top_conf_names,
        "near_bot_names": near_bot_names,
        "notes": notes,
    }
    payload["sw_industries"] = build_sw_industry_snapshot()

    out_json = OUT_DIR / "monitor_payload.json"
    json_str = json.dumps(payload, ensure_ascii=False)
    out_json.write_text(json_str, encoding="utf-8")

    # Also write JS global bundle so web/monitor.html works directly via file:// with zero server
    out_js = OUT_DIR / "monitor_data.js"
    out_js.write_text(f"window.__MONITOR_PAYLOAD__ = {json_str};\n", encoding="utf-8")

    # Also write standalone embedded HTML files (output/live_monitor_v3.html & root 监控看板.html)
    web_tpl = OUT_DIR.parent / "web" / "monitor.html"
    if web_tpl.exists():
        tpl = web_tpl.read_text(encoding="utf-8")
        embedded = tpl.replace("/*__EMBEDDED_PAYLOAD__*/null", json_str)
        (OUT_DIR / "live_monitor_v3.html").write_text(embedded, encoding="utf-8")
        (OUT_DIR.parent / "监控看板.html").write_text(embedded, encoding="utf-8")
    return payload


def build_and_save_monitor_payload() -> Dict:
    bt_res = run_full_backtest()
    return enrich_monitor_payload(bt_res)


if __name__ == "__main__":
    p = build_and_save_monitor_payload()
    print(f"[MonitorData] Saved monitor_payload.json ({p['market']['date']}, {len(p['sw_industries'])} SW industries)")
