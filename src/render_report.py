"""
Self-contained Interactive HTML Dashboard + Headless Edge High-DPI PNG Generator
for the A-share 7-Index Top/Bottom Monitor (V3 vs V2).

Zero external CDN dependencies: renders crisp interactive Canvas/SVG charts offline in any browser.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from collect import INDICES, ROOT_DIR
from backtest import OUT_DIR, simulate_timing

EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _clean_float(val, digits: int = 4):
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    if pd.isna(val):
        return None
    return round(float(val), digits)


def _state_label(st: int) -> str:
    return {
        2: "底部确认",
        1: "底部警戒",
        0: "中性观望",
        -1: "顶部警戒",
        -2: "顶部确认",
    }.get(int(st), "中性观望")


def build_payload(bt_res: Dict) -> Dict:
    summary_df: pd.DataFrame = bt_res["summary"]
    oos_df: pd.DataFrame = bt_res["oos"]
    sens_df: pd.DataFrame = bt_res["sensitivity"]
    audit: Dict = bt_res["audit"]
    regime_df: pd.DataFrame = bt_res["regime"]
    v2_frames: Dict[str, pd.DataFrame] = bt_res["v2_frames"]
    v3_frames: Dict[str, pd.DataFrame] = bt_res["v3_frames"]
    v2_eps: Dict[str, pd.DataFrame] = bt_res["v2_eps"]
    v3_eps: Dict[str, pd.DataFrame] = bt_res["v3_eps"]

    latest_reg = regime_df.iloc[-1]
    latest_date = pd.Timestamp(latest_reg["date"]).strftime("%Y-%m-%d")

    # Latest shared Layer-2 market snapshot (from 000300 daily table)
    m_row = v3_frames["000300"].iloc[-1]
    market_snapshot = {
        "date": latest_date,
        "regime": str(latest_reg["market_regime"]),
        "bot_watch_cnt": int(latest_reg["bot_watch_cnt"]),
        "top_watch_cnt": int(latest_reg["top_watch_cnt"]),
        "above_ma60_cnt": int(latest_reg["above_ma60_cnt"]),
        "rs60_large_vs_small": _clean_float(latest_reg["rs60_large_vs_small"], 4),
        "rs60_growth_vs_div": _clean_float(latest_reg["rs60_growth_vs_div"], 4),
        "breadth_ma60": _clean_float(m_row["breadth_ma60"], 4),
        "breadth_ma20": _clean_float(m_row["breadth_ma20"], 4),
        "ind_dd250_med": _clean_float(m_row["ind_dd250_med"], 4),
        "congestion": _clean_float(m_row["congestion"], 4),
        "congestion_pct_750": _clean_float(m_row["congestion_pct_750"], 4),
        "below_net_ratio": _clean_float(m_row["below_net_ratio"], 4),
        "below_net_pct_750": _clean_float(m_row["below_net_pct_750"], 4),
        "margin_bal": _clean_float(m_row["margin_bal"], 2),
        "margin_roc_60": _clean_float(m_row["margin_roc_60"], 4),
        "margin_pct_750": _clean_float(m_row["margin_pct_750"], 4),
    }

    indices_payload: List[Dict] = []
    series_payload: Dict[str, Dict] = {}

    for meta in INDICES:
        code = meta["code"]
        v3 = v3_frames[code]
        v2 = v2_frames[code]
        last = v3.iloc[-1]

        # Summary rows for V2 and V3
        s_v2 = summary_df[(summary_df["code"] == code) & (summary_df["model"] == "V2")].iloc[0]
        s_v3 = summary_df[(summary_df["code"] == code) & (summary_df["model"] == "V3")].iloc[0]
        eval_start = str(s_v3["eval_start"])

        # Re-extract equity curves for plotting
        tm2 = simulate_timing(v2, "v2_state", "v2_event", eval_start=eval_start, alloc_mode="cycle")
        tm3 = simulate_timing(v3, "v3_state", "v3_event", eval_start=eval_start, alloc_mode="cycle")

        # Keep chart data from 2013-01-01 onwards (or index start if later) for crisp rendering
        sub3 = v3[v3["date"] >= pd.Timestamp("2013-01-01")].copy().reset_index(drop=True)
        sub2 = v2[v2["date"] >= pd.Timestamp("2013-01-01")].copy().reset_index(drop=True)

        # Merge equity curves onto sub3 dates
        eq_df = pd.DataFrame(
            {
                "date": pd.to_datetime(tm3["dates"]),
                "nav_v3": tm3["nav_strat"],
                "nav_bh": tm3["nav_bh"],
                "nav_fx": tm3["nav_fixed"],
            }
        )
        eq2_df = pd.DataFrame({"date": pd.to_datetime(tm2["dates"]), "nav_v2": tm2["nav_strat"]})
        sub3 = pd.merge(sub3, eq_df, on="date", how="left")
        sub3 = pd.merge(sub3, eq2_df, on="date", how="left")
        sub3 = pd.merge(sub3, sub2[["date", "v2_state", "v2_event"]], on="date", how="left")

        def _ep_records(ep_df: pd.DataFrame) -> List[Dict]:
            if ep_df is None or ep_df.empty:
                return []
            recs = []
            for _, r in ep_df.iterrows():
                recs.append(
                    {
                        "direction": str(r["direction"]),
                        "start_date": pd.Timestamp(r["start_date"]).strftime("%Y-%m-%d"),
                        "end_date": pd.Timestamp(r["end_date"]).strftime("%Y-%m-%d"),
                        "confirmed": bool(r["confirmed"]),
                        "exit_reason": str(r["exit_reason"]),
                        "start_close": _clean_float(r["start_close"], 2),
                        "end_close": _clean_float(r["end_close"], 2),
                        "confirm_thresh": _clean_float(r.get("confirm_thresh", 0.08), 4),
                        "max_l2_score": int(r["max_l2_score"]) if "max_l2_score" in r and pd.notna(r["max_l2_score"]) else None,
                        "warn_ret_120d": _clean_float(r.get("warn_ret_120d"), 4),
                        "conf_ret_120d": _clean_float(r.get("conf_ret_120d"), 4),
                        "conf_mae_120d": _clean_float(r.get("conf_mae_120d"), 4),
                    }
                )
            return recs

        bot_l1_cnt = int(bool(last["bot_l1_val"])) + int(bool(last["bot_l1_dd"])) + int(bool(last["bot_l1_near"]))
        top_l1_cnt = int(bool(last["top_l1_val"])) + int(bool(last["top_l1_rally"])) + int(bool(last["top_l1_near"]))

        indices_payload.append(
            {
                "code": code,
                "name": meta["name"],
                "style": meta["style"],
                "eval_start": eval_start,
                "close": _clean_float(last["close"], 2),
                "erp": _clean_float(last["erp"], 4),
                "erp_pct_blend": _clean_float(last["erp_pct_blend"], 4),
                "pe_daily": _clean_float(last["pe_daily"], 2),
                "dd_500": _clean_float(last["dd_500"], 4),
                "rally_500": _clean_float(last["rally_500"], 4),
                "adaptive_thresh": _clean_float(last["adaptive_thresh"], 4),
                "state": int(last["v3_state"]),
                "state_label": _state_label(int(last["v3_state"])),
                "bot_l1_cnt": bot_l1_cnt,
                "top_l1_cnt": top_l1_cnt,
                "bot_l2_score": int(last["bot_l2_score"]),
                "top_l2_score": int(last["top_l2_score"]),
                "bot_pressure": _clean_float(last["bot_pressure"], 1),
                "top_pressure": _clean_float(last["top_pressure"], 1),
                "above_ma60": bool(last["close"] > last["ma60"]) if pd.notna(last["ma60"]) else False,
                "v2": {
                    "bot_ep": int(s_v2["bot_ep"]),
                    "bot_conf": int(s_v2["bot_conf"]),
                    "bot_acc": _clean_float(s_v2["bot_conf_acc"], 4),
                    "bot_ret120": _clean_float(s_v2["bot_conf_ret120"], 4),
                    "top_ep": int(s_v2["top_ep"]),
                    "top_conf": int(s_v2["top_conf"]),
                    "top_acc": _clean_float(s_v2["top_conf_acc"], 4),
                    "top_ret120": _clean_float(s_v2["top_conf_ret120"], 4),
                    "cagr": _clean_float(s_v2["cagr"], 4),
                    "mdd": _clean_float(s_v2["mdd"], 4),
                    "sharpe": _clean_float(s_v2["sharpe"], 3),
                    "excess_vs_fixed": _clean_float(s_v2["excess_vs_fixed"], 4),
                },
                "v3": {
                    "bot_ep": int(s_v3["bot_ep"]),
                    "bot_conf": int(s_v3["bot_conf"]),
                    "bot_acc": _clean_float(s_v3["bot_conf_acc"], 4),
                    "bot_ret120": _clean_float(s_v3["bot_conf_ret120"], 4),
                    "top_ep": int(s_v3["top_ep"]),
                    "top_conf": int(s_v3["top_conf"]),
                    "top_acc": _clean_float(s_v3["top_conf_acc"], 4),
                    "top_ret120": _clean_float(s_v3["top_conf_ret120"], 4),
                    "cagr": _clean_float(s_v3["cagr"], 4),
                    "mdd": _clean_float(s_v3["mdd"], 4),
                    "sharpe": _clean_float(s_v3["sharpe"], 3),
                    "excess_vs_fixed": _clean_float(s_v3["excess_vs_fixed"], 4),
                    "bh_cagr": _clean_float(s_v3["bh_cagr"], 4),
                    "bh_mdd": _clean_float(s_v3["bh_mdd"], 4),
                },
            }
        )

        series_payload[code] = {
            "dates": sub3["date"].dt.strftime("%Y-%m-%d").tolist(),
            "close": [_clean_float(x, 2) for x in sub3["close"]],
            "ma60": [_clean_float(x, 2) for x in sub3["ma60"]],
            "erp_pct": [_clean_float(x, 3) for x in sub3["erp_pct_blend"]],
            "breadth_ma60": [_clean_float(x, 3) for x in sub3["breadth_ma60"]],
            "v3_state": [int(x) for x in sub3["v3_state"]],
            "v2_state": [int(x) if pd.notna(x) else 0 for x in sub3["v2_state"]],
            "nav_v3": [_clean_float(x, 4) for x in sub3["nav_v3"]],
            "nav_v2": [_clean_float(x, 4) for x in sub3["nav_v2"]],
            "nav_bh": [_clean_float(x, 4) for x in sub3["nav_bh"]],
            "nav_fx": [_clean_float(x, 4) for x in sub3["nav_fx"]],
            "episodes_v3": _ep_records(v3_eps[code]),
            "episodes_v2": _ep_records(v2_eps[code]),
        }

    oos_records = [
        {k: (_clean_float(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
        for r in oos_df.to_dict(orient="records")
    ]
    sens_records = [
        {k: (_clean_float(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
        for r in sens_df.to_dict(orient="records")
    ]

    return {
        "market": market_snapshot,
        "audit": audit,
        "indices": indices_payload,
        "series": series_payload,
        "oos": oos_records,
        "sensitivity": sens_records,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>A股多指数顶底监控与回测看板 (V3 三层自适应模型 vs V2 基线)</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel-2: #162033;
    --border: #24324a;
    --text: #e5edf7;
    --muted: #93a4bc;
    --green: #10b981;
    --green-soft: rgba(16, 185, 129, 0.16);
    --red: #ef4444;
    --red-soft: rgba(239, 68, 68, 0.16);
    --blue: #3b82f6;
    --amber: #f59e0b;
    --purple: #a855f7;
    --cyan: #06b6d4;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
    line-height: 1.5;
    padding: 20px 24px 40px;
  }
  .container { max-width: 1560px; margin: 0 auto; }
  header {
    display: flex; justify-content: space-between; align-items: flex-start; gap: 16px;
    padding: 20px 24px; background: linear-gradient(135deg, #111b31, #0f172a);
    border: 1px solid var(--border); border-radius: 14px; margin-bottom: 18px;
  }
  .title-block h1 { font-size: 22px; font-weight: 700; letter-spacing: 0.3px; }
  .title-block p { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; justify-content: flex-end; }
  .badge {
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--border); background: var(--panel-2);
  }
  .badge.ok { color: #34d399; border-color: rgba(16,185,129,0.45); background: rgba(16,185,129,0.12); }
  .badge.warn { color: #fbbf24; border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.12); }
  .badge.info { color: #60a5fa; border-color: rgba(59,130,246,0.45); background: rgba(59,130,246,0.12); }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin-bottom: 18px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .kpi .lbl { font-size: 12px; color: var(--muted); }
  .kpi .val { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .kpi .sub { font-size: 11px; color: var(--muted); margin-top: 3px; }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; margin-bottom: 18px;
  }
  .card-head {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
    margin-bottom: 14px;
  }
  .card-head h2 { font-size: 16px; font-weight: 700; }
  .card-head .hint { font-size: 12px; color: var(--muted); }

  .tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .tab-btn {
    padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); font-size: 12px; font-weight: 600;
    cursor: pointer; transition: all .15s;
  }
  .tab-btn:hover { border-color: var(--blue); }
  .tab-btn.active { background: var(--blue); border-color: var(--blue); color: #fff; }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 9px 10px; border-bottom: 1px solid rgba(36, 50, 74, 0.75); text-align: right; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), th:nth-child(3), td:nth-child(3) { text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 11.5px; background: rgba(22, 32, 51, 0.6); }
  tbody tr { transition: background .12s; }
  tbody tr.clickable { cursor: pointer; }
  tbody tr.clickable:hover { background: rgba(59, 130, 246, 0.10); }
  tbody tr.selected { background: rgba(59, 130, 246, 0.18); }

  .pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
  }
  .pill.bot { background: var(--green-soft); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }
  .pill.top { background: var(--red-soft); color: #f87171; border: 1px solid rgba(239,68,68,0.4); }
  .pill.neu { background: rgba(148,163,184,0.14); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.3); }

  .bar-wrap { display: inline-flex; align-items: center; gap: 6px; width: 100px; }
  .bar-track { flex: 1; height: 7px; background: #1e293b; border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 99px; }

  .pos { color: #34d399; font-weight: 600; }
  .neg { color: #f87171; font-weight: 600; }
  .neu-txt { color: var(--muted); }

  .chart-wrap { position: relative; width: 100%; }
  canvas.chart { display: block; width: 100%; border-radius: 8px; background: #0d1424; }
  .legend {
    display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 8px;
  }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 12px; height: 10px; border-radius: 2px; display: inline-block; }

  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  .tooltip {
    position: absolute; pointer-events: none; display: none; z-index: 20;
    background: rgba(15, 23, 42, 0.96); border: 1px solid #3b82f6; border-radius: 8px;
    padding: 8px 11px; font-size: 11.5px; color: var(--text); box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    min-width: 195px;
  }
  .arch-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 18px; }
  .arch-box {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .arch-box h3 { font-size: 13.5px; color: #93c5fd; margin-bottom: 6px; }
  .arch-box p { font-size: 12px; color: #cbd5e1; }
  @media (max-width: 1100px) {
    .kpi-grid { grid-template-columns: repeat(3, 1fr); }
    .grid-2, .arch-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="title-block">
      <h1>A股多指数顶底监控与回测看板 · V3 三层自适应模型</h1>
      <p>覆盖 7 大宽基与风格指数（中证全指 / 沪深300 / 中证500 / 中证1000 / 创业板指 / 科创50 / 中证红利）· AKShare 真实历史数据（2005–2026）· 严格零未来函数</p>
    </div>
    <div class="badges" id="headerBadges"></div>
  </header>

  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="arch-grid">
    <div class="arch-box">
      <h3>第一层 · 极端估值与周期位置</h3>
      <p>3年+5年复合 ERP 历史分位（避免 2014 年底 3 年熊市窗口错觉）+ 波动率自适应 500 日涨跌幅要求 + 250 日极值临近度。</p>
    </div>
    <div class="arch-box">
      <h3>第二层 · 31行业宽度 / 拥挤度 / 两融杠杆</h3>
      <p>31 个申万一级行业真实日频宽度背离与深度出清 + 乐咕乐股大盘拥挤度 + 破净率 + T-1 两融余额增速/减速与担保比例（4项共振 ≥ 2项放行）。</p>
    </div>
    <div class="arch-box">
      <h3>第三层 · ATR 自适应阈值 + 量价/均线共振</h3>
      <p>以 <code>clip(4.2×NATR20, 5.5%, 14%)</code> 替代固定 8%，叠加 MA20 拐头与成交额/行业宽度修复共振，并加入 25 日同向确认冷却期。</p>
    </div>
  </div>

  <!-- Section 1: 7-Index Live Matrix -->
  <div class="card">
    <div class="card-head">
      <h2>一、七大指数实时状态与结构分化矩阵（点击任意行切换下方走势图）</h2>
      <span class="hint" id="matrixHint"></span>
    </div>
    <div style="overflow-x:auto;">
      <table id="matrixTable">
        <thead>
          <tr>
            <th>代码</th><th>指数</th><th>风格</th><th>收盘价</th>
            <th>隐含PE</th><th>ERP</th><th>3Y+5Y ERP分位</th>
            <th>500日回撤</th><th>500日涨幅</th><th>ATR确认阈值</th>
            <th>L1(底/顶)</th><th>L2(底/顶)</th><th>底部压力</th><th>顶部压力</th><th>当前状态</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <!-- Section 2: Main Interactive Chart -->
  <div class="card">
    <div class="card-head">
      <div>
        <h2 id="chartTitle">二、指数顶底区间与净值对比（V3 vs V2）</h2>
        <span class="hint" id="chartSub"></span>
      </div>
      <div style="display:flex; gap:10px; flex-wrap:wrap; align-items:center;">
        <div class="tabs" id="indexTabs"></div>
        <div class="tabs" id="rangeTabs">
          <button class="tab-btn active" data-range="2014-01-01">2014–2026</button>
          <button class="tab-btn" data-range="2018-01-01">2018–2026</button>
          <button class="tab-btn" data-range="2021-01-01">2021–2026</button>
          <button class="tab-btn" data-range="2024-01-01">近3年</button>
        </div>
      </div>
    </div>
    <div class="chart-wrap">
      <canvas id="priceCanvas" class="chart" height="390"></canvas>
      <div id="priceTooltip" class="tooltip"></div>
    </div>
    <div class="legend">
      <span><i class="swatch" style="background:#60a5fa"></i>指数收盘价</span>
      <span><i class="swatch" style="background:#f59e0b; height:2px"></i>MA60生命线</span>
      <span><i class="swatch" style="background:rgba(16,185,129,0.28); border:1px solid #10b981"></i>V3底部警戒区</span>
      <span><i class="swatch" style="background:rgba(239,68,68,0.28); border:1px solid #ef4444"></i>V3顶部警戒区</span>
      <span><i class="swatch" style="background:#10b981; border-radius:50%"></i>◆ V3底部确认</span>
      <span><i class="swatch" style="background:#ef4444; border-radius:50%"></i>◆ V3顶部确认</span>
      <span><i class="swatch" style="background:#94a3b8"></i>底部双色带：上行=V3信号 / 下行=V2原规则信号</span>
    </div>

    <div class="grid-2" style="margin-top:16px;">
      <div>
        <div style="font-size:13px; font-weight:600; margin-bottom:6px; color:#cbd5e1;">估值与宽度共振（蓝线=3Y+5Y ERP分位，青线=31申万行业站上MA60占比）</div>
        <canvas id="factorCanvas" class="chart" height="210"></canvas>
      </div>
      <div>
        <div style="font-size:13px; font-weight:600; margin-bottom:6px; color:#cbd5e1;">择时净值对照（T+1开盘执行，单边0.1%成本：绿=V3 / 紫=V2 / 灰=买入持有 / 橙虚=等仓位基准）</div>
        <canvas id="navCanvas" class="chart" height="210"></canvas>
      </div>
    </div>
  </div>

  <!-- Section 3: Quantitative V2 vs V3 Benchmark -->
  <div class="card">
    <div class="card-head">
      <h2>三、七大指数 V2 基线 vs V3 三层自适应模型全量回测对比</h2>
      <span class="hint">仓位模拟规则：中性60% / 底部警戒80% / 底部确认100% / 顶部警戒70% / 顶部确认15%，次日开盘成交，单边千一成本</span>
    </div>
    <div style="overflow-x:auto;">
      <table id="benchTable">
        <thead>
          <tr>
            <th>代码</th><th>指数</th><th>模型</th>
            <th>底部预警/确认</th><th>底确认120日胜率</th><th>底确认120日均收益</th>
            <th>顶部预警/确认</th><th>顶确认120日胜率</th><th>顶确认120日均收益</th>
            <th>策略年化</th><th>最大回撤</th><th>夏普</th><th>相对等仓位超额</th><th>买入持有年化/回撤</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <!-- Section 4: Episodes + OOS + Sensitivity -->
  <div class="grid-2">
    <div class="card">
      <div class="card-head">
        <h2 id="epTitle">四、当前指数历史触发明细</h2>
        <div class="tabs" id="epVerTabs">
          <button class="tab-btn active" data-ver="v3">V3 信号明细</button>
          <button class="tab-btn" data-ver="v2">V2 信号明细</button>
        </div>
      </div>
      <div style="overflow-x:auto; max-height:380px; overflow-y:auto;">
        <table id="epTable">
          <thead>
            <tr>
              <th>方向</th><th>警戒开始</th><th>确认/退出</th><th>状态</th>
              <th>自适应阈值</th><th>L2分</th><th>预警后120日</th><th>确认后120日</th><th>120日最大逆行</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>五、分阶段样本外检验（2014–2020 vs 2021–2026）与参数敏感性</h2>
        <span class="hint">验证优化并非过拟合单一行情或单一参数</span>
      </div>
      <div style="overflow-x:auto; margin-bottom:14px;">
        <table id="oosTable">
          <thead>
            <tr>
              <th>指数</th><th>区间</th><th>V2年化</th><th>V3年化</th><th>买入持有</th>
              <th>V2夏普</th><th>V3夏普</th><th>V3最大回撤</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
      <div style="font-size:12.5px; font-weight:600; color:#93c5fd; margin:10px 0 6px;">沪深300 九组参数敏感性网格（ATR倍数 × Layer2门槛）</div>
      <div style="overflow-x:auto;">
        <table id="sensTable">
          <thead>
            <tr>
              <th>ATR倍数</th><th>L2门槛</th><th>底确认</th><th>底胜率</th><th>顶确认</th><th>顶胜率</th>
              <th>年化收益</th><th>最大回撤</th><th>夏普</th><th>超额(vs等仓)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;

const fmtPct = (v, d=1, sign=false) => {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const s = (v * 100).toFixed(d) + '%';
  return (sign && v > 0) ? '+' + s : s;
};
const fmtNum = (v, d=2) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d);

let currentCode = '000300';
let currentRange = '2014-01-01';
let currentEpVer = 'v3';

function renderHeaderAndKPIs() {
  const m = DATA.market;
  const auditOk = DATA.audit && DATA.audit.all_passed;
  document.getElementById('headerBadges').innerHTML = `
    <span class="badge info">数据截止：${m.date}</span>
    <span class="badge ${auditOk ? 'ok' : 'warn'}">零未来函数审计：${auditOk ? '4/4 截断通过' : '需核查'}</span>
    <span class="badge ${m.bot_watch_cnt>=3 ? 'ok' : (m.top_watch_cnt>=3 ? 'warn' : 'info')}">多指数状态：${m.regime}</span>
  `;

  const kpis = [
    { lbl: '当前市场结构状态', val: m.regime, sub: `底警戒 ${m.bot_watch_cnt} / 顶警戒 ${m.top_watch_cnt} / 站上MA60 ${m.above_ma60_cnt}/7` },
    { lbl: '31申万行业宽度 (MA60)', val: fmtPct(m.breadth_ma60, 1), sub: `MA20宽度 ${fmtPct(m.breadth_ma20, 1)} · 行业250日回撤中位 ${fmtPct(m.ind_dd250_med, 1)}` },
    { lbl: '大盘拥挤度 (前5%成交占比)', val: fmtPct(m.congestion, 1), sub: `750日历史分位 ${fmtPct(m.congestion_pct_750, 1)}` },
    { lbl: '全A破净股占比', val: fmtPct(m.below_net_ratio, 2), sub: `750日历史分位 ${fmtPct(m.below_net_pct_750, 1)}` },
    { lbl: '全市场融资余额 (T-1)', val: m.margin_bal ? (m.margin_bal.toFixed(0) + ' 亿') : '—', sub: `60日增速 ${fmtPct(m.margin_roc_60, 1, true)} · 750日分位 ${fmtPct(m.margin_pct_750, 1)}` },
    { lbl: '60日风格相对强弱', val: `大/小 ${fmtPct(m.rs60_large_vs_small, 1, true)}`, sub: `成长/红利 ${fmtPct(m.rs60_growth_vs_div, 1, true)}` },
  ];
  document.getElementById('kpiGrid').innerHTML = kpis.map(k => `
    <div class="kpi">
      <div class="lbl">${k.lbl}</div>
      <div class="val">${k.val}</div>
      <div class="sub">${k.sub}</div>
    </div>
  `).join('');

  document.getElementById('matrixHint').textContent = `截至 ${m.date} 收盘 · 所有 T+1 披露因子均严格滞后一日`;
}

function renderMatrixTable() {
  const tbody = document.querySelector('#matrixTable tbody');
  tbody.innerHTML = DATA.indices.map(idx => {
    const stCls = idx.state > 0 ? 'bot' : (idx.state < 0 ? 'top' : 'neu');
    const sel = idx.code === currentCode ? 'selected' : '';
    return `
      <tr class="clickable ${sel}" data-code="${idx.code}">
        <td><strong>${idx.code}</strong></td>
        <td><strong>${idx.name}</strong></td>
        <td class="neu-txt">${idx.style}</td>
        <td>${fmtNum(idx.close, 2)}</td>
        <td>${fmtNum(idx.pe_daily, 1)}</td>
        <td>${fmtPct(idx.erp, 2)}</td>
        <td>${fmtPct(idx.erp_pct_blend, 1)}</td>
        <td class="${idx.dd_500 <= -0.2 ? 'pos' : ''}">${fmtPct(idx.dd_500, 1)}</td>
        <td class="${idx.rally_500 >= 0.35 ? 'neg' : ''}">${fmtPct(idx.rally_500, 1, true)}</td>
        <td>${fmtPct(idx.adaptive_thresh, 2)}</td>
        <td>${idx.bot_l1_cnt}/3 · ${idx.top_l1_cnt}/3</td>
        <td>${idx.bot_l2_score}/4 · ${idx.top_l2_score}/4</td>
        <td>
          <div class="bar-wrap">
            <div class="bar-track"><div class="bar-fill" style="width:${idx.bot_pressure||0}%; background:#10b981;"></div></div>
            <span>${fmtNum(idx.bot_pressure, 0)}</span>
          </div>
        </td>
        <td>
          <div class="bar-wrap">
            <div class="bar-track"><div class="bar-fill" style="width:${idx.top_pressure||0}%; background:#ef4444;"></div></div>
            <span>${fmtNum(idx.top_pressure, 0)}</span>
          </div>
        </td>
        <td><span class="pill ${stCls}">${idx.state_label}</span></td>
      </tr>
    `;
  }).join('');

  tbody.querySelectorAll('tr').forEach(tr => {
    tr.addEventListener('click', () => selectIndex(tr.dataset.code));
  });
}

function renderIndexTabs() {
  const wrap = document.getElementById('indexTabs');
  wrap.innerHTML = DATA.indices.map(idx => `
    <button class="tab-btn ${idx.code === currentCode ? 'active' : ''}" data-code="${idx.code}">${idx.name}</button>
  `).join('');
  wrap.querySelectorAll('button').forEach(btn => {
    btn.addEventListener('click', () => selectIndex(btn.dataset.code));
  });
}

function renderBenchTable() {
  const tbody = document.querySelector('#benchTable tbody');
  const rows = [];
  DATA.indices.forEach(idx => {
    ['v2', 'v3'].forEach(ver => {
      const s = idx[ver];
      const isV3 = ver === 'v3';
      const betterCagr = isV3 && s.cagr > idx.v2.cagr;
      rows.push(`
        <tr style="${isV3 ? 'background:rgba(16,185,129,0.05);' : ''}">
          <td>${isV3 ? '' : '<strong>' + idx.code + '</strong>'}</td>
          <td>${isV3 ? '' : '<strong>' + idx.name + '</strong>'}</td>
          <td><span class="pill ${isV3 ? 'bot' : 'neu'}">${ver.toUpperCase()}</span></td>
          <td>${s.bot_ep} / ${s.bot_conf}</td>
          <td>${fmtPct(s.bot_acc, 1)}</td>
          <td class="${(s.bot_ret120||0) > 0 ? 'pos' : 'neg'}">${fmtPct(s.bot_ret120, 2, true)}</td>
          <td>${s.top_ep} / ${s.top_conf}</td>
          <td>${fmtPct(s.top_acc, 1)}</td>
          <td class="${(s.top_ret120||0) < 0 ? 'pos' : 'neg'}">${fmtPct(s.top_ret120, 2, true)}</td>
          <td class="${betterCagr ? 'pos' : ''}"><strong>${fmtPct(s.cagr, 2, true)}</strong></td>
          <td>${fmtPct(s.mdd, 2)}</td>
          <td>${fmtNum(s.sharpe, 2)}</td>
          <td class="${(s.excess_vs_fixed||0) > 0 ? 'pos' : 'neg'}">${fmtPct(s.excess_vs_fixed, 2, true)}</td>
          <td class="neu-txt">${isV3 ? (fmtPct(idx.v3.bh_cagr, 2, true) + ' / ' + fmtPct(idx.v3.bh_mdd, 1)) : ''}</td>
        </tr>
      `);
    });
  });
  tbody.innerHTML = rows.join('');
}

function renderOosAndSens() {
  document.querySelector('#oosTable tbody').innerHTML = DATA.oos.map(r => `
    <tr>
      <td><strong>${r.name}</strong></td>
      <td>${r.period}</td>
      <td>${fmtPct(r.v2_cagr, 2, true)}</td>
      <td class="${r.v3_cagr >= r.v2_cagr ? 'pos' : 'neg'}"><strong>${fmtPct(r.v3_cagr, 2, true)}</strong></td>
      <td class="neu-txt">${fmtPct(r.bh_cagr, 2, true)}</td>
      <td>${fmtNum(r.v2_sharpe, 2)}</td>
      <td class="${r.v3_sharpe >= r.v2_sharpe ? 'pos' : ''}">${fmtNum(r.v3_sharpe, 2)}</td>
      <td>${fmtPct(r.v3_mdd, 1)}</td>
    </tr>
  `).join('');

  document.querySelector('#sensTable tbody').innerHTML = DATA.sensitivity.map(r => {
    const isDef = Math.abs(r.atr_mult - 4.2) < 0.01 && r.l2_min === 2;
    return `
      <tr style="${isDef ? 'background:rgba(59,130,246,0.16);' : ''}">
        <td>${fmtNum(r.atr_mult, 1)}× ${isDef ? '★' : ''}</td>
        <td>≥ ${r.l2_min}/4</td>
        <td>${r.bot_conf}</td>
        <td>${fmtPct(r.bot_conf_acc, 1)}</td>
        <td>${r.top_conf}</td>
        <td class="pos">${fmtPct(r.top_conf_acc, 1)}</td>
        <td class="pos"><strong>${fmtPct(r.cagr, 2, true)}</strong></td>
        <td>${fmtPct(r.mdd, 1)}</td>
        <td>${fmtNum(r.sharpe, 2)}</td>
        <td class="pos">${fmtPct(r.excess_vs_fixed, 2, true)}</td>
      </tr>
    `;
  }).join('');
}

function renderEpisodes() {
  const idx = DATA.indices.find(x => x.code === currentCode);
  const ser = DATA.series[currentCode];
  const eps = currentEpVer === 'v3' ? ser.episodes_v3 : ser.episodes_v2;
  document.getElementById('epTitle').textContent = `四、${idx.name} (${idx.code}) 历史信号明细`;
  const tbody = document.querySelector('#epTable tbody');
  if (!eps || !eps.length) {
    tbody.innerHTML = '<tr><td colspan="9" style="text-align:center;color:#93a4bc;">样本期内无触发记录</td></tr>';
    return;
  }
  tbody.innerHTML = eps.map(e => {
    const isBot = e.direction === 'BOTTOM';
    const okConf = e.conf_ret_120d !== null && (isBot ? e.conf_ret_120d > 0 : e.conf_ret_120d < 0);
    return `
      <tr>
        <td><span class="pill ${isBot ? 'bot' : 'top'}">${isBot ? '🟢 底部' : '🔴 顶部'}</span></td>
        <td>${e.start_date}</td>
        <td>${e.end_date}</td>
        <td>${e.confirmed ? '已确认' : (e.exit_reason === 'OPEN' ? '进行中' : '到期退出')}</td>
        <td>${fmtPct(e.confirm_thresh, 2)}</td>
        <td>${e.max_l2_score !== null ? (e.max_l2_score + '/4') : '—'}</td>
        <td>${fmtPct(e.warn_ret_120d, 1, true)}</td>
        <td class="${e.conf_ret_120d === null ? 'neu-txt' : (okConf ? 'pos' : 'neg')}">${fmtPct(e.conf_ret_120d, 1, true)}</td>
        <td>${fmtPct(e.conf_mae_120d, 1, true)}</td>
      </tr>
    `;
  }).join('');
}

function sliceSeries(code, minDate) {
  const s = DATA.series[code];
  let start = 0;
  for (let i = 0; i < s.dates.length; i++) {
    if (s.dates[i] >= minDate) { start = i; break; }
  }
  const out = {};
  for (const k of ['dates','close','ma60','erp_pct','breadth_ma60','v3_state','v2_state','nav_v3','nav_v2','nav_bh','nav_fx']) {
    out[k] = s[k].slice(start);
  }
  out.episodes_v3 = s.episodes_v3;
  out.episodes_v2 = s.episodes_v2;
  return out;
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, Math.floor(rect.width));
  if (!canvas.dataset.baseH) {
    canvas.dataset.baseH = String(parseInt(canvas.getAttribute('height'), 10) || 300);
  }
  const h = parseInt(canvas.dataset.baseH, 10);
  canvas.style.height = h + 'px';
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

let lastSlice = null;
let lastGeom = null;

function drawCharts() {
  const idx = DATA.indices.find(x => x.code === currentCode);
  const sl = sliceSeries(currentCode, currentRange);
  lastSlice = sl;
  document.getElementById('chartTitle').textContent = `二、${idx.name} (${idx.code}) 顶底区间识别与净值对比`;
  document.getElementById('chartSub').textContent =
    `最新收盘 ${fmtNum(idx.close,2)} · 3Y+5Y ERP分位 ${fmtPct(idx.erp_pct_blend,1)} · 自适应反转阈值 ${fmtPct(idx.adaptive_thresh,2)} · V3年化 ${fmtPct(idx.v3.cagr,2,true)} vs V2 ${fmtPct(idx.v2.cagr,2,true)}`;

  drawPriceChart(sl);
  drawFactorChart(sl);
  drawNavChart(sl);
}

function drawPriceChart(sl) {
  const canvas = document.getElementById('priceCanvas');
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 58, r: 22, t: 22, b: 64 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const n = sl.dates.length;
  if (n < 2) return;

  const vals = sl.close.filter(v => v !== null);
  let minV = Math.min(...vals), maxV = Math.max(...vals);
  const span = (maxV - minV) || 1;
  minV -= span * 0.05; maxV += span * 0.07;

  const xOf = i => pad.l + (i / (n - 1)) * pw;
  const yOf = v => pad.t + (1 - (v - minV) / (maxV - minV)) * ph;
  lastGeom = { pad, pw, ph, n, xOf, yOf };

  ctx.fillStyle = '#0d1424';
  ctx.fillRect(0, 0, w, h);

  // Horizontal gridlines
  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#93a4bc';
  ctx.font = '11px sans-serif';
  ctx.textAlign = 'right';
  for (let g = 0; g <= 5; g++) {
    const v = minV + (maxV - minV) * (g / 5);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(v.toFixed(0), pad.l - 8, y + 4);
  }

  // Year vertical gridlines & labels
  ctx.textAlign = 'center';
  let lastYr = '';
  for (let i = 0; i < n; i++) {
    const yr = sl.dates[i].slice(0, 4);
    if (yr !== lastYr) {
      lastYr = yr;
      const x = xOf(i);
      ctx.strokeStyle = 'rgba(148,163,184,0.08)';
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
      ctx.fillStyle = '#93a4bc';
      ctx.fillText(yr, x + 12, h - 8);
    }
  }

  // Shaded V3 watch bands on main plot
  const barW = Math.max(1.2, pw / n + 0.5);
  for (let i = 0; i < n; i++) {
    const st = sl.v3_state[i];
    if (st === 1 || st === 2) {
      ctx.fillStyle = 'rgba(16, 185, 129, 0.17)';
      ctx.fillRect(xOf(i) - barW / 2, pad.t, barW, ph);
    } else if (st === -1 || st === -2) {
      ctx.fillStyle = 'rgba(239, 68, 68, 0.17)';
      ctx.fillRect(xOf(i) - barW / 2, pad.t, barW, ph);
    }
  }

  // Bottom comparison strips: V3 vs V2
  const stripY3 = pad.t + ph + 10;
  const stripY2 = pad.t + ph + 26;
  ctx.fillStyle = '#162033';
  ctx.fillRect(pad.l, stripY3, pw, 11);
  ctx.fillRect(pad.l, stripY2, pw, 11);
  ctx.fillStyle = '#93a4bc';
  ctx.font = '10px sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText('V3', pad.l - 6, stripY3 + 9);
  ctx.fillText('V2', pad.l - 6, stripY2 + 9);

  for (let i = 0; i < n; i++) {
    const x = xOf(i) - barW / 2;
    const s3 = sl.v3_state[i], s2 = sl.v2_state[i];
    if (s3 !== 0) {
      ctx.fillStyle = s3 > 0 ? '#10b981' : '#ef4444';
      ctx.fillRect(x, stripY3, Math.max(2, barW), 11);
    }
    if (s2 !== 0) {
      ctx.fillStyle = s2 > 0 ? '#34d399' : '#f87171';
      ctx.fillRect(x, stripY2, Math.max(2, barW), 11);
    }
  }

  // MA60 line
  ctx.strokeStyle = 'rgba(245, 158, 11, 0.72)';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < n; i++) {
    if (sl.ma60[i] === null) continue;
    const x = xOf(i), y = yOf(sl.ma60[i]);
    if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Close price line
  ctx.strokeStyle = '#60a5fa';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = xOf(i), y = yOf(sl.close[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Confirmation diamonds (V3 state === 2 or -2)
  for (let i = 0; i < n; i++) {
    const st = sl.v3_state[i];
    if (st === 2 || st === -2) {
      const x = xOf(i), y = yOf(sl.close[i]);
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = st === 2 ? '#10b981' : '#ef4444';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.fillRect(-4.5, -4.5, 9, 9);
      ctx.strokeRect(-4.5, -4.5, 9, 9);
      ctx.restore();
    }
  }
}

function drawFactorChart(sl) {
  const canvas = document.getElementById('factorCanvas');
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 44, r: 16, t: 14, b: 26 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const n = sl.dates.length;
  if (n < 2) return;
  const xOf = i => pad.l + (i / (n - 1)) * pw;
  const yOf = v => pad.t + (1 - v) * ph;

  ctx.fillStyle = '#0d1424'; ctx.fillRect(0, 0, w, h);

  // Threshold bands (84% bottom ERP, 16% top ERP)
  ctx.fillStyle = 'rgba(16,185,129,0.10)';
  ctx.fillRect(pad.l, yOf(1.0), pw, yOf(0.84) - yOf(1.0));
  ctx.fillStyle = 'rgba(239,68,68,0.10)';
  ctx.fillRect(pad.l, yOf(0.16), pw, yOf(0.0) - yOf(0.16));

  ctx.font = '10.5px sans-serif'; ctx.fillStyle = '#93a4bc'; ctx.textAlign = 'right';
  [0, 0.16, 0.5, 0.84, 1.0].forEach(v => {
    const y = yOf(v);
    ctx.strokeStyle = 'rgba(148,163,184,0.14)';
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText((v * 100).toFixed(0) + '%', pad.l - 5, y + 3);
  });

  const drawLine = (arr, color, lw) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
    let s = false;
    for (let i = 0; i < n; i++) {
      if (arr[i] === null) continue;
      const x = xOf(i), y = yOf(Math.max(0, Math.min(1, arr[i])));
      if (!s) { ctx.moveTo(x, y); s = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  drawLine(sl.breadth_ma60, 'rgba(6, 182, 212, 0.72)', 1.2);
  drawLine(sl.erp_pct, '#60a5fa', 1.8);

  ctx.textAlign = 'center'; ctx.fillStyle = '#93a4bc';
  let lastYr = '';
  for (let i = 0; i < n; i++) {
    const yr = sl.dates[i].slice(0, 4);
    if (yr !== lastYr) { lastYr = yr; ctx.fillText(yr, xOf(i) + 10, h - 7); }
  }
}

function drawNavChart(sl) {
  const canvas = document.getElementById('navCanvas');
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 44, r: 16, t: 14, b: 26 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const n = sl.dates.length;

  // Rebase all valid NAV series to 1.0 at first valid point in slice
  const keys = ['nav_v3', 'nav_v2', 'nav_bh', 'nav_fx'];
  let firstIdx = -1;
  for (let i = 0; i < n; i++) {
    if (sl.nav_v3[i] !== null && sl.nav_bh[i] !== null) { firstIdx = i; break; }
  }
  ctx.fillStyle = '#0d1424'; ctx.fillRect(0, 0, w, h);
  if (firstIdx < 0) return;

  const rebased = {};
  let minV = 1, maxV = 1;
  keys.forEach(k => {
    const base = sl[k][firstIdx] || 1;
    rebased[k] = sl[k].map((v, i) => (i < firstIdx || v === null) ? null : v / base);
    rebased[k].forEach(v => { if (v !== null) { minV = Math.min(minV, v); maxV = Math.max(maxV, v); } });
  });
  const span = (maxV - minV) || 0.2;
  minV -= span * 0.06; maxV += span * 0.08;
  const xOf = i => pad.l + (i / (n - 1)) * pw;
  const yOf = v => pad.t + (1 - (v - minV) / (maxV - minV)) * ph;

  ctx.font = '10.5px sans-serif'; ctx.fillStyle = '#93a4bc'; ctx.textAlign = 'right';
  for (let g = 0; g <= 4; g++) {
    const v = minV + (maxV - minV) * (g / 4);
    const y = yOf(v);
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(v.toFixed(2), pad.l - 5, y + 3);
  }

  const drawNav = (arr, color, lw, dash=[]) => {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash);
    ctx.beginPath(); let s = false;
    for (let i = 0; i < n; i++) {
      if (arr[i] === null) continue;
      const x = xOf(i), y = yOf(arr[i]);
      if (!s) { ctx.moveTo(x, y); s = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke(); ctx.restore();
  };
  drawNav(rebased.nav_bh, '#64748b', 1.4);
  drawNav(rebased.nav_fx, '#f59e0b', 1.3, [4, 4]);
  drawNav(rebased.nav_v2, '#a855f7', 1.7);
  drawNav(rebased.nav_v3, '#10b981', 2.3);

  ctx.textAlign = 'center'; ctx.fillStyle = '#93a4bc';
  let lastYr = '';
  for (let i = 0; i < n; i++) {
    const yr = sl.dates[i].slice(0, 4);
    if (yr !== lastYr) { lastYr = yr; ctx.fillText(yr, xOf(i) + 10, h - 7); }
  }
}

function attachHover() {
  const canvas = document.getElementById('priceCanvas');
  const tip = document.getElementById('priceTooltip');
  canvas.addEventListener('mousemove', e => {
    if (!lastSlice || !lastGeom) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const { pad, pw, n } = lastGeom;
    if (mx < pad.l || mx > pad.l + pw) { tip.style.display = 'none'; return; }
    const i = Math.max(0, Math.min(n - 1, Math.round(((mx - pad.l) / pw) * (n - 1))));
    const stMap = { 2:'🟢 V3底部确认', 1:'🟢 V3底部警戒', 0:'⚪ 中性', '-1':'🔴 V3顶部警戒', '-2':'🔴 V3顶部确认' };
    tip.style.display = 'block';
    tip.style.left = Math.min(rect.width - 215, Math.max(10, mx + 14)) + 'px';
    tip.style.top = '18px';
    tip.innerHTML = `
      <div><strong>${lastSlice.dates[i]}</strong></div>
      <div>收盘价：<strong>${fmtNum(lastSlice.close[i], 2)}</strong></div>
      <div>ERP综合分位：${fmtPct(lastSlice.erp_pct[i], 1)}</div>
      <div>行业宽度(MA60)：${fmtPct(lastSlice.breadth_ma60[i], 1)}</div>
      <div>V3 状态：${stMap[lastSlice.v3_state[i]] || '中性'}</div>
      <div>V2 状态：${stMap[lastSlice.v2_state[i]] || '中性'}</div>
    `;
  });
  canvas.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
}

function selectIndex(code) {
  currentCode = code;
  renderMatrixTable();
  renderIndexTabs();
  renderEpisodes();
  drawCharts();
}

document.querySelectorAll('#rangeTabs button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#rangeTabs button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentRange = btn.dataset.range;
    drawCharts();
  });
});

document.querySelectorAll('#epVerTabs button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#epVerTabs button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentEpVer = btn.dataset.ver;
    renderEpisodes();
  });
});

window.addEventListener('resize', drawCharts);

renderHeaderAndKPIs();
renderMatrixTable();
renderIndexTabs();
renderBenchTable();
renderOosAndSens();
renderEpisodes();
drawCharts();
attachHover();
</script>
</body>
</html>
"""


def render_dashboard_and_pngs(bt_res: Dict) -> Dict[str, Path]:
    payload = build_payload(bt_res)
    payload_json = json.dumps(payload, ensure_ascii=False)

    html_path = OUT_DIR / "dashboard_v3.html"
    html_text = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    html_path.write_text(html_text, encoding="utf-8")
    print(f"[Report] Interactive HTML dashboard saved -> {html_path}")

    outputs: Dict[str, Path] = {"html": html_path}

    # Generate high-resolution PNG screenshots via headless Microsoft Edge
    if EDGE_EXE.exists():
        file_url = html_path.resolve().as_uri()
        png_overview = OUT_DIR / "dashboard_v3_overview.png"
        cmd = [
            str(EDGE_EXE),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            "--window-size=1600,3220",
            "--virtual-time-budget=3000",
            f"--screenshot={png_overview}",
            file_url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if png_overview.exists() and png_overview.stat().st_size > 10_000:
            print(f"[Report] High-DPI PNG overview saved -> {png_overview} ({png_overview.stat().st_size:,} bytes)")
            outputs["png_overview"] = png_overview
        else:
            print(f"[Report] WARN headless Edge screenshot failed: {res.stderr[:200]}")

        # Also create a focused top-half snapshot (KPIs + 7-Index Matrix + CSI 300 Chart + Sub-panels)
        png_top = OUT_DIR / "hs300_v3_monitor_card.png"
        cmd_top = [
            str(EDGE_EXE),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            "--window-size=1600,2150",
            "--virtual-time-budget=3000",
            f"--screenshot={png_top}",
            file_url,
        ]
        subprocess.run(cmd_top, capture_output=True, text=True, timeout=45)
        if png_top.exists() and png_top.stat().st_size > 10_000:
            print(f"[Report] High-DPI PNG monitor card saved -> {png_top} ({png_top.stat().st_size:,} bytes)")
            outputs["png_card"] = png_top
    else:
        print("[Report] WARN Edge executable not found; skipped PNG rendering.")

    return outputs
