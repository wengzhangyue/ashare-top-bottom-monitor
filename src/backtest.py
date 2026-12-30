"""
Rigorous backtesting, V2 vs V3 comparison, out-of-sample split, sensitivity grid,
and automated zero-lookahead verification for the 7-index A-share Top/Bottom Monitor.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from collect import INDICES, ROOT_DIR
from features import build_all_index_features
from models import V3Config, build_multi_index_regime, run_v2_model, run_v3_model

OUT_DIR = ROOT_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_major_turning_points(
    df: pd.DataFrame,
    eval_start: str = "2014-01-02",
    local_win: int = 90,
    min_move: float = 0.22,
    fwd_win: int = 240,
    min_gap: int = 90,
) -> pd.DataFrame:
    """
    Objective ex-post benchmark turning points (STRICTLY FOR EVALUATION ONLY, never used in model).
    A major bottom is a local minimum over [-local_win, +local_win] followed by >= min_move rally within fwd_win.
    A major top is a local maximum over [-local_win, +local_win] followed by >= min_move decline within fwd_win.
    """
    d = df.reset_index(drop=True)
    n = len(d)
    closes = d["close"].to_numpy(dtype=float)
    dates = pd.to_datetime(d["date"])
    start_ts = pd.Timestamp(eval_start)

    pts: List[Dict] = []
    for i in range(local_win, n - 40):
        if dates.iloc[i] < start_ts:
            continue
        left = max(0, i - local_win)
        right = min(n, i + local_win + 1)
        c = closes[i]
        fwd_end = min(n, i + fwd_win + 1)

        if c <= np.min(closes[left:right]) * 1.0001:
            max_fwd = np.max(closes[i:fwd_end])
            move = max_fwd / c - 1.0
            if move >= min_move:
                pts.append({"idx": i, "date": dates.iloc[i], "close": c, "type": "BOTTOM", "fwd_move": move})
        elif c >= np.max(closes[left:right]) * 0.9999:
            min_fwd = np.min(closes[i:fwd_end])
            move = min_fwd / c - 1.0
            if move <= -min_move:
                pts.append({"idx": i, "date": dates.iloc[i], "close": c, "type": "TOP", "fwd_move": move})

    # Deduplicate same-type points within min_gap (keep more extreme close)
    dedup: List[Dict] = []
    for p in pts:
        if dedup and dedup[-1]["type"] == p["type"] and (p["idx"] - dedup[-1]["idx"]) < min_gap:
            if (p["type"] == "BOTTOM" and p["close"] < dedup[-1]["close"]) or (
                p["type"] == "TOP" and p["close"] > dedup[-1]["close"]
            ):
                dedup[-1] = p
        else:
            dedup.append(p)
    return pd.DataFrame(dedup)


def annotate_episodes(df: pd.DataFrame, episodes: pd.DataFrame, eval_start: str) -> pd.DataFrame:
    """Attach realistic T+1 open forward returns and 120d Max Adverse Excursion (MAE) to episodes."""
    if episodes.empty:
        return episodes.copy()

    ep = episodes[episodes["start_date"] >= pd.Timestamp(eval_start)].copy().reset_index(drop=True)
    if ep.empty:
        return ep

    closes = df["close"].to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    n = len(df)

    def _fwd_ret(idx: int, horizon: int) -> float:
        entry_idx = idx + 1
        exit_idx = entry_idx + horizon
        if entry_idx >= n or exit_idx >= n:
            return np.nan
        entry_px = opens[entry_idx] if opens[entry_idx] > 0 else closes[idx]
        return float(closes[exit_idx] / entry_px - 1.0)

    def _mae_120(idx: int, direction: str) -> float:
        entry_idx = idx + 1
        end_idx = min(n, entry_idx + 120)
        if entry_idx >= n or (end_idx - entry_idx) < 20:
            return np.nan
        entry_px = opens[entry_idx] if opens[entry_idx] > 0 else closes[idx]
        window = closes[entry_idx:end_idx]
        if direction == "BOTTOM":
            # Worst drawdown after signal
            return float(np.min(window) / entry_px - 1.0)
        else:
            # Worst missed rally (adverse move upward) after top signal
            return float(np.max(window) / entry_px - 1.0)

    for prefix, col in (("warn", "start_idx"), ("conf", "end_idx")):
        for h in (20, 60, 120, 250):
            ep[f"{prefix}_ret_{h}d"] = [
                _fwd_ret(int(r[col]), h) if (prefix == "warn" or r["confirmed"]) else np.nan
                for _, r in ep.iterrows()
            ]
        ep[f"{prefix}_mae_120d"] = [
            _mae_120(int(r[col]), r["direction"]) if (prefix == "warn" or r["confirmed"]) else np.nan
            for _, r in ep.iterrows()
        ]

    return ep


def simulate_timing(
    df: pd.DataFrame,
    state_col: str,
    event_col: str,
    eval_start: str,
    eval_end: str | None = None,
    cost_one_way: float = 0.001,
    alloc_mode: str = "cycle",
) -> Dict:
    """
    Strictly causal T+1 open execution backtest.

    alloc_mode == 'cycle':
      Starts at 60% neutral.
      - BOTTOM_ENTER   -> 80% (gradual left-side build)
      - BOTTOM_CONFIRM -> 100% (confirmed bull/recovery hold)
      - TOP_ENTER      -> 50% (begin trimming in top watch)
      - TOP_CONFIRM    -> 15% (defensive after confirmed top)
      - EXPIRED        -> 60% (return to neutral if watch expires without reversal)

    Compares strategy against:
      1) Buy & Hold (100%)
      2) Fixed-Exposure Benchmark with the EXACT SAME average equity exposure as the strategy
    """
    d = df.copy().reset_index(drop=True)
    events = d[event_col].to_numpy()
    n = len(d)

    target_w = np.full(n, 0.60, dtype=float)
    w = 0.60
    for i in range(n):
        ev = events[i]
        if alloc_mode == "cycle":
            if ev == "BOTTOM_ENTER":
                w = max(w, 0.80)
            elif ev == "BOTTOM_CONFIRM":
                w = 1.00
            elif ev == "TOP_ENTER":
                # Stay participating in blow-off phase (70%) until right-side TOP_CONFIRM cuts to 15%
                w = min(w, 0.70)
            elif ev == "TOP_CONFIRM":
                w = 0.15
            elif ev in ("BOTTOM_EXPIRE", "TOP_EXPIRE"):
                w = 0.60
        else:
            # Strict 100 / 50 / 0
            if ev == "BOTTOM_CONFIRM":
                w = 1.00
            elif ev == "BOTTOM_ENTER":
                w = 0.75
            elif ev == "TOP_ENTER":
                w = 0.50
            elif ev == "TOP_CONFIRM":
                w = 0.00
            elif ev in ("BOTTOM_EXPIRE", "TOP_EXPIRE"):
                w = 0.50
        target_w[i] = w

    d["target_w"] = target_w
    # Position applied on day t is decided at close of day t-1 (executed at day t open)
    d["pos_w"] = d["target_w"].shift(1).fillna(0.60)

    mask = d["date"] >= pd.Timestamp(eval_start)
    if eval_end is not None:
        mask &= d["date"] <= pd.Timestamp(eval_end)
    sub = d[mask].copy().reset_index(drop=True)
    if len(sub) < 60:
        return {}

    closes = sub["close"].to_numpy(dtype=float)
    opens = sub["open"].to_numpy(dtype=float)
    pos = sub["pos_w"].to_numpy(dtype=float)
    m = len(sub)

    nav_strat = np.ones(m, dtype=float)
    nav_bh = np.ones(m, dtype=float)
    avg_w = float(np.mean(pos))
    nav_fixed = np.ones(m, dtype=float)

    prev_w = pos[0]
    for i in range(1, m):
        c_prev = closes[i - 1]
        o_curr = opens[i] if opens[i] > 0 else c_prev
        c_curr = closes[i]
        r_overnight = o_curr / c_prev - 1.0
        r_intraday = c_curr / o_curr - 1.0
        r_cc = c_curr / c_prev - 1.0

        dw = abs(pos[i] - prev_w)
        # Rebalance at open: overnight earned on prev_w, intraday earned on pos[i]
        strat_r = (1.0 + prev_w * r_overnight) * (1.0 - dw * cost_one_way) * (1.0 + pos[i] * r_intraday) - 1.0
        nav_strat[i] = nav_strat[i - 1] * (1.0 + strat_r)
        nav_bh[i] = nav_bh[i - 1] * (1.0 + r_cc)
        nav_fixed[i] = nav_fixed[i - 1] * (1.0 + avg_w * r_cc)
        prev_w = pos[i]

    def _stats(nav: np.ndarray) -> Dict[str, float]:
        years = (sub["date"].iloc[-1] - sub["date"].iloc[0]).days / 365.25
        cagr = float(nav[-1] ** (1.0 / max(years, 0.1)) - 1.0)
        peak = np.maximum.accumulate(nav)
        dd = nav / peak - 1.0
        mdd = float(np.min(dd))
        rets = np.diff(nav) / nav[:-1]
        vol = float(np.std(rets) * np.sqrt(252.0))
        sharpe = float(cagr / vol) if vol > 1e-9 else 0.0
        calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
        return {
            "total_ret": float(nav[-1] - 1.0),
            "cagr": cagr,
            "mdd": mdd,
            "vol": vol,
            "sharpe": sharpe,
            "calmar": calmar,
        }

    s_st = _stats(nav_strat)
    s_bh = _stats(nav_bh)
    s_fx = _stats(nav_fixed)
    return {
        "dates": sub["date"].dt.strftime("%Y-%m-%d").tolist(),
        "nav_strat": nav_strat.tolist(),
        "nav_bh": nav_bh.tolist(),
        "nav_fixed": nav_fixed.tolist(),
        "avg_weight": avg_w,
        "strat": s_st,
        "bh": s_bh,
        "fixed": s_fx,
        "excess_vs_fixed_cagr": s_st["cagr"] - s_fx["cagr"],
        "mdd_improve_vs_fixed": s_st["mdd"] - s_fx["mdd"],  # positive = smaller drawdown
        "excess_vs_bh_cagr": s_st["cagr"] - s_bh["cagr"],
        "mdd_improve_vs_bh": s_st["mdd"] - s_bh["mdd"],
    }


def evaluate_model_on_index(
    df: pd.DataFrame,
    ep: pd.DataFrame,
    state_col: str,
    event_col: str,
    eval_start: str,
    turning_pts: pd.DataFrame,
) -> Dict:
    """Compute comprehensive event accuracy, turning-point coverage, and timing performance."""
    ep_ann = annotate_episodes(df, ep, eval_start)

    def _dir_metrics(direction: str) -> Dict:
        sub = ep_ann[ep_ann["direction"] == direction]
        conf = sub[sub["confirmed"]]
        conf_120 = conf.dropna(subset=["conf_ret_120d"])
        warn_120 = sub.dropna(subset=["warn_ret_120d"])

        if direction == "BOTTOM":
            conf_ok = int((conf_120["conf_ret_120d"] > 0).sum())
            warn_ok = int((warn_120["warn_ret_120d"] > 0).sum())
        else:
            conf_ok = int((conf_120["conf_ret_120d"] < 0).sum())
            warn_ok = int((warn_120["warn_ret_120d"] < 0).sum())

        # Turning-point coverage
        tp_sub = turning_pts[turning_pts["type"] == direction] if not turning_pts.empty else pd.DataFrame()
        covered = 0
        for _, tp in tp_sub.iterrows():
            hit = False
            for _, r in sub.iterrows():
                # Overlap within +/- 30 trading days around watch interval & extreme close within 12%
                in_time = (r["start_idx"] - 30 <= tp["idx"] <= r["end_idx"] + 30)
                close_px = abs(r["extreme_close"] / tp["close"] - 1.0) <= 0.12
                if in_time and close_px:
                    hit = True
                    break
            if hit:
                covered += 1

        return {
            "episodes": int(len(sub)),
            "confirmed": int(len(conf)),
            "warn_valid_120": int(len(warn_120)),
            "warn_hit_120": warn_ok,
            "warn_acc_120": float(warn_ok / len(warn_120)) if len(warn_120) else np.nan,
            "warn_avg_120": float(warn_120["warn_ret_120d"].mean()) if len(warn_120) else np.nan,
            "conf_valid_120": int(len(conf_120)),
            "conf_hit_120": conf_ok,
            "conf_acc_120": float(conf_ok / len(conf_120)) if len(conf_120) else np.nan,
            "conf_avg_60": float(conf["conf_ret_60d"].mean()) if len(conf.dropna(subset=["conf_ret_60d"])) else np.nan,
            "conf_avg_120": float(conf_120["conf_ret_120d"].mean()) if len(conf_120) else np.nan,
            "conf_avg_250": float(conf["conf_ret_250d"].mean()) if len(conf.dropna(subset=["conf_ret_250d"])) else np.nan,
            "conf_mae_120": float(conf["conf_mae_120d"].mean()) if len(conf.dropna(subset=["conf_mae_120d"])) else np.nan,
            "tp_total": int(len(tp_sub)),
            "tp_covered": int(covered),
            "tp_coverage": float(covered / len(tp_sub)) if len(tp_sub) else np.nan,
        }

    timing = simulate_timing(df, state_col, event_col, eval_start=eval_start, alloc_mode="cycle")
    return {
        "bottom": _dir_metrics("BOTTOM"),
        "top": _dir_metrics("TOP"),
        "timing": timing,
        "episodes_df": ep_ann,
    }


def run_lookahead_audit(panel_full: Dict[str, pd.DataFrame], v3_full: Dict[str, pd.DataFrame]) -> Dict:
    """
    Truncate ALL raw input series at historical checkpoint dates, rebuild features & V3 from scratch,
    and assert bit-for-bit equality on the checkpoint date.
    """
    checkpoints = ["2015-06-19", "2019-02-01", "2021-02-26", "2024-09-26"]
    check_cols = [
        "erp",
        "erp_pct_750",
        "erp_pct_blend",
        "breadth_ma60",
        "congestion_pct_750",
        "margin_roc_60",
        "adaptive_thresh",
        "bot_l2_score",
        "top_l2_score",
        "v3_state",
    ]
    results = []
    all_passed = True
    for cp in checkpoints:
        _, panel_cut = build_all_index_features(cutoff_date=cp)
        v3_cut, _ = run_v3_model(panel_cut["000300"])
        row_cut = v3_cut[v3_cut["date"] == pd.Timestamp(cp)].iloc[0]
        row_full = v3_full["000300"][v3_full["000300"]["date"] == pd.Timestamp(cp)].iloc[0]

        diffs = {}
        for c in check_cols:
            a, b = row_cut[c], row_full[c]
            if pd.isna(a) and pd.isna(b):
                continue
            if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
                if not np.isclose(float(a), float(b), rtol=1e-10, atol=1e-12):
                    diffs[c] = (float(a), float(b))
            elif a != b:
                diffs[c] = (a, b)
        passed = len(diffs) == 0
        if not passed:
            all_passed = False
        results.append({"date": cp, "passed": passed, "diffs": diffs})

    return {"all_passed": all_passed, "checkpoints": results}


def run_sensitivity_grid(hs300_feat: pd.DataFrame, eval_start: str = "2014-01-02") -> pd.DataFrame:
    """Test 9 parameter combinations around default V3Config on CSI 300 to check stability."""
    tp = find_major_turning_points(hs300_feat, eval_start=eval_start)
    rows = []
    for atr_m in (3.5, 4.2, 5.0):
        for l2_min in (1, 2, 3):
            cfg = V3Config(atr_mult=atr_m, bot_l2_min=l2_min, top_l2_min=l2_min)
            v3_df, v3_ep = run_v3_model(hs300_feat, cfg=cfg)
            ev = evaluate_model_on_index(v3_df, v3_ep, "v3_state", "v3_event", eval_start, tp)
            b, t, tm = ev["bottom"], ev["top"], ev["timing"]
            rows.append(
                {
                    "atr_mult": atr_m,
                    "l2_min": l2_min,
                    "bot_ep": b["episodes"],
                    "bot_conf": b["confirmed"],
                    "bot_conf_acc": b["conf_acc_120"],
                    "bot_conf_ret120": b["conf_avg_120"],
                    "top_ep": t["episodes"],
                    "top_conf": t["confirmed"],
                    "top_conf_acc": t["conf_acc_120"],
                    "top_conf_ret120": t["conf_avg_120"],
                    "cagr": tm["strat"]["cagr"],
                    "mdd": tm["strat"]["mdd"],
                    "sharpe": tm["strat"]["sharpe"],
                    "excess_vs_fixed": tm["excess_vs_fixed_cagr"],
                }
            )
    return pd.DataFrame(rows)


def run_full_backtest() -> Dict:
    print("[Backtest] Building strictly causal features for all 7 indices...")
    market_df, panel = build_all_index_features()

    v2_frames: Dict[str, pd.DataFrame] = {}
    v3_frames: Dict[str, pd.DataFrame] = {}
    v2_eps: Dict[str, pd.DataFrame] = {}
    v3_eps: Dict[str, pd.DataFrame] = {}
    summary_rows: List[Dict] = []
    oos_rows: List[Dict] = []

    for meta in INDICES:
        code = meta["code"]
        name = meta["name"]
        feat = panel[code]

        # Fair evaluation start: max(2014-01-02, first date with valid erp_pct_750 & dd_500)
        valid_mask = feat["erp_pct_750"].notna() & feat["dd_500"].notna()
        first_valid = feat.loc[valid_mask, "date"].iloc[0]
        eval_start = max(pd.Timestamp("2014-01-02"), first_valid).strftime("%Y-%m-%d")

        tp = find_major_turning_points(feat, eval_start=eval_start)
        v2_df, v2_ep = run_v2_model(feat)
        v3_df, v3_ep = run_v3_model(feat)

        v2_frames[code] = v2_df
        v3_frames[code] = v3_df

        ev2 = evaluate_model_on_index(v2_df, v2_ep, "v2_state", "v2_event", eval_start, tp)
        ev3 = evaluate_model_on_index(v3_df, v3_ep, "v3_state", "v3_event", eval_start, tp)

        v2_eps[code] = ev2["episodes_df"]
        v3_eps[code] = ev3["episodes_df"]

        # Save per-index daily series & episodes
        v3_df.to_csv(OUT_DIR / f"daily_v3_{code}.csv", index=False, encoding="utf-8-sig")
        if not ev3["episodes_df"].empty:
            ev3["episodes_df"].to_csv(OUT_DIR / f"episodes_v3_{code}.csv", index=False, encoding="utf-8-sig")
        if not ev2["episodes_df"].empty:
            ev2["episodes_df"].to_csv(OUT_DIR / f"episodes_v2_{code}.csv", index=False, encoding="utf-8-sig")

        for ver, ev in (("V2", ev2), ("V3", ev3)):
            b, t, tm = ev["bottom"], ev["top"], ev["timing"]
            summary_rows.append(
                {
                    "code": code,
                    "name": name,
                    "style": meta["style"],
                    "eval_start": eval_start,
                    "model": ver,
                    "bot_ep": b["episodes"],
                    "bot_conf": b["confirmed"],
                    "bot_conf_acc": b["conf_acc_120"],
                    "bot_conf_ret120": b["conf_avg_120"],
                    "bot_conf_mae120": b["conf_mae_120"],
                    "bot_tp_cov": b["tp_coverage"],
                    "bot_tp_str": f"{b['tp_covered']}/{b['tp_total']}",
                    "top_ep": t["episodes"],
                    "top_conf": t["confirmed"],
                    "top_conf_acc": t["conf_acc_120"],
                    "top_conf_ret120": t["conf_avg_120"],
                    "top_conf_mae120": t["conf_mae_120"],
                    "top_tp_cov": t["tp_coverage"],
                    "top_tp_str": f"{t['tp_covered']}/{t['tp_total']}",
                    "avg_weight": tm["avg_weight"] if tm else np.nan,
                    "cagr": tm["strat"]["cagr"] if tm else np.nan,
                    "mdd": tm["strat"]["mdd"] if tm else np.nan,
                    "sharpe": tm["strat"]["sharpe"] if tm else np.nan,
                    "calmar": tm["strat"]["calmar"] if tm else np.nan,
                    "bh_cagr": tm["bh"]["cagr"] if tm else np.nan,
                    "bh_mdd": tm["bh"]["mdd"] if tm else np.nan,
                    "fixed_cagr": tm["fixed"]["cagr"] if tm else np.nan,
                    "fixed_mdd": tm["fixed"]["mdd"] if tm else np.nan,
                    "excess_vs_fixed": tm["excess_vs_fixed_cagr"] if tm else np.nan,
                    "mdd_imp_vs_fixed": tm["mdd_improve_vs_fixed"] if tm else np.nan,
                }
            )

        # Sub-period OOS check for indices with full 2014-2026 history
        if eval_start <= "2014-06-01":
            for period_name, p_start, p_end in (
                ("2014-2020", "2014-01-02", "2020-12-31"),
                ("2021-2026", "2021-01-04", "2026-12-30"),
            ):
                t2 = simulate_timing(v2_df, "v2_state", "v2_event", p_start, p_end)
                t3 = simulate_timing(v3_df, "v3_state", "v3_event", p_start, p_end)
                oos_rows.append(
                    {
                        "code": code,
                        "name": name,
                        "period": period_name,
                        "v2_cagr": t2["strat"]["cagr"],
                        "v2_mdd": t2["strat"]["mdd"],
                        "v2_sharpe": t2["strat"]["sharpe"],
                        "v3_cagr": t3["strat"]["cagr"],
                        "v3_mdd": t3["strat"]["mdd"],
                        "v3_sharpe": t3["strat"]["sharpe"],
                        "bh_cagr": t3["bh"]["cagr"],
                        "bh_mdd": t3["bh"]["mdd"],
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "v2_vs_v3_summary.csv", index=False, encoding="utf-8-sig")

    oos_df = pd.DataFrame(oos_rows)
    oos_df.to_csv(OUT_DIR / "subperiod_oos_comparison.csv", index=False, encoding="utf-8-sig")

    regime_df = build_multi_index_regime(v3_frames)
    regime_df.to_csv(OUT_DIR / "multi_index_regime.csv", index=False, encoding="utf-8-sig")

    print("[Backtest] Running 9-point parameter sensitivity grid on CSI 300...")
    sens_df = run_sensitivity_grid(panel["000300"])
    sens_df.to_csv(OUT_DIR / "sensitivity_grid_hs300.csv", index=False, encoding="utf-8-sig")

    print("[Backtest] Running strict zero-lookahead truncation audit (4 historical checkpoints)...")
    audit = run_lookahead_audit(panel, v3_frames)
    (OUT_DIR / "lookahead_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    # Print crisp console summary
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    print("\n================ V2 vs V3 SUMMARY (7 INDICES) ================")
    cols_show = [
        "code",
        "name",
        "model",
        "bot_ep",
        "bot_conf",
        "bot_conf_acc",
        "bot_conf_ret120",
        "top_ep",
        "top_conf",
        "top_conf_acc",
        "top_conf_ret120",
        "cagr",
        "mdd",
        "sharpe",
        "excess_vs_fixed",
    ]
    print(summary_df[cols_show].to_string(index=False))

    print("\n================ CSI 300 V2 EPISODES ================")
    if not v2_eps["000300"].empty:
        print(
            v2_eps["000300"][
                ["direction", "start_date", "end_date", "confirmed", "warn_ret_120d", "conf_ret_120d", "conf_mae_120d"]
            ].to_string(index=False)
        )

    print("\n================ CSI 300 V3 EPISODES ================")
    if not v3_eps["000300"].empty:
        print(
            v3_eps["000300"][
                [
                    "direction",
                    "start_date",
                    "end_date",
                    "confirmed",
                    "confirm_thresh",
                    "max_l2_score",
                    "warn_ret_120d",
                    "conf_ret_120d",
                    "conf_mae_120d",
                ]
            ].to_string(index=False)
        )

    print("\n================ SUB-PERIOD SPLIT (2014-2020 vs 2021-2026) ================")
    print(oos_df.to_string(index=False))

    print("\n================ SENSITIVITY GRID (CSI 300) ================")
    print(sens_df.to_string(index=False))

    print(f"\n================ ZERO-LOOKAHEAD AUDIT: {'PASS' if audit['all_passed'] else 'FAIL'} ================")
    for cp in audit["checkpoints"]:
        print(f"  {cp['date']}: {'PASS' if cp['passed'] else 'FAIL'} {cp['diffs']}")

    return {
        "summary": summary_df,
        "oos": oos_df,
        "sensitivity": sens_df,
        "audit": audit,
        "regime": regime_df,
        "v2_frames": v2_frames,
        "v3_frames": v3_frames,
        "v2_eps": v2_eps,
        "v3_eps": v3_eps,
    }


if __name__ == "__main__":
    run_full_backtest()
