"""
V2 Baseline Model & V3 Three-Layer Adaptive Top/Bottom Model.

States:
  0  = NEUTRAL       (中性)
  1  = BOTTOM_WATCH  (底部警戒区)
  2  = BOTTOM_CONFIRM(底部反转确认 - 瞬时事件/确认后保持至离开观察期或用于择时)
 -1  = TOP_WATCH     (顶部警戒区)
 -2  = TOP_CONFIRM   (顶部反转确认)

Every decision on day t strictly uses data <= day t (zero lookahead).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class V3Config:
    # Layer 1: Valuation & Volatility-scaled cycle extremes (strictly extreme territory)
    bot_erp_blend_min: float = 0.84
    bot_erp_750_alt: float = 0.90
    top_erp_blend_max: float = 0.16
    top_erp_1250_max: float = 0.22
    bot_dd_floor: float = 0.20
    bot_dd_vol_mult: float = 0.85
    top_rally_floor: float = 0.30
    top_rally_vol_mult: float = 1.25
    bot_near_low_250: float = 0.045
    top_near_high_250: float = -0.04

    # Layer 2: Exhaustion / Divergence resonance minimum score (out of 4)
    bot_l2_min: int = 2
    top_l2_min: int = 2

    # Layer 3: ATR-adaptive reversal confirmation + trend/volume/breadth resonance
    atr_mult: float = 4.2
    rev_min: float = 0.055
    rev_max: float = 0.14
    watch_expiry_days: int = 60
    confirm_cooldown_days: int = 25
    require_ma20_resonance: bool = True
    require_vol_or_breadth: bool = True


def run_v2_model(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Faithful reproduction of the original V2 model:
      - Bottom watch: ERP_pct_750 >= 0.90 AND dd_500 <= -0.20 AND dist_low_250 <= 0.03
      - Top watch   : ERP_pct_750 <= 0.10 AND rally_500 >= 0.30 AND dist_high_250 >= -0.03
      - Confirm/Exit: fixed +/-8% from dynamic extreme, or 60 trading days expiry.
    """
    d = df.copy().reset_index(drop=True)
    n = len(d)

    bot_raw = (
        (d["erp_pct_750"] >= 0.90)
        & (d["dd_500"] <= -0.20)
        & (d["dist_low_250"] <= 0.03)
    ).fillna(False).to_numpy()

    top_raw = (
        (d["erp_pct_750"] <= 0.10)
        & (d["rally_500"] >= 0.30)
        & (d["dist_high_250"] >= -0.03)
    ).fillna(False).to_numpy()

    closes = d["close"].to_numpy(dtype=float)
    dates = d["date"].to_numpy()

    state = np.zeros(n, dtype=int)  # 0 neutral, 1 bottom_watch, -1 top_watch
    event = np.full(n, "", dtype=object)
    dyn_extreme = np.full(n, np.nan, dtype=float)
    episodes: List[Dict] = []

    cur_state = 0
    ep_start_idx = -1
    last_trigger_idx = -1
    ext_price = np.nan

    for i in range(n):
        c = closes[i]
        if cur_state == 0:
            if bot_raw[i]:
                cur_state = 1
                ep_start_idx = i
                last_trigger_idx = i
                ext_price = c
                state[i] = 1
                event[i] = "BOTTOM_ENTER"
                dyn_extreme[i] = ext_price
            elif top_raw[i]:
                cur_state = -1
                ep_start_idx = i
                last_trigger_idx = i
                ext_price = c
                state[i] = -1
                event[i] = "TOP_ENTER"
                dyn_extreme[i] = ext_price
        elif cur_state == 1:
            if bot_raw[i]:
                last_trigger_idx = i
            if c < ext_price:
                ext_price = c
            dyn_extreme[i] = ext_price
            rebound = c / ext_price - 1.0
            expired = (i - last_trigger_idx) >= 60
            if rebound >= 0.08 or expired or top_raw[i]:
                exit_reason = "CONFIRM_8PCT" if rebound >= 0.08 else ("OPPOSITE" if top_raw[i] else "EXPIRED")
                event[i] = "BOTTOM_CONFIRM" if rebound >= 0.08 else "BOTTOM_EXPIRE"
                episodes.append(
                    {
                        "direction": "BOTTOM",
                        "start_idx": ep_start_idx,
                        "end_idx": i,
                        "start_date": pd.Timestamp(dates[ep_start_idx]),
                        "end_date": pd.Timestamp(dates[i]),
                        "start_close": closes[ep_start_idx],
                        "end_close": c,
                        "extreme_close": ext_price,
                        "confirmed": rebound >= 0.08,
                        "exit_reason": exit_reason,
                        "duration_days": i - ep_start_idx,
                        "confirm_thresh": 0.08,
                    }
                )
                cur_state = 0
                state[i] = 2 if rebound >= 0.08 else 0
                if top_raw[i]:
                    cur_state = -1
                    ep_start_idx = i
                    last_trigger_idx = i
                    ext_price = c
                    state[i] = -1
                    event[i] = "TOP_ENTER"
            else:
                state[i] = 1
        elif cur_state == -1:
            if top_raw[i]:
                last_trigger_idx = i
            if c > ext_price:
                ext_price = c
            dyn_extreme[i] = ext_price
            pullback = 1.0 - c / ext_price
            expired = (i - last_trigger_idx) >= 60
            if pullback >= 0.08 or expired or bot_raw[i]:
                exit_reason = "CONFIRM_8PCT" if pullback >= 0.08 else ("OPPOSITE" if bot_raw[i] else "EXPIRED")
                event[i] = "TOP_CONFIRM" if pullback >= 0.08 else "TOP_EXPIRE"
                episodes.append(
                    {
                        "direction": "TOP",
                        "start_idx": ep_start_idx,
                        "end_idx": i,
                        "start_date": pd.Timestamp(dates[ep_start_idx]),
                        "end_date": pd.Timestamp(dates[i]),
                        "start_close": closes[ep_start_idx],
                        "end_close": c,
                        "extreme_close": ext_price,
                        "confirmed": pullback >= 0.08,
                        "exit_reason": exit_reason,
                        "duration_days": i - ep_start_idx,
                        "confirm_thresh": 0.08,
                    }
                )
                cur_state = 0
                state[i] = -2 if pullback >= 0.08 else 0
                if bot_raw[i]:
                    cur_state = 1
                    ep_start_idx = i
                    last_trigger_idx = i
                    ext_price = c
                    state[i] = 1
                    event[i] = "BOTTOM_ENTER"
            else:
                state[i] = -1

    # Record still-open episode at end of sample (unconfirmed)
    if cur_state != 0:
        episodes.append(
            {
                "direction": "BOTTOM" if cur_state == 1 else "TOP",
                "start_idx": ep_start_idx,
                "end_idx": n - 1,
                "start_date": pd.Timestamp(dates[ep_start_idx]),
                "end_date": pd.Timestamp(dates[n - 1]),
                "start_close": closes[ep_start_idx],
                "end_close": closes[n - 1],
                "extreme_close": ext_price,
                "confirmed": False,
                "exit_reason": "OPEN",
                "duration_days": (n - 1) - ep_start_idx,
                "confirm_thresh": 0.08,
            }
        )

    out = d[["date", "open", "close", "high", "low", "erp", "erp_pct_750", "dd_500", "rally_500"]].copy()
    out["v2_bot_raw"] = bot_raw
    out["v2_top_raw"] = top_raw
    out["v2_state"] = state
    out["v2_event"] = event
    out["v2_dyn_extreme"] = dyn_extreme
    return out, pd.DataFrame(episodes)


def run_v3_model(df: pd.DataFrame, cfg: V3Config | None = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    V3 Three-Layer Adaptive Top/Bottom Model:
      Layer 1: Blended 3Y+5Y ERP extremes + volatility-scaled 500d drawdown/rally + 250d proximity
      Layer 2: 31-industry Shenwan market breadth + crowding + T-1 margin leverage exhaustion (4-pt score)
      Layer 3: ATR-adaptive reversal threshold + MA20 trend resonance + volume/breadth confirmation
    """
    if cfg is None:
        cfg = V3Config()

    d = df.copy().reset_index(drop=True)
    n = len(d)

    vol250 = d["vol250"].fillna(0.22).clip(0.10, 0.50)

    # --- Layer 1: Extreme valuation + volatility-scaled cycle stretch ---
    bot_dd_req = -np.maximum(cfg.bot_dd_floor, cfg.bot_dd_vol_mult * vol250)
    top_rally_req = np.maximum(cfg.top_rally_floor, cfg.top_rally_vol_mult * vol250)

    bot_l1_val = (d["erp_pct_blend"] >= cfg.bot_erp_blend_min) | (d["erp_pct_750"] >= cfg.bot_erp_750_alt)
    bot_l1_dd = d["dd_500"] <= bot_dd_req
    bot_l1_near = d["dist_low_250"] <= cfg.bot_near_low_250
    bot_l1 = (bot_l1_val & bot_l1_dd & bot_l1_near).fillna(False)

    # Top L1 requires both blended ERP low AND 5Y ERP not in mid/high zone (stops 2014-12 early-bull false top!)
    erp_1250_ok = d["erp_pct_1250"].isna() | (d["erp_pct_1250"] <= cfg.top_erp_1250_max)
    top_l1_val = (d["erp_pct_blend"] <= cfg.top_erp_blend_max) & erp_1250_ok
    top_l1_rally = d["rally_500"] >= top_rally_req
    top_l1_near = d["dist_high_250"] >= cfg.top_near_high_250
    top_l1 = (top_l1_val & top_l1_rally & top_l1_near).fillna(False)

    # --- Layer 2: Market Breadth + Crowding + Leverage Cycle Exhaustion (0-4 score) ---
    # Bottom Layer-2 (4 genuinely discriminating washout confirmations):
    b_l2_breadth = (d["breadth_ma60"] <= 0.22) | (d["ind_dd250_med"] <= -0.22)
    b_l2_val_conf = (d["below_net_pct_750"] >= 0.75) | (d["pb_pct_750"] <= 0.18)
    # Margin washout (fallback to turnover contraction prior to late-2012 margin availability)
    has_margin = d["margin_roc_60"].notna()
    b_l2_margin = np.where(
        has_margin,
        (d["margin_roc_60"] <= -0.04) | (d["margin_dd_250"] <= -0.08) | (d["maint_ratio_pct_750"] <= 0.22),
        d["amt_ratio_120"] <= 0.72,
    )
    b_l2_sentiment = (
        (d["amt_ratio_120"] <= 0.72)  # cold/deserted bottom
        | ((d["vol20_pct_250"] >= 0.80) & (d["ret20"] <= -0.08))  # panic flush bottom
    )
    bot_l2_score = (
        b_l2_breadth.fillna(False).astype(int)
        + b_l2_val_conf.fillna(False).astype(int)
        + pd.Series(b_l2_margin, index=d.index).fillna(False).astype(int)
        + b_l2_sentiment.fillna(False).astype(int)
    )

    # Top Layer-2 (4 genuinely discriminating exhaustion confirmations — no free points!):
    t_l2_breadth = (
        (d["breadth_ma60_drop"] >= 0.15)
        | ((d["close"] >= d["high_60"] * 0.98) & (d["breadth_ma60"] <= 0.58) & (d["ind_nh60_ratio"] <= 0.22))
    )
    t_l2_crowd = (d["congestion_pct_750"] >= 0.78) | (d["amt_ratio_120"] >= 1.55)
    t_l2_margin = np.where(
        has_margin,
        (
            (d["margin_pct_750"] >= 0.78)
            & ((d["margin_roc_60"] >= 0.18) | ((d["margin_roc_20_peak40"] - d["margin_roc_20"]) >= 0.05))
        )
        | (d["margin_buy_share_pct_750"] >= 0.85),
        d["amt_ratio_120"] >= 1.65,
    )
    t_l2_fade = (d["ret20_fade"] >= 0.08) & (d["vol20_pct_250"] >= 0.65)
    top_l2_score = (
        t_l2_breadth.fillna(False).astype(int)
        + t_l2_crowd.fillna(False).astype(int)
        + pd.Series(t_l2_margin, index=d.index).fillna(False).astype(int)
        + t_l2_fade.fillna(False).astype(int)
    )

    bot_gate = (bot_l1 & (bot_l2_score >= cfg.bot_l2_min)).to_numpy()
    top_gate = (top_l1 & (top_l2_score >= cfg.top_l2_min)).to_numpy()

    # --- Layer 3: Volatility-adaptive reversal threshold + Trend/Volume/Breadth resonance ---
    adaptive_thresh = (cfg.atr_mult * d["natr20"].fillna(0.018)).clip(cfg.rev_min, cfg.rev_max).to_numpy(dtype=float)

    ma20_up = ((d["close"] > d["ma20"]) & (d["ma20_slope5"] >= -0.005)).fillna(False).to_numpy()
    ma20_dn = ((d["close"] < d["ma20"]) & (d["ma20_slope5"] <= 0.005)).fillna(False).to_numpy()

    bot_vb_ok = (
        (d["amt_ratio_20"] >= 1.03)
        | (d["breadth_ma20"] >= 0.50)
        | (d["breadth_ma20_thrust"] >= 0.22)
    ).fillna(True).to_numpy()

    top_vb_ok = (
        (d["breadth_ma20"] <= 0.45)
        | (d["close"] < d["ma60"])
        | (d["breadth_ma60_drop"] >= 0.15)
    ).fillna(True).to_numpy()

    closes = d["close"].to_numpy(dtype=float)
    dates = d["date"].to_numpy()

    state = np.zeros(n, dtype=int)
    event = np.full(n, "", dtype=object)
    dyn_extreme = np.full(n, np.nan, dtype=float)
    episodes: List[Dict] = []

    cur_state = 0
    ep_start_idx = -1
    last_trigger_idx = -1
    ext_price = np.nan
    ep_max_l2 = 0
    last_bot_conf_idx = -9999
    last_top_conf_idx = -9999

    for i in range(n):
        c = closes[i]
        th = adaptive_thresh[i]
        if cur_state == 0:
            if bot_gate[i] and (i - last_bot_conf_idx) >= cfg.confirm_cooldown_days:
                cur_state = 1
                ep_start_idx = i
                last_trigger_idx = i
                ext_price = c
                ep_max_l2 = int(bot_l2_score.iloc[i])
                state[i] = 1
                event[i] = "BOTTOM_ENTER"
                dyn_extreme[i] = ext_price
            elif top_gate[i] and (i - last_top_conf_idx) >= cfg.confirm_cooldown_days:
                cur_state = -1
                ep_start_idx = i
                last_trigger_idx = i
                ext_price = c
                ep_max_l2 = int(top_l2_score.iloc[i])
                state[i] = -1
                event[i] = "TOP_ENTER"
                dyn_extreme[i] = ext_price
        elif cur_state == 1:
            if bot_gate[i]:
                last_trigger_idx = i
                ep_max_l2 = max(ep_max_l2, int(bot_l2_score.iloc[i]))
            if c < ext_price:
                ext_price = c
            dyn_extreme[i] = ext_price

            rebound = c / ext_price - 1.0
            cond_rev = rebound >= th
            cond_ma = (not cfg.require_ma20_resonance) or ma20_up[i]
            cond_vb = (not cfg.require_vol_or_breadth) or bot_vb_ok[i]
            confirmed = cond_rev and cond_ma and cond_vb
            if rebound >= th * 1.5 and ma20_up[i]:
                confirmed = True

            expired = (i - last_trigger_idx) >= cfg.watch_expiry_days
            if confirmed or expired or top_gate[i]:
                exit_reason = "CONFIRM_ADAPTIVE" if confirmed else ("OPPOSITE" if top_gate[i] else "EXPIRED")
                event[i] = "BOTTOM_CONFIRM" if confirmed else "BOTTOM_EXPIRE"
                if confirmed:
                    last_bot_conf_idx = i
                episodes.append(
                    {
                        "direction": "BOTTOM",
                        "start_idx": ep_start_idx,
                        "end_idx": i,
                        "start_date": pd.Timestamp(dates[ep_start_idx]),
                        "end_date": pd.Timestamp(dates[i]),
                        "start_close": closes[ep_start_idx],
                        "end_close": c,
                        "extreme_close": ext_price,
                        "confirmed": confirmed,
                        "exit_reason": exit_reason,
                        "duration_days": i - ep_start_idx,
                        "confirm_thresh": float(th),
                        "max_l2_score": ep_max_l2,
                    }
                )
                cur_state = 0
                state[i] = 2 if confirmed else 0
                if top_gate[i] and (i - last_top_conf_idx) >= cfg.confirm_cooldown_days:
                    cur_state = -1
                    ep_start_idx = i
                    last_trigger_idx = i
                    ext_price = c
                    ep_max_l2 = int(top_l2_score.iloc[i])
                    state[i] = -1
                    event[i] = "TOP_ENTER"
            else:
                state[i] = 1
        elif cur_state == -1:
            if top_gate[i]:
                last_trigger_idx = i
                ep_max_l2 = max(ep_max_l2, int(top_l2_score.iloc[i]))
            if c > ext_price:
                ext_price = c
            dyn_extreme[i] = ext_price

            pullback = 1.0 - c / ext_price
            cond_rev = pullback >= th
            cond_ma = (not cfg.require_ma20_resonance) or ma20_dn[i]
            cond_vb = (not cfg.require_vol_or_breadth) or top_vb_ok[i]
            confirmed = cond_rev and cond_ma and cond_vb
            if pullback >= th * 1.5 and ma20_dn[i]:
                confirmed = True

            expired = (i - last_trigger_idx) >= cfg.watch_expiry_days
            if confirmed or expired or bot_gate[i]:
                exit_reason = "CONFIRM_ADAPTIVE" if confirmed else ("OPPOSITE" if bot_gate[i] else "EXPIRED")
                event[i] = "TOP_CONFIRM" if confirmed else "TOP_EXPIRE"
                if confirmed:
                    last_top_conf_idx = i
                episodes.append(
                    {
                        "direction": "TOP",
                        "start_idx": ep_start_idx,
                        "end_idx": i,
                        "start_date": pd.Timestamp(dates[ep_start_idx]),
                        "end_date": pd.Timestamp(dates[i]),
                        "start_close": closes[ep_start_idx],
                        "end_close": c,
                        "extreme_close": ext_price,
                        "confirmed": confirmed,
                        "exit_reason": exit_reason,
                        "duration_days": i - ep_start_idx,
                        "confirm_thresh": float(th),
                        "max_l2_score": ep_max_l2,
                    }
                )
                cur_state = 0
                state[i] = -2 if confirmed else 0
                if bot_gate[i] and (i - last_bot_conf_idx) >= cfg.confirm_cooldown_days:
                    cur_state = 1
                    ep_start_idx = i
                    last_trigger_idx = i
                    ext_price = c
                    ep_max_l2 = int(bot_l2_score.iloc[i])
                    state[i] = 1
                    event[i] = "BOTTOM_ENTER"
            else:
                state[i] = -1

    if cur_state != 0:
        episodes.append(
            {
                "direction": "BOTTOM" if cur_state == 1 else "TOP",
                "start_idx": ep_start_idx,
                "end_idx": n - 1,
                "start_date": pd.Timestamp(dates[ep_start_idx]),
                "end_date": pd.Timestamp(dates[n - 1]),
                "start_close": closes[ep_start_idx],
                "end_close": closes[n - 1],
                "extreme_close": ext_price,
                "confirmed": False,
                "exit_reason": "OPEN",
                "duration_days": (n - 1) - ep_start_idx,
                "confirm_thresh": float(adaptive_thresh[n - 1]),
                "max_l2_score": ep_max_l2,
            }
        )

    # Continuous interpretable pressure scores (0-100) for dashboard monitoring (does NOT affect discrete rules)
    bot_pressure = (
        40.0 * d["erp_pct_blend"].fillna(0.5)
        + 25.0 * (-d["dd_500"].fillna(0.0) / 0.35).clip(0, 1)
        + 20.0 * (bot_l2_score / 4.0)
        + 15.0 * (1.0 - d["breadth_ma60"].fillna(0.5))
    ).clip(0, 100)

    top_pressure = (
        30.0 * (1.0 - d["erp_pct_blend"].fillna(0.5))
        + 25.0 * (d["rally_500"].fillna(0.0) / 0.70).clip(0, 1)
        + 25.0 * (top_l2_score / 4.0)
        + 20.0 * d["congestion_pct_750"].fillna(0.5)
    ).clip(0, 100)

    out = d[
        [
            "date",
            "open",
            "close",
            "high",
            "low",
            "erp",
            "erp_pct_750",
            "erp_pct_1250",
            "erp_pct_blend",
            "pe_daily",
            "pb_daily",
            "dd_500",
            "rally_500",
            "dist_low_250",
            "dist_high_250",
            "natr20",
            "vol250",
            "ma20",
            "ma60",
            "breadth_ma20",
            "breadth_ma60",
            "breadth_ma60_drop",
            "ind_dd250_med",
            "congestion",
            "congestion_pct_750",
            "below_net_ratio",
            "below_net_pct_750",
            "margin_bal",
            "margin_roc_60",
            "margin_pct_750",
            "amt_ratio_120",
        ]
    ].copy()
    out["bot_l1"] = bot_l1
    out["top_l1"] = top_l1
    out["bot_l1_val"] = bot_l1_val.fillna(False)
    out["bot_l1_dd"] = bot_l1_dd.fillna(False)
    out["bot_l1_near"] = bot_l1_near.fillna(False)
    out["top_l1_val"] = top_l1_val.fillna(False)
    out["top_l1_rally"] = top_l1_rally.fillna(False)
    out["top_l1_near"] = top_l1_near.fillna(False)
    out["bot_dd_req"] = bot_dd_req
    out["top_rally_req"] = top_rally_req
    out["bot_l2_score"] = bot_l2_score
    out["top_l2_score"] = top_l2_score
    out["b_l2_breadth"] = b_l2_breadth.fillna(False)
    out["b_l2_val_conf"] = b_l2_val_conf.fillna(False)
    out["b_l2_margin"] = pd.Series(b_l2_margin, index=d.index).fillna(False)
    out["b_l2_sentiment"] = b_l2_sentiment.fillna(False)
    out["t_l2_breadth"] = t_l2_breadth.fillna(False)
    out["t_l2_crowd"] = t_l2_crowd.fillna(False)
    out["t_l2_margin"] = pd.Series(t_l2_margin, index=d.index).fillna(False)
    out["t_l2_fade"] = t_l2_fade.fillna(False)
    out["adaptive_thresh"] = adaptive_thresh
    out["v3_state"] = state
    out["v3_event"] = event
    out["v3_dyn_extreme"] = dyn_extreme
    out["bot_pressure"] = bot_pressure
    out["top_pressure"] = top_pressure
    return out, pd.DataFrame(episodes)


def build_multi_index_regime(v3_results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Aggregate the 7-index V3 states into a daily cross-index structural differentiation monitor.
    """
    codes = list(v3_results.keys())
    base_dates = v3_results["000300"][["date"]].copy()

    state_cols = []
    above60_cols = []
    for code in codes:
        sub = v3_results[code][["date", "close", "ma60", "v3_state", "bot_pressure", "top_pressure"]].copy()
        sub[f"st_{code}"] = sub["v3_state"]
        sub[f"a60_{code}"] = (sub["close"] > sub["ma60"]).astype(float)
        sub[f"bp_{code}"] = sub["bot_pressure"]
        sub[f"tp_{code}"] = sub["top_pressure"]
        base_dates = pd.merge(
            base_dates,
            sub[["date", f"st_{code}", f"a60_{code}", f"bp_{code}", f"tp_{code}"]],
            on="date",
            how="left",
        )
        state_cols.append(f"st_{code}")
        above60_cols.append(f"a60_{code}")

    st_mat = base_dates[state_cols]
    base_dates["active_indices"] = st_mat.notna().sum(axis=1)
    base_dates["bot_watch_cnt"] = (st_mat > 0).sum(axis=1)
    base_dates["top_watch_cnt"] = (st_mat < 0).sum(axis=1)
    base_dates["above_ma60_cnt"] = base_dates[above60_cols].sum(axis=1)

    # Style spread: Large/Value (HS300 + Dividend) vs Small/Growth (CSI1000 + ChiNext)
    base_dates["large_val_bp"] = base_dates[["bp_000300", "bp_000922"]].mean(axis=1)
    base_dates["small_gro_bp"] = base_dates[["bp_000852", "bp_399006"]].mean(axis=1)
    base_dates["style_bp_spread"] = base_dates["small_gro_bp"] - base_dates["large_val_bp"]

    # Relative strength 60d: HS300 vs CSI1000, ChiNext vs Dividend
    c300 = v3_results["000300"].set_index("date")["close"]
    c1000 = v3_results["000852"].set_index("date")["close"]
    ccyb = v3_results["399006"].set_index("date")["close"]
    cdiv = v3_results["000922"].set_index("date")["close"]
    rs_large_small = (c300 / c1000).pct_change(60, fill_method=None)
    rs_growth_div = (ccyb / cdiv).pct_change(60, fill_method=None)
    base_dates["rs60_large_vs_small"] = base_dates["date"].map(rs_large_small)
    base_dates["rs60_growth_vs_div"] = base_dates["date"].map(rs_growth_div)

    def _classify(row) -> str:
        bw = row["bot_watch_cnt"]
        tw = row["top_watch_cnt"]
        if bw >= 4:
            return "全面底部共振"
        if tw >= 4:
            return "全面顶部共振"
        if bw >= 1 and tw >= 1:
            return "剧烈结构分化(顶底并存)"
        if bw >= 2:
            return "局部底部机会"
        if tw >= 2:
            return "局部顶部风险"
        if bw == 1:
            return "单指数底部警戒"
        if tw == 1:
            return "单指数顶部警戒"
        spread = row["rs60_large_vs_small"]
        if pd.notna(spread) and abs(spread) >= 0.12:
            return "中性·大盘占优分化" if spread > 0 else "中性·小盘占优分化"
        return "中性震荡"

    base_dates["market_regime"] = base_dates.apply(_classify, axis=1)
    return base_dates
