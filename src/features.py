"""
Strictly causal feature engineering for the 7-index A-share Top/Bottom Monitor (V3).

Zero-lookahead guarantees:
- All rolling percentiles/means/extremes use backward-looking windows only.
- Monthly/irregular valuation snapshots are aligned via backward merge (merge_asof / ffill)
  and scaled daily using the index's own Close(t) / Close(t0) ratio (implied daily PE/PB).
- T+1 published market series (margin balance, congestion, break-net) are shifted by 1 trading day
  so day-t decisions only use data available by day-t close.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from collect import DATA_DIR, INDEX_DIR, INDICES, MARKET_DIR, SW_DIR, VAL_DIR


def _rolling_pct(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Strictly causal rolling percentile rank in [0, 1]."""
    arr = s.to_numpy(dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        v = arr[i]
        if np.isnan(v):
            continue
        start = max(0, i - window + 1)
        win = arr[start : i + 1]
        valid = win[~np.isnan(win)]
        if len(valid) < min_periods:
            continue
        # Rank of current value within causal window (inclusive)
        less = np.sum(valid < v)
        eq = np.sum(valid == v)
        out[i] = (less + 0.5 * (eq - 1)) / max(1, len(valid) - 1) if len(valid) > 1 else 0.5
    return pd.Series(out, index=s.index)


def load_sw_breadth(cutoff_date: str | None = None) -> pd.DataFrame:
    """Build daily market breadth from 31 Shenwan Level-1 industry histories."""
    files = sorted(SW_DIR.glob("801*.csv"))
    if not files:
        raise FileNotFoundError(f"No Shenwan industry CSVs found in {SW_DIR}")

    close_map: Dict[str, pd.Series] = {}
    for p in files:
        df = pd.read_csv(p, usecols=["日期", "收盘"])
        df["日期"] = pd.to_datetime(df["日期"])
        if cutoff_date is not None:
            df = df[df["日期"] <= pd.Timestamp(cutoff_date)]
        df = df.dropna(subset=["收盘"]).drop_duplicates(subset=["日期"]).sort_values("日期")
        close_map[p.stem] = df.set_index("日期")["收盘"].astype(float)

    panel = pd.DataFrame(close_map).sort_index()
    # Keep trading dates where at least 15 industries have valid prices
    panel = panel[panel.notna().sum(axis=1) >= 15]

    ma20 = panel.rolling(20, min_periods=20).mean()
    ma60 = panel.rolling(60, min_periods=60).mean()
    ma120 = panel.rolling(120, min_periods=120).mean()
    ma250 = panel.rolling(250, min_periods=200).mean()

    high60 = panel.rolling(60, min_periods=40).max()
    low60 = panel.rolling(60, min_periods=40).min()
    high250 = panel.rolling(250, min_periods=180).max()

    ret1 = panel.pct_change(fill_method=None)

    def _ratio(cond: pd.DataFrame, denom: pd.DataFrame) -> pd.Series:
        valid = denom.notna() & panel.notna()
        cnt = valid.sum(axis=1).replace(0, np.nan)
        return (cond & valid).sum(axis=1) / cnt

    dd250 = panel / high250 - 1.0

    breadth = pd.DataFrame(index=panel.index)
    breadth["sw_count"] = panel.notna().sum(axis=1)
    breadth["breadth_ma20"] = _ratio(panel > ma20, ma20)
    breadth["breadth_ma60"] = _ratio(panel > ma60, ma60)
    breadth["breadth_ma120"] = _ratio(panel > ma120, ma120)
    breadth["breadth_ma250"] = _ratio(panel > ma250, ma250)
    breadth["ind_nh60_ratio"] = _ratio(panel >= high60 * 0.995, high60)
    breadth["ind_nl60_ratio"] = _ratio(panel <= low60 * 1.005, low60)
    breadth["ind_dd250_med"] = dd250.median(axis=1)
    breadth["ind_dd250_deep30"] = _ratio(dd250 <= -0.30, high250)

    # Industry Advance-Decline Line & 20-day breadth thrust / divergence
    adv = (ret1 > 0).sum(axis=1)
    dec = (ret1 < 0).sum(axis=1)
    tot = (adv + dec).replace(0, np.nan)
    breadth["ind_ad_net"] = (adv - dec) / tot
    breadth["ind_adl"] = breadth["ind_ad_net"].fillna(0.0).cumsum()
    breadth["breadth_ma60_peak60"] = breadth["breadth_ma60"].rolling(60, min_periods=20).max()
    breadth["breadth_ma60_drop"] = breadth["breadth_ma60_peak60"] - breadth["breadth_ma60"]
    breadth["breadth_ma20_low20"] = breadth["breadth_ma20"].rolling(20, min_periods=10).min()
    breadth["breadth_ma20_thrust"] = breadth["breadth_ma20"] - breadth["breadth_ma20_low20"]
    breadth.index.name = "date"
    return breadth.reset_index()


def load_market_factors(cutoff_date: str | None = None) -> pd.DataFrame:
    """Load shared market-wide Layer 2 factors aligned to 000985 trading calendar (strictly causal)."""
    cal_df = pd.read_csv(INDEX_DIR / "000985.csv", usecols=["date", "close", "amount"])
    cal_df["date"] = pd.to_datetime(cal_df["date"])
    if cutoff_date is not None:
        cal_df = cal_df[cal_df["date"] <= pd.Timestamp(cutoff_date)]
    cal_df = cal_df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    base = cal_df[["date"]].copy()
    base["mkt_amount_yi"] = cal_df["amount"].astype(float) / 1e8

    # 1. 10Y China Treasury Yield (daily, available by evening)
    by = pd.read_csv(MARKET_DIR / "bond_yield.csv", usecols=["日期", "中国国债收益率10年"])
    by["date"] = pd.to_datetime(by["日期"])
    by["cn10y"] = pd.to_numeric(by["中国国债收益率10年"], errors="coerce") / 100.0
    by = by[["date", "cn10y"]].dropna().sort_values("date").drop_duplicates("date")
    if cutoff_date is not None:
        by = by[by["date"] <= pd.Timestamp(cutoff_date)]
    base = pd.merge_asof(base, by, on="date", direction="backward")

    # 2. Legu CSI 300 daily ERP (for exact V2 fidelity and cross-check)
    ebs = pd.read_csv(MARKET_DIR / "ebs_hs300.csv", usecols=["日期", "股债利差"])
    ebs["date"] = pd.to_datetime(ebs["日期"])
    ebs["ebs_hs300"] = pd.to_numeric(ebs["股债利差"], errors="coerce")
    ebs = ebs[["date", "ebs_hs300"]].dropna().sort_values("date").drop_duplicates("date")
    if cutoff_date is not None:
        ebs = ebs[ebs["date"] <= pd.Timestamp(cutoff_date)]
    base = pd.merge_asof(base, ebs, on="date", direction="backward")

    # 3. Congestion (Legu top-5% turnover crowding, shift 1d for strict publication lag)
    cg = pd.read_csv(MARKET_DIR / "congestion.csv", usecols=["date", "congestion"])
    cg["date"] = pd.to_datetime(cg["date"])
    cg["congestion_raw"] = pd.to_numeric(cg["congestion"], errors="coerce")
    cg = cg[["date", "congestion_raw"]].dropna().sort_values("date").drop_duplicates("date")
    if cutoff_date is not None:
        cg = cg[cg["date"] <= pd.Timestamp(cutoff_date)]
    base = pd.merge_asof(base, cg, on="date", direction="backward")
    # Lag by 1 trading day so today's close never relies on late-night Legu updates
    base["congestion"] = base["congestion_raw"].shift(1)
    base["congestion_ma5"] = base["congestion"].rolling(5, min_periods=3).mean()
    base["congestion_pct_750"] = _rolling_pct(base["congestion_ma5"], 750, 120)

    # 4. Break-net ratio (All-A, shift 1d for strict publication lag)
    bn = pd.read_csv(MARKET_DIR / "below_net_all.csv", usecols=["date", "below_net_asset_ratio"])
    bn["date"] = pd.to_datetime(bn["date"])
    bn["below_net_raw"] = pd.to_numeric(bn["below_net_asset_ratio"], errors="coerce")
    bn = bn[["date", "below_net_raw"]].dropna().sort_values("date").drop_duplicates("date")
    if cutoff_date is not None:
        bn = bn[bn["date"] <= pd.Timestamp(cutoff_date)]
    base = pd.merge_asof(base, bn, on="date", direction="backward")
    base["below_net_ratio"] = base["below_net_raw"].shift(1)
    base["below_net_pct_750"] = _rolling_pct(base["below_net_ratio"], 750, 120)

    # 5. Margin leverage (EastMoney datacenter, published T+1 morning -> shift 1 trading day)
    mg = pd.read_csv(
        MARKET_DIR / "margin_account.csv",
        usecols=["日期", "融资余额", "融资买入额", "平均维持担保比例"],
    )
    mg["date"] = pd.to_datetime(mg["日期"])
    mg["margin_bal_raw"] = pd.to_numeric(mg["融资余额"], errors="coerce")
    mg["margin_buy_raw"] = pd.to_numeric(mg["融资买入额"], errors="coerce")
    mg["maint_ratio_raw"] = pd.to_numeric(mg["平均维持担保比例"], errors="coerce")
    mg = mg[["date", "margin_bal_raw", "margin_buy_raw", "maint_ratio_raw"]].dropna(subset=["margin_bal_raw"])
    mg = mg.sort_values("date").drop_duplicates("date")
    if cutoff_date is not None:
        mg = mg[mg["date"] <= pd.Timestamp(cutoff_date)]
    base = pd.merge_asof(base, mg, on="date", direction="backward")
    # Strict T-1 lag for margin data
    base["margin_bal"] = base["margin_bal_raw"].shift(1)
    base["margin_buy"] = base["margin_buy_raw"].shift(1)
    base["maint_ratio"] = base["maint_ratio_raw"].shift(1)

    base["margin_roc_20"] = base["margin_bal"].pct_change(20, fill_method=None)
    base["margin_roc_60"] = base["margin_bal"].pct_change(60, fill_method=None)
    base["margin_roc_20_peak40"] = base["margin_roc_20"].rolling(40, min_periods=20).max()
    base["margin_high_250"] = base["margin_bal"].rolling(250, min_periods=120).max()
    base["margin_dd_250"] = base["margin_bal"] / base["margin_high_250"] - 1.0
    base["margin_pct_750"] = _rolling_pct(base["margin_bal"], 750, 120)

    # Margin buy share of total A-share market turnover (using T-1 market amount to match T-1 margin_buy)
    mkt_amt_prev = base["mkt_amount_yi"].shift(1).replace(0, np.nan)
    base["margin_buy_share"] = (base["margin_buy"] / mkt_amt_prev).clip(0, 0.35)
    base["margin_buy_share_ma5"] = base["margin_buy_share"].rolling(5, min_periods=3).mean()
    base["margin_buy_share_pct_750"] = _rolling_pct(base["margin_buy_share_ma5"], 750, 120)
    base["maint_ratio_pct_750"] = _rolling_pct(base["maint_ratio"], 750, 120)

    # 6. Merge 31 Shenwan Level-1 industry breadth (same-day close, strictly causal)
    breadth = load_sw_breadth(cutoff_date=cutoff_date)
    base = pd.merge(base, breadth, on="date", how="left")

    return base


def _attach_implied_valuation(
    idx_df: pd.DataFrame,
    val_type: str,
    cutoff_date: str | None = None,
) -> pd.DataFrame:
    """
    Attach strictly causal daily PE, PB, and ERP to an index DataFrame.

    For monthly valuation series, we compute implied daily PE:
        EPS_known(t0) = Close(t0) / PE(t0)
        PE_daily(t)   = Close(t) / EPS_known(t0)
    so intra-month price drops immediately reflect cheaper valuation with ZERO lookahead.
    """
    df = idx_df.copy()

    def _load_val(path: Path, date_col: str, val_col: str, out_col: str) -> pd.DataFrame:
        v = pd.read_csv(path, usecols=[date_col, val_col])
        v["date"] = pd.to_datetime(v[date_col])
        v[out_col] = pd.to_numeric(v[val_col], errors="coerce")
        v = v[["date", out_col]].dropna().sort_values("date").drop_duplicates("date")
        if cutoff_date is not None:
            v = v[v["date"] <= pd.Timestamp(cutoff_date)]
        return v

    def _daily_implied(base: pd.DataFrame, snap: pd.DataFrame, col: str) -> pd.Series:
        # Align snapshot date to index close on or before snapshot date, then ffill
        snap_m = pd.merge_asof(
            snap.sort_values("date"),
            base[["date", "close"]].sort_values("date"),
            on="date",
            direction="backward",
        ).dropna(subset=["close", col])
        snap_m = snap_m[snap_m[col] > 0]
        snap_m["_eps_like"] = snap_m["close"] / snap_m[col]
        merged = pd.merge_asof(
            base[["date", "close"]].sort_values("date"),
            snap_m[["date", "_eps_like"]].sort_values("date"),
            on="date",
            direction="backward",
        )
        return (merged["close"] / merged["_eps_like"]).set_axis(base.index)

    if val_type == "hs300_ebs":
        # Direct daily ERP from Legu for 100% V2 fidelity; also attach implied PE & PB
        df["erp"] = df["ebs_hs300"]
        pe_snap = _load_val(VAL_DIR / "pe_hs300.csv", "日期", "滚动市盈率", "pe")
        pb_snap = _load_val(VAL_DIR / "pb_hs300.csv", "日期", "市净率", "pb")
        df["pe_daily"] = _daily_implied(df, pe_snap, "pe")
        df["pb_daily"] = _daily_implied(df, pb_snap, "pb")
        # Fallback if ebs_hs300 has any missing day
        erp_calc = (1.0 / df["pe_daily"]) - df["cn10y"]
        df["erp"] = df["erp"].fillna(erp_calc)

    elif val_type == "all_a_ttm":
        pe_snap = _load_val(VAL_DIR / "all_a_pe.csv", "date", "middlePETTM", "pe")
        pb_snap = _load_val(VAL_DIR / "all_a_pb.csv", "date", "middlePB", "pb")
        df["pe_daily"] = _daily_implied(df, pe_snap, "pe")
        df["pb_daily"] = _daily_implied(df, pb_snap, "pb")
        df["erp"] = (1.0 / df["pe_daily"]) - df["cn10y"]

    elif val_type == "lg_index_zz500":
        pe_snap = _load_val(VAL_DIR / "pe_zz500.csv", "日期", "滚动市盈率", "pe")
        pb_snap = _load_val(VAL_DIR / "pb_zz500.csv", "日期", "市净率", "pb")
        df["pe_daily"] = _daily_implied(df, pe_snap, "pe")
        df["pb_daily"] = _daily_implied(df, pb_snap, "pb")
        df["erp"] = (1.0 / df["pe_daily"]) - df["cn10y"]

    elif val_type == "lg_index_zz1000":
        pe_snap = _load_val(VAL_DIR / "pe_zz1000.csv", "日期", "滚动市盈率", "pe")
        pb_snap = _load_val(VAL_DIR / "pb_zz1000.csv", "日期", "市净率", "pb")
        df["pe_daily"] = _daily_implied(df, pe_snap, "pe")
        df["pb_daily"] = _daily_implied(df, pb_snap, "pb")
        df["erp"] = (1.0 / df["pe_daily"]) - df["cn10y"]

    elif val_type == "lg_market_cyb":
        pe_snap = _load_val(VAL_DIR / "pe_cyb.csv", "日期", "平均市盈率", "pe")
        df["pe_daily"] = _daily_implied(df, pe_snap, "pe")
        df["pb_daily"] = np.nan
        df["erp"] = (1.0 / df["pe_daily"]) - df["cn10y"]

    elif val_type == "lg_market_kcb":
        # Already daily from 2019-07-22; lag 1d for publication safety
        pe_d = _load_val(VAL_DIR / "pe_kcb.csv", "日期", "市盈率", "pe")
        pe_d = pe_d[pe_d["pe"] > 0]
        m = pd.merge_asof(df[["date"]], pe_d, on="date", direction="backward")
        df["pe_daily"] = m["pe"].shift(1).fillna(m["pe"]).to_numpy()
        df["pb_daily"] = np.nan
        df["erp"] = (1.0 / df["pe_daily"]) - df["cn10y"]

    elif val_type == "lg_index_dividend":
        # SSE Dividend valuation scaled by CSI Dividend 000922 daily price ratio
        pe_snap = _load_val(VAL_DIR / "pe_sh_div.csv", "日期", "滚动市盈率", "pe")
        pb_snap = _load_val(VAL_DIR / "pb_sh_div.csv", "日期", "市净率", "pb")
        df["pe_daily"] = _daily_implied(df, pe_snap, "pe")
        df["pb_daily"] = _daily_implied(df, pb_snap, "pb")
        df["erp"] = (1.0 / df["pe_daily"]) - df["cn10y"]

    else:
        raise ValueError(f"Unknown val_type: {val_type}")

    return df


def build_index_features(
    meta: Dict[str, str],
    market_df: pd.DataFrame,
    cutoff_date: str | None = None,
) -> pd.DataFrame:
    """Build complete strictly causal daily feature table for one target index."""
    code = meta["code"]
    raw = pd.read_csv(INDEX_DIR / f"{code}.csv")
    raw["date"] = pd.to_datetime(raw["date"])
    if cutoff_date is not None:
        raw = raw[raw["date"] <= pd.Timestamp(cutoff_date)]
    raw = raw.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    for c in ("open", "close", "high", "low", "volume", "turnover", "amount"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    df = pd.merge(raw, market_df, on="date", how="left")
    df = _attach_implied_valuation(df, meta["val_type"], cutoff_date=cutoff_date)

    # --- Layer 1: Valuation percentiles & price cycle extremes ---
    # Use min_periods=240 for 750d and min_periods=360 for 1250d so newer indices (科创50) work cleanly
    df["erp_pct_750"] = _rolling_pct(df["erp"], 750, 240)
    df["erp_pct_1250"] = _rolling_pct(df["erp"], 1250, 360)
    # Blend medium (3Y) + long (5Y) ERP percentile when 5Y is available, else fall back to 3Y
    df["erp_pct_blend"] = np.where(
        df["erp_pct_1250"].notna(),
        0.5 * df["erp_pct_750"] + 0.5 * df["erp_pct_1250"],
        df["erp_pct_750"],
    )
    df["pb_pct_750"] = _rolling_pct(df["pb_daily"], 750, 240)

    # Price returns, rolling highs/lows, drawdown/rally
    df["ret1"] = df["close"].pct_change(fill_method=None)
    df["ret20"] = df["close"].pct_change(20, fill_method=None)
    df["ret60"] = df["close"].pct_change(60, fill_method=None)

    df["high_500"] = df["close"].rolling(500, min_periods=250).max()
    df["low_500"] = df["close"].rolling(500, min_periods=250).min()
    df["high_250"] = df["close"].rolling(250, min_periods=180).max()
    df["low_250"] = df["close"].rolling(250, min_periods=180).min()
    df["high_60"] = df["close"].rolling(60, min_periods=40).max()
    df["low_60"] = df["close"].rolling(60, min_periods=40).min()

    df["dd_500"] = df["close"] / df["high_500"] - 1.0
    df["rally_500"] = df["close"] / df["low_500"] - 1.0
    df["dist_low_250"] = df["close"] / df["low_250"] - 1.0
    df["dist_high_250"] = df["close"] / df["high_250"] - 1.0

    # --- Volatility & ATR (for Layer 1 scaling and Layer 3 adaptive confirmation) ---
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr20"] = tr.rolling(20, min_periods=14).mean()
    df["natr20"] = df["atr20"] / df["close"]
    df["vol20"] = df["ret1"].rolling(20, min_periods=14).std() * np.sqrt(252.0)
    df["vol250"] = df["ret1"].rolling(250, min_periods=120).std() * np.sqrt(252.0)
    df["vol20_pct_250"] = _rolling_pct(df["vol20"], 250, 60)

    # --- Moving averages & Volume pulse (Layer 2 & Layer 3) ---
    df["ma20"] = df["close"].rolling(20, min_periods=20).mean()
    df["ma60"] = df["close"].rolling(60, min_periods=60).mean()
    df["ma120"] = df["close"].rolling(120, min_periods=120).mean()
    df["ma20_slope5"] = df["ma20"] / df["ma20"].shift(5) - 1.0
    df["ma60_slope10"] = df["ma60"] / df["ma60"].shift(10) - 1.0

    amt = df["amount"].replace(0, np.nan)
    df["amt_ma5"] = amt.rolling(5, min_periods=3).mean()
    df["amt_ma20"] = amt.rolling(20, min_periods=10).mean()
    df["amt_ma120"] = amt.rolling(120, min_periods=60).mean()
    df["amt_ratio_120"] = df["amt_ma5"] / df["amt_ma120"]
    df["amt_ratio_20"] = df["amt_ma5"] / df["amt_ma20"]

    # Momentum deceleration (for top stagnation detection)
    df["ret20_peak40"] = df["ret20"].rolling(40, min_periods=20).max()
    df["ret20_fade"] = df["ret20_peak40"] - df["ret20"]

    # Metadata columns
    df["code"] = code
    df["name"] = meta["name"]
    df["style"] = meta["style"]
    return df


def build_all_index_features(cutoff_date: str | None = None) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Build market factors + causal feature tables for all 7 indices."""
    market_df = load_market_factors(cutoff_date=cutoff_date)
    panel: Dict[str, pd.DataFrame] = {}
    for meta in INDICES:
        panel[meta["code"]] = build_index_features(meta, market_df, cutoff_date=cutoff_date)
    return market_df, panel
