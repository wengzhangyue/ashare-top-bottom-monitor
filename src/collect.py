"""
Data collection and local caching module for A-share Index Top/Bottom Monitor (V3).

Uses verified AKShare interfaces (Tencent, Legulegu, EastMoney Datacenter, Shenwan Research)
and saves everything under ./data/ so backtests and dashboards run offline without rate-limiting.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List

import akshare as ak
import pandas as pd

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
INDEX_DIR = DATA_DIR / "indices"
VAL_DIR = DATA_DIR / "valuation"
SW_DIR = DATA_DIR / "sw_industries"
MARKET_DIR = DATA_DIR / "market"

for _d in (DATA_DIR, INDEX_DIR, VAL_DIR, SW_DIR, MARKET_DIR):
    _d.mkdir(parents=True, exist_ok=True)

START_DATE = "20050101"
END_DATE = "20261231"

# Target 7 broad & style indices
INDICES: List[Dict[str, str]] = [
    {
        "code": "000985",
        "tx_symbol": "sh000985",
        "name": "中证全指",
        "style": "全市场基准",
        "val_type": "all_a_ttm",
        "launch_date": "2011-08-02",
    },
    {
        "code": "000300",
        "tx_symbol": "sh000300",
        "name": "沪深300",
        "style": "大盘核心",
        "val_type": "hs300_ebs",
        "launch_date": "2005-04-08",
    },
    {
        "code": "000905",
        "tx_symbol": "sh000905",
        "name": "中证500",
        "style": "中盘均衡",
        "val_type": "lg_index_zz500",
        "launch_date": "2007-01-15",
    },
    {
        "code": "000852",
        "tx_symbol": "sh000852",
        "name": "中证1000",
        "style": "小盘成长",
        "val_type": "lg_index_zz1000",
        "launch_date": "2014-10-17",
    },
    {
        "code": "399006",
        "tx_symbol": "sz399006",
        "name": "创业板指",
        "style": "大盘成长",
        "val_type": "lg_market_cyb",
        "launch_date": "2010-06-01",
    },
    {
        "code": "000688",
        "tx_symbol": "sh000688",
        "name": "科创50",
        "style": "硬科技",
        "val_type": "lg_market_kcb",
        "launch_date": "2020-07-23",
    },
    {
        "code": "000922",
        "tx_symbol": "sh000922",
        "name": "中证红利",
        "style": "红利价值",
        "val_type": "lg_index_dividend",
        "launch_date": "2008-05-26",
    },
]


def _save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _retry(fn, label: str, tries: int = 3, sleep_sec: float = 1.5):
    last_err = None
    for i in range(1, tries + 1):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            print(f"  [retry {i}/{tries}] {label}: {type(exc).__name__}: {exc}")
            time.sleep(sleep_sec * i)
    raise RuntimeError(f"Failed {label} after {tries} tries: {last_err}")


def fetch_indices(force: bool = False) -> None:
    print("[1/4] Fetching 7 target index daily OHLCV (Tencent Finance)...")
    for item in INDICES:
        out = INDEX_DIR / f"{item['code']}.csv"
        if out.exists() and not force:
            print(f"  cached: {item['code']} {item['name']}")
            continue
        df = _retry(
            lambda s=item["tx_symbol"]: ak.index_zh_daily_tx(
                symbol=s, start_date=START_DATE, end_date=END_DATE
            ),
            label=f"tx {item['tx_symbol']}",
        )
        df = df.rename(columns={"date": "date"})
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
        _save_csv(df, out)
        print(f"  saved : {item['code']} {item['name']} ({len(df)} rows, {df['date'].iloc[0]} -> {df['date'].iloc[-1]})")
        time.sleep(0.3)


def fetch_market_and_valuation(force: bool = False) -> None:
    print("[2/4] Fetching valuation, yield, crowding, break-net, and margin data...")
    tasks = [
        (MARKET_DIR / "ebs_hs300.csv", "stock_ebs_lg", lambda: ak.stock_ebs_lg()),
        (MARKET_DIR / "congestion.csv", "stock_a_congestion_lg", lambda: ak.stock_a_congestion_lg()),
        (
            MARKET_DIR / "below_net_all.csv",
            "below_net_all",
            lambda: ak.stock_a_below_net_asset_statistics(symbol="全部A股"),
        ),
        (
            MARKET_DIR / "below_net_hs300.csv",
            "below_net_hs300",
            lambda: ak.stock_a_below_net_asset_statistics(symbol="沪深300"),
        ),
        (
            MARKET_DIR / "bond_yield.csv",
            "bond_zh_us_yield_em",
            lambda: ak.bond_zh_us_yield_em(start_date=START_DATE),
        ),
        (
            MARKET_DIR / "margin_account.csv",
            "stock_margin_account_info",
            lambda: ak.stock_margin_account_info(),
        ),
        (MARKET_DIR / "gxl_sh.csv", "gxl_sh", lambda: ak.stock_a_gxl_lg(symbol="上证A股")),
        (MARKET_DIR / "gxl_cyb.csv", "gxl_cyb", lambda: ak.stock_a_gxl_lg(symbol="创业板")),
        (VAL_DIR / "all_a_pe.csv", "stock_a_ttm_lyr", lambda: ak.stock_a_ttm_lyr()),
        (VAL_DIR / "all_a_pb.csv", "stock_a_all_pb", lambda: ak.stock_a_all_pb()),
        (VAL_DIR / "pe_hs300.csv", "pe_hs300", lambda: ak.stock_index_pe_lg(symbol="沪深300")),
        (VAL_DIR / "pb_hs300.csv", "pb_hs300", lambda: ak.stock_index_pb_lg(symbol="沪深300")),
        (VAL_DIR / "pe_zz500.csv", "pe_zz500", lambda: ak.stock_index_pe_lg(symbol="中证500")),
        (VAL_DIR / "pb_zz500.csv", "pb_zz500", lambda: ak.stock_index_pb_lg(symbol="中证500")),
        (VAL_DIR / "pe_zz1000.csv", "pe_zz1000", lambda: ak.stock_index_pe_lg(symbol="中证1000")),
        (VAL_DIR / "pb_zz1000.csv", "pb_zz1000", lambda: ak.stock_index_pb_lg(symbol="中证1000")),
        (VAL_DIR / "pe_sh_div.csv", "pe_sh_div", lambda: ak.stock_index_pe_lg(symbol="上证红利")),
        (VAL_DIR / "pb_sh_div.csv", "pb_sh_div", lambda: ak.stock_index_pb_lg(symbol="上证红利")),
        (VAL_DIR / "pe_cyb.csv", "pe_cyb", lambda: ak.stock_market_pe_lg(symbol="创业板")),
        (VAL_DIR / "pe_kcb.csv", "pe_kcb", lambda: ak.stock_market_pe_lg(symbol="科创版")),
    ]

    for path, label, fn in tasks:
        if path.exists() and not force:
            print(f"  cached: {label}")
            continue
        df = _retry(fn, label=label)
        _save_csv(df, path)
        print(f"  saved : {label:22s} ({len(df)} rows)")
        time.sleep(0.25)


def fetch_sw_industries(force: bool = False) -> None:
    print("[3/4] Fetching 31 Shenwan Level-1 industry daily histories (market breadth)...")
    meta_path = SW_DIR / "_sw1_meta.csv"
    if meta_path.exists() and not force:
        meta = pd.read_csv(meta_path, dtype=str)
    else:
        meta = _retry(lambda: ak.index_spot_sw(symbol="一级行业"), label="index_spot_sw_1")
        _save_csv(meta, meta_path)

    codes = meta["指数代码"].astype(str).tolist()
    names = meta["指数名称"].astype(str).tolist()
    print(f"  Found {len(codes)} Shenwan Level-1 industries.")

    ok_count = 0
    for code, name in zip(codes, names):
        out = SW_DIR / f"{code}.csv"
        if out.exists() and not force:
            ok_count += 1
            continue
        try:
            df = _retry(
                lambda c=code: ak.index_hist_sw(symbol=c, period="day"),
                label=f"sw {code} {name}",
                tries=3,
                sleep_sec=1.0,
            )
            df["日期"] = pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d")
            df = df.sort_values("日期").drop_duplicates(subset=["日期"]).reset_index(drop=True)
            _save_csv(df, out)
            ok_count += 1
            if ok_count % 8 == 0 or ok_count == len(codes):
                print(f"  progress: {ok_count}/{len(codes)} ({code} {name}, {len(df)} rows)")
            time.sleep(0.2)
        except Exception as exc:
            print(f"  WARN failed {code} {name}: {exc}")


def write_manifest() -> None:
    print("[4/4] Writing data manifest...")
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "akshare_version": ak.__version__,
        "indices": INDICES,
        "sw_industry_files": sorted(p.name for p in SW_DIR.glob("801*.csv")),
        "market_files": sorted(p.name for p in MARKET_DIR.glob("*.csv")),
        "valuation_files": sorted(p.name for p in VAL_DIR.glob("*.csv")),
    }
    (DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  Manifest saved -> {DATA_DIR / 'manifest.json'}")


def collect_all(force: bool = False) -> None:
    fetch_indices(force=force)
    fetch_market_and_valuation(force=force)
    fetch_sw_industries(force=force)
    write_manifest()


if __name__ == "__main__":
    collect_all(force=False)
