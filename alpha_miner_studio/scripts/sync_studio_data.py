from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data_hub.downloader import TOP15_SYMBOLS, sync_180d_top15_data_lake
from engine.news_intel.intel import fetch_free_live_crypto_news, seed_scheduled_macro_calendar
from engine.registry.store import StudioRegistry


def main():
    parser = argparse.ArgumentParser(description="Sync 180-day x Top-15 free data lake + 3-layer News Intel")
    parser.add_argument("--end-date", default="2026-12-13")
    parser.add_argument("--n-days", type=int, default=180)
    args = parser.parse_args()

    reg = StudioRegistry()
    n_macro = seed_scheduled_macro_calendar(reg)
    print(f"[NewsIntel] Seeded {n_macro} scheduled ex-ante macro releases.")
    news_res = fetch_free_live_crypto_news(reg)
    print(f"[NewsIntel] Live RSS/Binance fetch: {news_res}")

    mf = sync_180d_top15_data_lake(symbols=TOP15_SYMBOLS, end_date=args.end_date, n_days=args.n_days, registry=reg)
    print(f"[Done] Synced {len(mf['symbols'])} symbols ({mf['start_date']} -> {mf['end_date']})")


if __name__ == "__main__":
    main()
