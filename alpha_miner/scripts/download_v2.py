from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_engine.downloader import download_multi_source_bundle, find_latest_available_dates
from src.utils.config import load_config, resolve_path


def main():
    parser = argparse.ArgumentParser(description="Download v2 multi-source Binance Vision dataset")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--market", default="futures_um")
    parser.add_argument("--n-days", type=int, default=10)
    parser.add_argument("--dates", nargs="*", default=None)
    parser.add_argument("--connections", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = resolve_path(cfg, cfg["data"]["raw_dir"])
    exp_dir = resolve_path(cfg, cfg["data"]["experiments_dir"])
    exp_dir.mkdir(parents=True, exist_ok=True)
    cross = cfg["data"].get("cross_symbols", ["ETHUSDT", "SOLUSDT"])

    dates = (
        sorted(args.dates)
        if args.dates
        else find_latest_available_dates(args.symbol, market=args.market, data_type="trades", count=args.n_days)
    )
    print(f"Downloading {len(dates)}-day multi-source bundle for {args.symbol}: {dates}")
    manifest = download_multi_source_bundle(
        symbol=args.symbol,
        dates=dates,
        raw_dir=raw_dir,
        market=args.market,
        cross_symbols=cross,
        n_connections=args.connections,
        max_file_workers=3,
    )
    out_path = exp_dir / f"manifest_{args.symbol}_{dates[0]}_to_{dates[-1]}.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (exp_dir / "latest_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest saved: {out_path}")
    print(f"Trades downloaded: {len(manifest['trades'])}/{len(dates)}")
    print(f"Metrics available: {sum(1 for v in manifest['metrics'].values() if v.get('available'))}/{len(dates)}")
    print(f"Premium1m available: {sum(1 for v in manifest['premium_1m'].values() if v.get('available'))}/{len(dates)}")
    print(f"Funding sources: {len(manifest['funding'])}")


if __name__ == "__main__":
    main()
