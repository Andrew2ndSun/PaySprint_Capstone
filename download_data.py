"""Fetch a complete Yahoo Finance snapshot for a fresh project checkout.

The original frozen snapshot is required for exact reproduction of the report.
This downloader creates a new snapshot and refuses to replace existing CSVs.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from paysprint.trading.engine import validate_bars

ROOT = Path(__file__).resolve().parent
SYMBOLS = ("AAPL", "CAT", "DUK", "JNJ", "JPM", "MSFT", "PG", "SPY", "UNP", "WMT", "XOM")
MANIFEST = {symbol: f"{index:04d}.csv" for index, symbol in enumerate(SYMBOLS)}
START = "2013-11-27"
END = "2026-09-30"  # Yahoo's end date is exclusive.
LAST_SESSION = "2026-09-29"
COLUMNS = ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits", "Repaired?"]


def check_destination(destination):
    """Allow a fresh clone's manifest, but preserve every existing snapshot."""
    if not destination.exists():
        return
    if not destination.is_dir():
        raise ValueError(f"Output path is not a directory: {destination}")
    entries = list(destination.iterdir())
    if any(path.name != "manifest.json" for path in entries):
        raise ValueError(
            f"Output directory already contains files: {destination}. "
            "Use --output-dir with a new empty directory."
        )
    manifest = destination / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != MANIFEST:
        raise ValueError("The existing manifest differs from this project's stock list.")


def download_snapshot(destination):
    """Stage all validated files, then publish the complete directory."""
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.parent / f".{destination.name}-download.lock"
    # Exclusive creation prevents two downloaders from publishing to one folder.
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        check_destination(destination)
        with tempfile.TemporaryDirectory(
            prefix=f".{destination.name}-download-", dir=destination.parent
        ) as temporary:
            staging = Path(temporary)
            data_dir = staging / "data"
            data_dir.mkdir()
            frames = {}
            for symbol, filename in MANIFEST.items():
                print(f"Downloading {symbol}", flush=True)
                frame = yf.Ticker(symbol).history(
                    start=START, end=END, interval="1d",
                    auto_adjust=True, repair=True, actions=True,
                    keepna=True, timeout=30,
                )
                if frame.empty:
                    raise ValueError(f"{symbol}: provider returned no records.")
                frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
                frame.index.name = "Date"
                if "Repaired?" not in frame:
                    frame["Repaired?"] = False
                frame = frame.loc[:, COLUMNS]
                validate_bars(frame)
                if frame.isna().any().any():
                    raise ValueError(f"{symbol}: provider returned missing values.")
                numeric = frame.drop(columns="Repaired?").to_numpy(dtype=float)
                if not np.isfinite(numeric).all() or (frame["Volume"] < 0).any():
                    raise ValueError(f"{symbol}: provider returned invalid numeric values.")
                if str(frame.index[0].date()) != START or str(frame.index[-1].date()) != LAST_SESSION:
                    raise ValueError(f"{symbol}: provider did not return the full requested date range.")
                frames[symbol] = frame
                frame.to_csv(data_dir / filename, date_format="%Y-%m-%d")

            calendar = frames["SPY"].index
            for symbol, frame in frames.items():
                if not frame.index.equals(calendar):
                    raise ValueError(f"{symbol}: session dates differ from the SPY calendar.")
            (data_dir / "manifest.json").write_text(
                json.dumps(MANIFEST, indent=2) + "\n", encoding="utf-8"
            )
            # Recheck after network activity in case another program wrote files.
            check_destination(destination)
            previous = staging / "previous"
            if destination.exists():
                destination.replace(previous)
            try:
                data_dir.replace(destination)
            except OSError:
                if previous.exists():
                    previous.replace(destination)
                raise
    finally:
        lock.unlink()
    print(f"Saved {len(MANIFEST)} symbols to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "inputs",
        help="An empty directory, or the manifest-only inputs folder in a fresh clone.",
    )
    args = parser.parse_args()
    try:
        download_snapshot(args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Download failed: {error}\n")


if __name__ == "__main__":
    main()
