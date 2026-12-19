"""One-time migration script to convert hltv_matches.json into hltv_matches.db.

Leaves the original JSON file completely untouched as a backup.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import HLTV_MATCHES_DB, HLTV_MATCHES_FILE
from ingestion.match_store import MatchStore


def migrate_json_to_sqlite(
    source_json: Path = HLTV_MATCHES_FILE,
    target_db: Path = HLTV_MATCHES_DB,
    *,
    overwrite: bool = False,
) -> dict[str, float | int]:
    if not source_json.exists():
        raise FileNotFoundError(f"Source JSON not found: {source_json}")

    if target_db.exists():
        if not overwrite:
            raise FileExistsError(
                f"Target DB already exists: {target_db}. Pass --overwrite to rebuild it."
            )
        target_db.unlink()
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{target_db}{suffix}")
            sidecar.unlink(missing_ok=True)

    t0 = time.perf_counter()
    with source_json.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError("Expected top-level JSON array in source file")
    t_load = time.perf_counter() - t0

    # Deduplicate by URL, preferring successful records (matching fetch_hltv_matches.py)
    deduped: dict[str, dict] = {}
    skipped_no_url = 0
    for rec in records:
        if not isinstance(rec, dict):
            continue
        url = rec.get("url")
        if not isinstance(url, str) or not url.strip():
            skipped_no_url += 1
            continue
        if url not in deduped or "error" in deduped[url]:
            deduped[url] = rec

    t1 = time.perf_counter()
    store = MatchStore(target_db)
    store.init_schema()
    written = store.upsert_matches(deduped.values(), set_scraped_at=False)
    t_write = time.perf_counter() - t1

    verified_count = store.count()
    assert verified_count == written, f"Count mismatch: {verified_count} != {written}"

    src_mb = source_json.stat().st_size / (1024 * 1024)
    dst_mb = target_db.stat().st_size / (1024 * 1024)

    return {
        "source_records": len(records),
        "unique_written": written,
        "duplicates_collapsed": len(records) - skipped_no_url - written,
        "skipped_no_url": skipped_no_url,
        "source_mb": round(src_mb, 2),
        "target_mb": round(dst_mb, 2),
        "load_seconds": round(t_load, 3),
        "write_seconds": round(t_write, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate canonical HLTV JSON to SQLite MatchStore.")
    parser.add_argument("--source", type=Path, default=HLTV_MATCHES_FILE, help="Source hltv_matches.json path.")
    parser.add_argument("--target", type=Path, default=HLTV_MATCHES_DB, help="Target hltv_matches.db path.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite target DB if it already exists.")
    args = parser.parse_args(argv)

    stats = migrate_json_to_sqlite(args.source, args.target, overwrite=args.overwrite)
    print(f"Migrated {stats['source_records']:,} JSON records -> {stats['unique_written']:,} SQLite rows")
    print(f"Duplicates collapsed: {stats['duplicates_collapsed']:,}")
    print(f"Size: {stats['source_mb']:.2f} MB (JSON) -> {stats['target_mb']:.2f} MB (SQLite)")
    print(f"Timing: load={stats['load_seconds']:.3f}s, write={stats['write_seconds']:.3f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
