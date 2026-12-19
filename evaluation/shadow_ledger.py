"""
Shadow Ledger - SQLite-backed model calibration and odds tracking system.

Four tables:
  - model_versions: Registry of every training run (features, hyperparams, weights)
  - matches:        One row per unique match (metadata + result)
  - snapshots:      One row per prediction run x match (model_prob, canonical odds, edge)
  - snapshot_bookmaker_odds: Raw bookmaker odds rows attached to each snapshot

Usage:
    python -m evaluation.shadow_ledger refresh   # Resolve pending bets via HLTV
    python -m evaluation.shadow_ledger report    # Show calibration analysis
    python -m evaluation.shadow_ledger list      # Show all shadow bets
    python -m evaluation.shadow_ledger versions  # Show model version history
"""

import os
import sys
import sqlite3
import hashlib
import shutil
import json
import argparse
import logging
import math
import re
import webbrowser
import pandas as pd
from scipy.stats import binomtest, ttest_1samp
from datetime import datetime
from html import escape
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATA_DIR, HLTV_MATCHES_DB, HLTV_MATCHES_FILE
from ingestion.hltv_client import HLTVClient
from ingestion.match_store import MatchStore, is_sqlite_path, load_canonical_matches, resolve_canonical_path
from processing.clean import (
    get_nonstandard_roster_exclusion_reason,
    get_roster_status_flags,
    normalize_format,
    normalize_player_name,
)

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

DB_PATH = DATA_DIR / "shadow_ledger.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_versions (
    version_id      TEXT PRIMARY KEY,
    trained_at       TEXT NOT NULL,
    best_val_loss    REAL,
    epochs_run       INTEGER,
    num_features     INTEGER,
    features_json    TEXT,
    hyperparams_json TEXT,
    data_stats_json  TEXT,
    architecture_hash TEXT,
    weights_path     TEXT,
    scaler_path      TEXT,
    test_brier_score REAL,
    test_log_loss    REAL,
    is_active        INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS model_version_evaluations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id      TEXT NOT NULL REFERENCES model_versions(version_id) ON DELETE CASCADE,
    eval_name       TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    rows            INTEGER,
    matches         INTEGER,
    start_date      TEXT,
    end_date        TEXT,
    brier_score     REAL,
    log_loss        REAL,
    accuracy        REAL,
    roc_auc         REAL,
    ece             REAL,
    label_mean      REAL,
    prediction_mean REAL,
    team_a_rank_favoured_rate REAL,
    rank_favourite_win_rate   REAL,
    symmetry_error_mean       REAL,
    symmetry_error_p95        REAL,
    details_json    TEXT,
    UNIQUE(version_id, eval_name)
);

CREATE TABLE IF NOT EXISTS matches (
    match_url   TEXT PRIMARY KEY,
    team_a      TEXT NOT NULL,
    team_b      TEXT NOT NULL,
    format      TEXT,
    match_date  TEXT,
    match_time  TEXT,
    first_seen  TEXT NOT NULL,
    result      TEXT DEFAULT 'Pending'
);

CREATE TABLE IF NOT EXISTS snapshots (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    match_url       TEXT NOT NULL REFERENCES matches(match_url),
    version_id      TEXT REFERENCES model_versions(version_id),
    timestamp       TEXT NOT NULL,
    model_prob_a    REAL,
    odds_a          REAL,
    odds_b          REAL,
    implied_prob_a  REAL,
    implied_prob_b  REAL,
    edge_a          REAL,
    edge_b          REAL,
    best_bet        TEXT,
    best_edge       REAL,
    valid_for_eval  INTEGER DEFAULT 1,
    odds_source     TEXT,
    odds_book_count INTEGER DEFAULT 0,
    odds_summary_json TEXT,
    analytics_summary_json TEXT,
    eval_exclusion_reason TEXT,
    forfeit_prob REAL,
    forfeit_model_metadata_json TEXT,
    polymarket_fair_prob_a REAL,
    polymarket_fair_prob_b REAL
);

CREATE TABLE IF NOT EXISTS snapshot_bookmaker_odds (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id     INTEGER NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    match_url       TEXT NOT NULL REFERENCES matches(match_url),
    timestamp       TEXT NOT NULL,
    bookmaker       TEXT,
    market          TEXT DEFAULT 'moneyline',
    team_a          TEXT,
    team_b          TEXT,
    odds_a          REAL,
    odds_b          REAL,
    implied_prob_a  REAL,
    implied_prob_b  REAL,
    overround       REAL,
    source_url      TEXT,
    raw_json        TEXT
);

CREATE INDEX IF NOT EXISTS idx_snapshot_bookmaker_odds_snapshot
ON snapshot_bookmaker_odds(snapshot_id);

CREATE INDEX IF NOT EXISTS idx_model_version_evaluations_version
ON model_version_evaluations(version_id);
"""


def get_db():
    """Returns a connection to the shadow ledger database, creating tables if needed."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    
    # Simple migration block for existing DBs
    _add_missing_columns(
        conn,
        "model_versions",
        [
            ("test_brier_score", "REAL"),
            ("test_log_loss", "REAL"),
            ("is_active", "INTEGER DEFAULT 0"),
        ],
    )
    _add_missing_columns(
        conn,
        "snapshots",
        [
            ("edge_b", "REAL"),
            ("valid_for_eval", "INTEGER DEFAULT 1"),
            ("odds_source", "TEXT"),
            ("odds_book_count", "INTEGER DEFAULT 0"),
            ("odds_summary_json", "TEXT"),
            ("analytics_summary_json", "TEXT"),
            ("eval_exclusion_reason", "TEXT"),
            ("forfeit_prob", "REAL"),
            ("forfeit_model_metadata_json", "TEXT"),
            ("polymarket_fair_prob_a", "REAL"),
            ("polymarket_fair_prob_b", "REAL"),
        ],
    )
    conn.commit()
        
    return conn


def _table_columns(conn, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] for row in rows}


def _add_missing_columns(conn, table_name: str, columns: list[tuple[str, str]]) -> None:
    existing = _table_columns(conn, table_name)
    for column_name, column_type in columns:
        if column_name not in existing:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type};")
            existing.add(column_name)


# ---------------------------------------------------------------------------
# Model Version Registry
# ---------------------------------------------------------------------------

def compute_architecture_hash():
    """Computes a SHA256 hash of the model architecture source file."""
    net_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model", "net.py")
    try:
        with open(net_path, "r", encoding="utf-8") as f:
            return hashlib.sha256(f.read().encode()).hexdigest()[:16]
    except FileNotFoundError:
        return "unknown"


def register_model_version(
    trained_at: str,
    best_val_loss: float,
    epochs_run: int,
    features: list,
    hyperparams: dict,
    data_stats: dict,
    weights_src: str,
    scaler_src: str,
    test_brier_score: float = None,
    test_log_loss: float = None,
):
    """
    Registers a new model version in the database and archives the weights/scaler.
    Called by train.py after each training run.
    Returns the version_id.
    """
    # Generate version ID from training timestamp
    version_id = "v_" + trained_at.replace("-", "").replace(" ", "_").replace(":", "")

    # Archive the weights and scaler
    archive_dir = os.path.join("data", "checkpoints", "archive", version_id)
    os.makedirs(archive_dir, exist_ok=True)

    weights_dst = os.path.join(archive_dir, "best_mvp_model.pt")
    scaler_dst = os.path.join(archive_dir, "scaler.pkl")

    if os.path.exists(weights_src):
        shutil.copy2(weights_src, weights_dst)
    if os.path.exists(scaler_src):
        shutil.copy2(scaler_src, scaler_dst)

    arch_hash = compute_architecture_hash()

    conn = get_db()
    try:
        conn.execute("UPDATE model_versions SET is_active = 0")
        conn.execute(
            """INSERT OR REPLACE INTO model_versions
               (version_id, trained_at, best_val_loss, epochs_run,
                num_features, features_json, hyperparams_json,
                data_stats_json, architecture_hash, weights_path, scaler_path,
                test_brier_score, test_log_loss, is_active)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)""",
            (
                version_id,
                trained_at,
                best_val_loss,
                epochs_run,
                len(features),
                json.dumps(features),
                json.dumps(hyperparams),
                json.dumps(data_stats),
                arch_hash,
                weights_dst,
                scaler_dst,
                test_brier_score,
                test_log_loss,
            ),
        )
        conn.commit()
        brier_str = f", brier={test_brier_score:.4f}" if test_brier_score else ""
        logger.info(f"Registered model version {version_id} (val_loss={best_val_loss:.4f}{brier_str}, arch={arch_hash})")
    finally:
        conn.close()

    return version_id


def register_model_evaluation(
    *,
    version_id: str,
    eval_name: str,
    rows: int = None,
    matches: int = None,
    start_date: str = None,
    end_date: str = None,
    brier_score: float = None,
    log_loss: float = None,
    accuracy: float = None,
    roc_auc: float = None,
    ece: float = None,
    label_mean: float = None,
    prediction_mean: float = None,
    team_a_rank_favoured_rate: float = None,
    rank_favourite_win_rate: float = None,
    symmetry_error_mean: float = None,
    symmetry_error_p95: float = None,
    details: dict = None,
):
    """Stores a named evaluation row for a model version."""
    conn = get_db()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn.execute(
            """INSERT INTO model_version_evaluations
               (version_id, eval_name, created_at, rows, matches, start_date, end_date,
                brier_score, log_loss, accuracy, roc_auc, ece, label_mean, prediction_mean,
                team_a_rank_favoured_rate, rank_favourite_win_rate,
                symmetry_error_mean, symmetry_error_p95, details_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(version_id, eval_name) DO UPDATE SET
                   created_at = excluded.created_at,
                   rows = excluded.rows,
                   matches = excluded.matches,
                   start_date = excluded.start_date,
                   end_date = excluded.end_date,
                   brier_score = excluded.brier_score,
                   log_loss = excluded.log_loss,
                   accuracy = excluded.accuracy,
                   roc_auc = excluded.roc_auc,
                   ece = excluded.ece,
                   label_mean = excluded.label_mean,
                   prediction_mean = excluded.prediction_mean,
                   team_a_rank_favoured_rate = excluded.team_a_rank_favoured_rate,
                   rank_favourite_win_rate = excluded.rank_favourite_win_rate,
                   symmetry_error_mean = excluded.symmetry_error_mean,
                   symmetry_error_p95 = excluded.symmetry_error_p95,
                   details_json = excluded.details_json""",
            (
                version_id,
                eval_name,
                created_at,
                rows,
                matches,
                start_date,
                end_date,
                brier_score,
                log_loss,
                accuracy,
                roc_auc,
                ece,
                label_mean,
                prediction_mean,
                team_a_rank_favoured_rate,
                rank_favourite_win_rate,
                symmetry_error_mean,
                symmetry_error_p95,
                json.dumps(details or {}),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_latest_version_id():
    """Returns the active model version_id, or the most recently trained one."""
    conn = get_db()
    try:
        row = conn.execute(
            """SELECT version_id
               FROM model_versions
               ORDER BY COALESCE(is_active, 0) DESC, trained_at DESC
               LIMIT 1"""
        ).fetchone()
        return row["version_id"] if row else None
    finally:
        conn.close()


def set_active_model_version(version_id: str) -> dict:
    """Marks an existing model_versions row as the active model version."""
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT * FROM model_versions WHERE version_id = ?",
            (version_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Unknown model version: {version_id}")
        conn.execute("UPDATE model_versions SET is_active = 0")
        conn.execute(
            "UPDATE model_versions SET is_active = 1 WHERE version_id = ?",
            (version_id,),
        )
        conn.commit()
        return dict(row)
    finally:
        conn.close()


def _safe_decimal_odds(value):
    try:
        odds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(odds) or odds <= 0:
        return None
    return odds


def _no_vig_probabilities(odds_a, odds_b):
    odds_a = _safe_decimal_odds(odds_a)
    odds_b = _safe_decimal_odds(odds_b)
    if odds_a is None or odds_b is None:
        return None, None

    raw_a = 1.0 / odds_a
    raw_b = 1.0 / odds_b
    total = raw_a + raw_b
    if total <= 0:
        return None, None
    return raw_a / total, raw_b / total


def _sha256_file(path):
    try:
        digest = hashlib.sha256()
        with Path(path).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _forfeit_model_metadata(ctx, *, status="loaded", error=None, adjustment_applied=False):
    model_path = getattr(ctx, "model_path", None)
    metadata = getattr(ctx, "metadata", {}) or {}
    features = metadata.get("features") or []
    model_hash = _sha256_file(model_path) if model_path else None
    feature_version = (
        hashlib.sha256(json.dumps(features, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        if features
        else None
    )
    return {
        "status": status,
        "adjustment_applied": bool(adjustment_applied),
        "error": str(error) if error else None,
        "model_path": str(model_path) if model_path else None,
        "model_sha256": model_hash,
        "model_version": metadata.get("trained_at") or model_hash,
        "trained_at": metadata.get("trained_at"),
        "model_type": metadata.get("model_type"),
        "calibration_method": metadata.get("calibration_method"),
        "feature_count": len(features),
        "feature_version": feature_version,
        "target": metadata.get("target") or "forfeit_target",
    }


def _load_forfeit_predictor_context():
    try:
        from model.forfeit import ForfeitPredictorContext

        ctx = ForfeitPredictorContext()
        return ctx, _forfeit_model_metadata(ctx), None
    except Exception as exc:
        metadata = {
            "status": "model_unavailable",
            "adjustment_applied": False,
            "error": str(exc),
        }
        return None, metadata, exc


def _forfeit_match_payload(item: dict) -> dict:
    match = dict(item.get("match") or {})
    match.update(
        {
            "team1": item.get("team_a") or match.get("team1"),
            "team2": item.get("team_b") or match.get("team2"),
            "format": item.get("fmt") or match.get("format"),
        }
    )
    return match


def _analytics_with_forfeit_status(analytics_summary, metadata):
    summary = dict(analytics_summary or {})
    summary["forfeit_adjustment"] = {
        "status": metadata.get("status"),
        "adjustment_applied": metadata.get("adjustment_applied", False),
        "error": metadata.get("error"),
    }
    return summary


def _snapshot_forfeit_adjustment(item: dict, odds_a, odds_b, forfeit_ctx, base_metadata: dict) -> dict:
    no_vig_a, no_vig_b = _no_vig_probabilities(odds_a, odds_b)

    if forfeit_ctx is None:
        metadata = dict(base_metadata)
        metadata["adjustment_applied"] = False
        return {
            "forfeit_prob": None,
            "polymarket_fair_prob_a": None,
            "polymarket_fair_prob_b": None,
            "metadata": metadata,
        }

    try:
        forfeit_prob = float(forfeit_ctx.predict_forfeit_probability(_forfeit_match_payload(item)))
        forfeit_prob = max(0.0, min(1.0, forfeit_prob))
    except Exception as exc:
        metadata = _forfeit_model_metadata(
            forfeit_ctx,
            status="prediction_failed",
            error=exc,
            adjustment_applied=False,
        )
        return {
            "forfeit_prob": None,
            "polymarket_fair_prob_a": None,
            "polymarket_fair_prob_b": None,
            "metadata": metadata,
        }

    if no_vig_a is None or no_vig_b is None:
        metadata = _forfeit_model_metadata(forfeit_ctx, status="missing_odds", adjustment_applied=False)
        metadata["forfeit_prob"] = forfeit_prob
        return {
            "forfeit_prob": forfeit_prob,
            "polymarket_fair_prob_a": None,
            "polymarket_fair_prob_b": None,
            "metadata": metadata,
        }

    fair_a = (1.0 - forfeit_prob) * no_vig_a + 0.5 * forfeit_prob
    fair_b = (1.0 - forfeit_prob) * no_vig_b + 0.5 * forfeit_prob
    metadata = _forfeit_model_metadata(forfeit_ctx, status="applied", adjustment_applied=True)
    metadata.update(
        {
            "forfeit_prob": forfeit_prob,
            "no_vig_prob_a": no_vig_a,
            "no_vig_prob_b": no_vig_b,
        }
    )
    return {
        "forfeit_prob": forfeit_prob,
        "polymarket_fair_prob_a": fair_a,
        "polymarket_fair_prob_b": fair_b,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Prediction Recording
# ---------------------------------------------------------------------------

def record_predictions(match_results: list, version_id: str = None):
    """
    Called by automate_predictions.py after generating predictions.
    Upserts matches and appends snapshot rows for every prediction.
    """
    if version_id is None:
        version_id = get_latest_version_id()

    conn = get_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    added = 0
    forfeit_ctx, base_forfeit_metadata, _ = _load_forfeit_predictor_context()

    try:
        for item in match_results:
            url = item["match"].get("url", "")
            if not url:
                continue

            # Upsert match (insert-or-ignore keeps first_seen and existing result)
            conn.execute(
                """INSERT OR IGNORE INTO matches
                   (match_url, team_a, team_b, format, match_date, match_time, first_seen)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    url,
                    item["team_a"],
                    item["team_b"],
                    item["fmt"],
                    item["match"].get("date"),
                    item["match"].get("time"),
                    now,
                ),
            )

            prob_a = item["prob1"]
            o_a = item.get("o1")
            o_b = item.get("o2")
            edge_a = item.get("edge1")
            edge_b = item.get("edge2")

            if edge_a is not None and edge_b is not None:
                best_bet = "team_a" if edge_a >= edge_b else "team_b"
                best_edge = max(edge_a, edge_b)
            else:
                best_bet = "team_a" if prob_a >= 0.5 else "team_b"
                best_edge = None

            valid_val = item.get("valid_for_eval", 1)
            eval_exclusion_reason = item.get("eval_exclusion_reason")
            odds_rows = item.get("match", {}).get("bookmaker_odds") or item.get("bookmaker_odds") or []
            odds_summary = item.get("match", {}).get("odds_summary") or item.get("odds_summary") or {}
            analytics_summary = item.get("match", {}).get("analytics_summary") or {}
            odds_source = item.get("match", {}).get("odds_source") or odds_summary.get("source")
            odds_book_count = item.get("match", {}).get("odds_book_count") or len(odds_rows)
            odds_source_url = (
                item.get("match", {}).get("odds_source_url")
                or item.get("match", {}).get("source_url")
                or item.get("match", {}).get("analytics_url")
            )
            forfeit_adjustment = _snapshot_forfeit_adjustment(
                item,
                o_a,
                o_b,
                forfeit_ctx,
                base_forfeit_metadata,
            )
            analytics_summary = _analytics_with_forfeit_status(
                analytics_summary,
                forfeit_adjustment["metadata"],
            )

            snapshot_cur = conn.execute(
                """INSERT INTO snapshots
                   (match_url, version_id, timestamp, model_prob_a,
                    odds_a, odds_b, implied_prob_a, implied_prob_b,
                    edge_a, edge_b, best_bet, best_edge, valid_for_eval,
                    odds_source, odds_book_count, odds_summary_json, analytics_summary_json,
                    eval_exclusion_reason, forfeit_prob, forfeit_model_metadata_json,
                    polymarket_fair_prob_a, polymarket_fair_prob_b)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    url,
                    version_id,
                    now,
                    round(prob_a, 4),
                    o_a,
                    o_b,
                    round(1.0 / o_a, 4) if o_a else None,
                    round(1.0 / o_b, 4) if o_b else None,
                    round(edge_a, 2) if edge_a is not None else None,
                    round(edge_b, 2) if edge_b is not None else None,
                    best_bet,
                    round(best_edge, 2) if best_edge is not None else None,
                    valid_val,
                    odds_source,
                    odds_book_count,
                    json.dumps(odds_summary) if odds_summary else None,
                    json.dumps(analytics_summary) if analytics_summary else None,
                    eval_exclusion_reason,
                    (
                        round(forfeit_adjustment["forfeit_prob"], 6)
                        if forfeit_adjustment["forfeit_prob"] is not None
                        else None
                    ),
                    json.dumps(forfeit_adjustment["metadata"]),
                    (
                        round(forfeit_adjustment["polymarket_fair_prob_a"], 6)
                        if forfeit_adjustment["polymarket_fair_prob_a"] is not None
                        else None
                    ),
                    (
                        round(forfeit_adjustment["polymarket_fair_prob_b"], 6)
                        if forfeit_adjustment["polymarket_fair_prob_b"] is not None
                        else None
                    ),
                ),
            )
            snapshot_id = snapshot_cur.lastrowid

            for odds_row in odds_rows:
                row_odds_a = odds_row.get("odds_a")
                row_odds_b = odds_row.get("odds_b")
                if not row_odds_a or not row_odds_b:
                    continue
                implied_a = odds_row.get("implied_prob_a") or (1.0 / row_odds_a)
                implied_b = odds_row.get("implied_prob_b") or (1.0 / row_odds_b)
                overround = odds_row.get("overround") or (implied_a + implied_b)

                conn.execute(
                    """INSERT INTO snapshot_bookmaker_odds
                       (snapshot_id, match_url, timestamp, bookmaker, market,
                        team_a, team_b, odds_a, odds_b, implied_prob_a,
                        implied_prob_b, overround, source_url, raw_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        snapshot_id,
                        url,
                        now,
                        odds_row.get("bookmaker"),
                        odds_row.get("market", "moneyline"),
                        item["team_a"],
                        item["team_b"],
                        row_odds_a,
                        row_odds_b,
                        round(implied_a, 4),
                        round(implied_b, 4),
                        round(overround, 4),
                        odds_source_url,
                        json.dumps(odds_row),
                    ),
                )
            added += 1

        conn.commit()
        total_matches = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        total_snaps = conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
        logger.info(
            f"Shadow ledger: {added} snapshots recorded "
            f"(version={version_id}, {total_matches} matches, {total_snaps} total snapshots)"
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Refresh (resolve pending results)
# ---------------------------------------------------------------------------

def _normalize_match_url(url: str) -> str:
    """Normalizes match URLs enough to match ledger rows to canonical scrape rows."""
    clean_url = str(url or "").split("#", 1)[0].split("?", 1)[0].rstrip("/")
    match = re.search(r"/matches/(\d+)", clean_url)
    if match:
        return f"hltv:{match.group(1)}"
    return clean_url


def _normalize_team_name(name: str) -> str:
    return " ".join(str(name or "").lower().split())


def _parse_score(score):
    try:
        return int(score)
    except (TypeError, ValueError):
        return None


def _required_series_wins(match_format: str, match_info: list = None):
    fmt = normalize_format(match_format)
    if fmt == "unknown" and match_info:
        fmt = normalize_format(" ".join(str(line) for line in match_info))

    if fmt == "bo1":
        return 1
    if fmt == "bo3":
        return 2
    if fmt == "bo5":
        return 3
    return None


def _load_canonical_match_index(urls=None):
    """Loads canonical scraped match data keyed by normalized match URL."""
    canonical_path = resolve_canonical_path()
    if not canonical_path.exists():
        logger.info(f"Canonical match data not found at {canonical_path}; using HLTV fallback.")
        return {}

    try:
        if is_sqlite_path(canonical_path) and urls is not None:
            return MatchStore(canonical_path).get_matches_by_urls(urls, include_player_stats=False)
        matches = load_canonical_matches(canonical_path, include_player_stats=False)
    except Exception as e:
        logger.warning(f"Could not load canonical match data from {canonical_path}: {e}")
        return {}

    return {
        _normalize_match_url(match.get("url")): match
        for match in matches
        if isinstance(match, dict) and match.get("url")
    }


def _name_matches(candidate: str, expected: str) -> bool:
    candidate = _normalize_team_name(candidate)
    expected = _normalize_team_name(expected)
    return bool(candidate and expected and (candidate == expected or expected in candidate or candidate in expected))


def _result_from_match_data(
    *,
    match_info: list,
    match_format: str,
    maps: list,
    source_team1: str,
    source_team2: str,
    team_a: str,
    team_b: str,
    is_finished: bool = False,
    winner: str = "",
):
    """Returns a shadow-ledger result from HLTV-shaped data, or None if unresolved."""
    info_text = " ".join(match_info or []).lower()
    fmt_text = str(match_format or "").lower()
    has_default_map = any(
        str(m.get("map_name", "")).lower() in ["default", "forfeit"]
        for m in maps
        if isinstance(m, dict)
    )

    is_forfeit = (
        "forfeit" in info_text
        or "walkover" in info_text
        or "withdraw" in info_text
        or "def" in fmt_text
        or "default" in fmt_text
        or has_default_map
    )

    if is_forfeit:
        return "forfeit"
    if "cancel" in info_text:
        return "cancelled"

    if is_finished:
        if _name_matches(winner, team_a):
            return "team_a"
        if _name_matches(winner, team_b):
            return "team_b"
        if winner:
            return f"unknown:{winner}"

    map_wins = {"team1": 0, "team2": 0}
    for map_row in maps:
        if not isinstance(map_row, dict):
            continue
        score1 = _parse_score(map_row.get("team1_score"))
        score2 = _parse_score(map_row.get("team2_score"))
        if score1 is None or score2 is None or score1 == score2:
            continue
        winner = "team1" if score1 > score2 else "team2"
        map_wins[winner] += 1

    required_wins = _required_series_wins(match_format, match_info)
    if required_wins is None:
        return None

    if map_wins["team1"] < required_wins and map_wins["team2"] < required_wins:
        return None

    canonical_winner = "team1" if map_wins["team1"] > map_wins["team2"] else "team2"
    winning_team = source_team1 if canonical_winner == "team1" else source_team2

    if _name_matches(winning_team, team_a):
        return "team_a"
    if _name_matches(winning_team, team_b):
        return "team_b"

    return f"unknown:{winning_team}"


def _canonical_result_for_match(match: dict, team_a: str, team_b: str):
    return _result_from_match_data(
        match_info=match.get("match_info") or [],
        match_format=match.get("format"),
        maps=match.get("hltv_maps") or [],
        source_team1=match.get("team1"),
        source_team2=match.get("team2"),
        team_a=team_a,
        team_b=team_b,
    )


def _canonical_eval_exclusion_reason(match: dict):
    """Returns an evaluation exclusion reason from canonical finished-match data."""
    if not match:
        return None

    flags = get_roster_status_flags(match)
    if flags["roster_status"] != "standard":
        return f"roster anomaly: {flags['roster_status']}"

    roster_exclusion_reason = get_nonstandard_roster_exclusion_reason(match)
    if roster_exclusion_reason:
        return f"non-standard roster: {roster_exclusion_reason}"

    return None


def _canonical_participant_change_reason(match: dict, team_a: str, team_b: str):
    """Returns an exclusion reason when final HLTV participants differ from the prediction snapshot."""
    if not match:
        return None

    final_a = match.get("team1")
    final_b = match.get("team2")
    if (
        _normalize_team_name(team_a) == _normalize_team_name(final_a)
        and _normalize_team_name(team_b) == _normalize_team_name(final_b)
    ):
        return None

    return f"participant changed: expected {team_a} vs {team_b}, final {final_a} vs {final_b}"


def _scraped_eval_exclusion_reason(details: dict):
    """Returns an evaluation exclusion reason from freshly scraped match details."""
    if not details:
        return None

    flags = get_roster_status_flags({"match_info": details.get("match_info") or []})
    if flags["roster_status"] != "standard":
        return f"roster anomaly: {flags['roster_status']}"

    players = {
        normalize_player_name(player.get("player", ""))
        for player in details.get("player_stats", [])
        if normalize_player_name(player.get("player", ""))
    }
    if len(players) > 10:
        return f"non-standard roster: {len(players)} players recorded across the series"

    return None


def _scraped_participant_change_reason(details: dict, team_a: str, team_b: str):
    if not details:
        return None

    metadata = details.get("metadata") or {}
    final_a = metadata.get("team1")
    final_b = metadata.get("team2")
    if (
        _normalize_team_name(team_a) == _normalize_team_name(final_a)
        and _normalize_team_name(team_b) == _normalize_team_name(final_b)
    ):
        return None

    return f"participant changed: expected {team_a} vs {team_b}, final {final_a} vs {final_b}"


def _normalize_exclusion_reason_text(reason_text: str | None):
    if not reason_text:
        return None

    normalized_text = str(reason_text).replace("; final ", ", final ")
    reasons = []
    for part in normalized_text.split(";"):
        reason = part.strip()
        if reason and reason not in reasons:
            reasons.append(reason)

    return "; ".join(reasons) if reasons else None


def _mark_match_invalid_for_eval(conn, match_url: str, reason: str | None):
    if not reason:
        return

    snapshots = conn.execute(
        "SELECT id, eval_exclusion_reason FROM snapshots WHERE match_url = ?",
        (match_url,),
    ).fetchall()

    for snapshot in snapshots:
        existing_reason = _normalize_exclusion_reason_text(snapshot["eval_exclusion_reason"])
        reasons = [
            part.strip()
            for part in str(existing_reason or "").split(";")
            if part.strip()
        ]
        if reason not in reasons:
            reasons.insert(0, reason)

        conn.execute(
            """UPDATE snapshots
               SET valid_for_eval = 0,
                   eval_exclusion_reason = ?
               WHERE id = ?""",
            ("; ".join(reasons), snapshot["id"]),
        )


def _label_legacy_low_sample_exclusions(conn):
    """Labels invalid legacy snapshots created before exclusion reasons existed."""
    cur = conn.execute(
        """UPDATE snapshots
           SET eval_exclusion_reason = 'low sample'
           WHERE valid_for_eval = 0
             AND (eval_exclusion_reason IS NULL OR TRIM(eval_exclusion_reason) = '')"""
    )
    return cur.rowcount


def _normalize_existing_exclusion_reasons(conn):
    """Deduplicates legacy exclusion reason strings after reason-format changes."""
    snapshots = conn.execute(
        "SELECT id, eval_exclusion_reason FROM snapshots WHERE eval_exclusion_reason IS NOT NULL"
    ).fetchall()
    updated = 0
    for snapshot in snapshots:
        normalized_reason = _normalize_exclusion_reason_text(snapshot["eval_exclusion_reason"])
        if normalized_reason != snapshot["eval_exclusion_reason"]:
            conn.execute(
                "UPDATE snapshots SET eval_exclusion_reason = ? WHERE id = ?",
                (normalized_reason, snapshot["id"]),
            )
            updated += 1
    return updated


def audit_roster_exclusions(apply_changes: bool = False, include_pending: bool = False):
    """Audits existing ledger matches against canonical exclusion data."""
    canonical_matches = _load_canonical_match_index()
    if not canonical_matches:
        print("No canonical match data found; roster audit cannot run.")
        return

    conn = get_db()
    try:
        where_clause = "" if include_pending else "WHERE result != 'Pending'"
        rows = conn.execute(
            f"""SELECT match_url, team_a, team_b, result
                FROM matches
                {where_clause}
                ORDER BY COALESCE(match_date, ''), COALESCE(match_time, ''), team_a"""
        ).fetchall()

        audited = 0
        missing_canonical = 0
        flagged = []
        low_sample_labelled = 0
        reasons_normalized = 0

        if apply_changes:
            reasons_normalized = _normalize_existing_exclusion_reasons(conn)
            low_sample_labelled = _label_legacy_low_sample_exclusions(conn)

        for row in rows:
            match = canonical_matches.get(_normalize_match_url(row["match_url"]))
            if not match:
                missing_canonical += 1
                continue

            audited += 1
            reasons = [
                reason
                for reason in [
                    _canonical_participant_change_reason(match, row["team_a"], row["team_b"]),
                    _canonical_eval_exclusion_reason(match),
                ]
                if reason
            ]
            if not reasons:
                continue

            flagged.append(
                {
                    "match_url": row["match_url"],
                    "team_a": row["team_a"],
                    "team_b": row["team_b"],
                    "result": row["result"],
                    "reason": "; ".join(reasons),
                }
            )
            if apply_changes:
                for reason in reasons:
                    _mark_match_invalid_for_eval(conn, row["match_url"], reason)

        if apply_changes:
            conn.commit()

        mode = "APPLIED" if apply_changes else "DRY RUN"
        print(f"\n--- Evaluation Exclusion Audit ({mode}) ---")
        print(f"Ledger matches scanned:    {len(rows)}")
        print(f"Matched canonical records: {audited}")
        print(f"Missing canonical records: {missing_canonical}")
        print(f"Exclusions found:          {len(flagged)}")
        if apply_changes:
            print(f"Legacy low-sample labels: {low_sample_labelled}")
            print(f"Reason strings normalized: {reasons_normalized}")

        if flagged:
            print("\nSample flagged matches:")
            for item in flagged[:20]:
                print(
                    f" - {item['team_a']} vs {item['team_b']} "
                    f"({item['result']}): {item['reason']}"
                )
            if len(flagged) > 20:
                print(f" ... {len(flagged) - 20} more")

        if not apply_changes:
            print("\nNo changes written. Re-run with --apply to update shadow ledger snapshots.")
    finally:
        conn.close()


def _scraped_result_for_match(details: dict, team_a: str, team_b: str):
    meta = details["metadata"]
    return _result_from_match_data(
        match_info=details.get("match_info") or [],
        match_format=meta.get("format"),
        maps=details.get("maps") or [],
        source_team1=meta.get("team1"),
        source_team2=meta.get("team2"),
        team_a=team_a,
        team_b=team_b,
        is_finished=meta.get("is_finished", False),
        winner=meta.get("winner", ""),
    )


def refresh_shadow():
    """Resolves pending shadow bets by checking HLTV match results.
    Only checks matches whose scheduled start time has already passed."""
    conn = get_db()
    try:
        now = datetime.now()
        now_str = now.strftime("%Y-%m-%d %H:%M")

        # Only check matches that should have started by now.
        # Matches without a date are always checked (no data to filter on).
        pending = conn.execute(
            """SELECT match_url, team_a, team_b, match_date, match_time
               FROM matches
               WHERE result = 'Pending'
                 AND (match_date IS NULL
                      OR match_date || ' ' || COALESCE(match_time, '00:00') <= ?)""",
            (now_str,),
        ).fetchall()

        all_pending = conn.execute(
            "SELECT COUNT(*) FROM matches WHERE result = 'Pending'"
        ).fetchone()[0]
        skipped = all_pending - len(pending)

        if not pending:
            if skipped > 0:
                logger.info(f"No matches ready to resolve ({skipped} still upcoming).")
            else:
                logger.info("No pending shadow bets to resolve.")
            return

        logger.info(f"Resolving {len(pending)} past matches ({skipped} upcoming, skipped)...")
        pending_urls = [row["match_url"] for row in pending if row["match_url"]]
        canonical_matches = _load_canonical_match_index(urls=pending_urls)
        updated = 0
        canonical_updated = 0
        fallback_rows = []

        for row in pending:
            t_a = str(row["team_a"]).strip()
            t_b = str(row["team_b"]).strip()
            match = canonical_matches.get(_normalize_match_url(row["match_url"]))
            result = _canonical_result_for_match(match, t_a, t_b) if match else None
            exclusion_reasons = []
            if match:
                exclusion_reasons = [
                    reason
                    for reason in [
                        _canonical_participant_change_reason(match, t_a, t_b),
                        _canonical_eval_exclusion_reason(match),
                    ]
                    if reason
                ]

            if result is None:
                fallback_rows.append(row)
                continue

            conn.execute(
                "UPDATE matches SET result = ? WHERE match_url = ?",
                (result, row["match_url"]),
            )
            for exclusion_reason in exclusion_reasons:
                _mark_match_invalid_for_eval(conn, row["match_url"], exclusion_reason)
            updated += 1
            canonical_updated += 1
            logger.info(f"  Resolved from canonical data: {t_a} vs {t_b} -> {result}")
            for exclusion_reason in exclusion_reasons:
                logger.info(f"    Excluded from evaluation: {exclusion_reason}")

        if fallback_rows:
            logger.info(f"Falling back to HLTV scraping for {len(fallback_rows)} unresolved matches.")
            client = HLTVClient()

            try:
                for row in fallback_rows:
                    try:
                        details = client.fetch_match_details(row["match_url"])

                        t_a = str(row["team_a"]).strip()
                        t_b = str(row["team_b"]).strip()
                        result = _scraped_result_for_match(details, t_a, t_b)
                        exclusion_reasons = [
                            reason
                            for reason in [
                                _scraped_participant_change_reason(details, t_a, t_b),
                                _scraped_eval_exclusion_reason(details),
                            ]
                            if reason
                        ]

                        if result is not None:
                            conn.execute(
                                "UPDATE matches SET result = ? WHERE match_url = ?",
                                (result, row["match_url"]),
                            )
                            for exclusion_reason in exclusion_reasons:
                                _mark_match_invalid_for_eval(conn, row["match_url"], exclusion_reason)
                            updated += 1
                            logger.info(f"  Resolved from HLTV: {t_a} vs {t_b} -> {result}")
                            for exclusion_reason in exclusion_reasons:
                                logger.info(f"    Excluded from evaluation: {exclusion_reason}")
                    except Exception as e:
                        logger.error(f"  Error resolving {row['match_url']}: {e}")
            finally:
                client.stop()

        if updated > 0:
            conn.commit()
        logger.info(
            f"Resolved {updated}/{len(pending)} past matches "
            f"({canonical_updated} from canonical data, {updated - canonical_updated} from HLTV)."
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def _report_output_path(output_path: str = None) -> str:
    if output_path:
        return output_path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join("reports", f"shadow_ledger_report_{timestamp}.html")


def _load_latest_snapshot_frame(conn):
    return pd.read_sql_query(
        """
        SELECT m.match_url, m.team_a, m.team_b, m.format, m.match_date, m.match_time,
               m.first_seen, m.result,
               s.id AS snapshot_id, s.timestamp, s.model_prob_a, s.best_bet,
               s.best_edge, s.version_id, s.valid_for_eval, s.odds_a, s.odds_b,
               s.implied_prob_a, s.implied_prob_b, s.edge_a, s.edge_b,
               s.odds_source, s.odds_book_count, s.odds_summary_json,
               s.eval_exclusion_reason,
               (SELECT COUNT(*) FROM snapshots WHERE match_url = m.match_url) AS num_snapshots
        FROM matches m
        JOIN (
            SELECT match_url, MAX(id) as max_id
            FROM snapshots
            GROUP BY match_url
        ) latest ON m.match_url = latest.match_url
        JOIN snapshots s ON s.id = latest.max_id
        ORDER BY COALESCE(m.match_date, ''), COALESCE(m.match_time, ''), m.team_a
        """,
        conn,
    )


def _load_version_frame(conn):
    return pd.read_sql_query(
        """
        SELECT v.version_id, v.trained_at, ROUND(v.test_brier_score, 4) as brier,
               ROUND(v.test_log_loss, 4) as logloss, v.best_val_loss,
               v.epochs_run, v.num_features, v.architecture_hash,
               (SELECT COUNT(DISTINCT s.match_url) FROM snapshots s WHERE s.version_id = v.version_id) as matches_predicted,
               json_extract(v.data_stats_json, '$.total_maps') as training_maps
        FROM model_versions v
        ORDER BY v.trained_at DESC
        """,
        conn,
    )


def _load_model_evaluation_frame(conn):
    return pd.read_sql_query(
        """
        SELECT version_id, eval_name, created_at, rows, matches, start_date, end_date,
               ROUND(brier_score, 4) AS brier_score,
               ROUND(log_loss, 4) AS log_loss,
               ROUND(accuracy, 4) AS accuracy,
               ROUND(roc_auc, 4) AS roc_auc,
               ROUND(ece, 4) AS ece,
               ROUND(label_mean, 4) AS label_mean,
               ROUND(prediction_mean, 4) AS prediction_mean,
               ROUND(team_a_rank_favoured_rate, 4) AS team_a_rank_favoured_rate,
               ROUND(rank_favourite_win_rate, 4) AS rank_favourite_win_rate,
               ROUND(symmetry_error_mean, 4) AS symmetry_error_mean,
               ROUND(symmetry_error_p95, 4) AS symmetry_error_p95,
               details_json
        FROM model_version_evaluations
        ORDER BY created_at DESC, eval_name
        """,
        conn,
    )


def model_version_payload(limit: int = 25):
    """Returns model versions and training-evaluation rows for dashboard display."""
    conn = get_db()
    try:
        versions = pd.read_sql_query(
            """
            SELECT v.version_id, v.trained_at, ROUND(v.test_brier_score, 4) as brier,
                   ROUND(v.test_log_loss, 4) as logloss, ROUND(v.best_val_loss, 4) as best_val_loss,
                   v.epochs_run, v.num_features, v.architecture_hash,
                   (SELECT COUNT(DISTINCT s.match_url) FROM snapshots s WHERE s.version_id = v.version_id) as matches_predicted,
                   json_extract(v.data_stats_json, '$.total_maps') as training_maps,
                   json_extract(v.data_stats_json, '$.total_matches') as training_matches,
                   json_extract(v.data_stats_json, '$.date_range.start') as train_start_date,
                   json_extract(v.data_stats_json, '$.date_range.end') as train_end_date
            FROM model_versions v
            ORDER BY v.trained_at DESC
            LIMIT ?
            """,
            conn,
            params=(limit,),
        )
        evaluations = _load_model_evaluation_frame(conn)
    finally:
        conn.close()

    version_ids = set(versions["version_id"].tolist()) if not versions.empty else set()
    if version_ids and not evaluations.empty:
        evaluations = evaluations[evaluations["version_id"].isin(version_ids)].copy()
    else:
        evaluations = evaluations.iloc[0:0].copy()

    return {
        "versions": _records_for_json(versions),
        "evaluations": _records_for_json(evaluations),
    }


def _clean_json_value(value):
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return _clean_json_value(value.item())
    return value


def _records_for_json(df):
    return [
        {key: _clean_json_value(value) for key, value in row.items()}
        for row in df.to_dict(orient="records")
    ]


def _apply_median_odds_from_summary(df):
    if "odds_summary_json" not in df.columns:
        return df

    df = df.copy()
    for idx, row in df.iterrows():
        raw_summary = row.get("odds_summary_json")
        if not raw_summary:
            continue
        try:
            summary = json.loads(raw_summary)
        except (TypeError, json.JSONDecodeError):
            continue
        median_a = summary.get("odds_a_median")
        median_b = summary.get("odds_b_median")
        if median_a and median_b:
            df.at[idx, "odds_a"] = median_a
            df.at[idx, "odds_b"] = median_b
    return df


def _pct(value, digits=1):
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def _signed_pct(value, digits=1):
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:+.{digits}f}%"


def _decimal(value, digits=2):
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _count_pct(wins, total):
    if not total:
        return "0/0 (n/a)"
    return f"{int(wins)}/{int(total)} ({wins / total * 100:.1f}%)"


def _wilson_interval(wins: int, count: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if count <= 0:
        return None, None
    observed = wins / count
    denom = 1 + z**2 / count
    centre = observed + z**2 / (2 * count)
    margin = z * math.sqrt((observed * (1 - observed) + z**2 / (4 * count)) / count)
    return max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom)


def _calibration_verdict(count: int, error: float | None, p_value: float | None) -> str:
    if count < 20:
        return "Low sample"
    if error is None or p_value is None:
        return "No signal"
    if p_value < 0.01:
        return "Strong warning"
    if p_value < 0.05:
        return "Suspicious"
    if abs(error) >= 0.08:
        return "Watch"
    return "Looks OK"


def _calibration_bin_record(label: str, lo: float | None, hi: float | None, bucket: pd.DataFrame) -> dict:
    count = len(bucket)
    wins = int(bucket["won"].sum()) if count else 0
    avg_prob = float(bucket["assigned_prob"].mean()) if count else None
    observed = wins / count if count else None
    expected_wins = avg_prob * count if count and avg_prob is not None else None
    delta_wins = wins - expected_wins if expected_wins is not None else None
    error = observed - avg_prob if count and avg_prob is not None else None
    ci_low, ci_high = _wilson_interval(wins, count)
    p_value = None
    if count and avg_prob is not None and 0 < avg_prob < 1:
        p_value = float(binomtest(wins, count, avg_prob).pvalue)
    return {
        "bin": label,
        "lo": lo,
        "hi": hi,
        "count": count,
        "wins": wins,
        "losses": count - wins,
        "expected_wins": expected_wins,
        "delta_wins": delta_wins,
        "avg_prob": avg_prob,
        "observed": observed,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "error": error,
        "abs_error": abs(error) if error is not None else None,
        "p_value": p_value,
        "verdict": _calibration_verdict(count, error, p_value),
    }


def _summarize_calibration_bins(bins: list[dict], total: int) -> dict:
    expected_total = sum((b["expected_wins"] or 0.0) for b in bins)
    observed_total = sum(b["wins"] for b in bins)
    weighted_abs_error = sum((b["abs_error"] or 0.0) * b["count"] for b in bins)
    weighted_error = sum((b["error"] or 0.0) * b["count"] for b in bins)
    populated_errors = [b["abs_error"] for b in bins if b["abs_error"] is not None]
    return {
        "evaluations": total,
        "expected_wins": expected_total,
        "observed_wins": observed_total,
        "ece": weighted_abs_error / total if total else None,
        "mce": max(populated_errors) if populated_errors else None,
        "signed_bias": weighted_error / total if total else None,
    }


def _make_fixed_calibration_bins(calibration_df: pd.DataFrame, start: int, stop: int, width: int) -> tuple[list[dict], dict]:
    bins = []
    if calibration_df.empty:
        return bins, _summarize_calibration_bins(bins, 0)

    for lo in range(start, stop, width):
        hi = lo + width
        if hi == stop:
            bucket = calibration_df[
                (calibration_df["assigned_prob"] >= lo / 100)
                & (calibration_df["assigned_prob"] <= stop / 100)
            ]
        else:
            bucket = calibration_df[
                (calibration_df["assigned_prob"] >= lo / 100)
                & (calibration_df["assigned_prob"] < hi / 100)
            ]
        bins.append(_calibration_bin_record(f"{lo}-{hi}%", lo, hi, bucket))
    return bins, _summarize_calibration_bins(bins, len(calibration_df))


def _make_adaptive_calibration_bins(calibration_df: pd.DataFrame, bucket_count: int = 10) -> tuple[list[dict], dict]:
    if calibration_df.empty:
        return [], _summarize_calibration_bins([], 0)

    sorted_df = calibration_df.sort_values("assigned_prob").reset_index(drop=True)
    actual_bucket_count = min(bucket_count, len(sorted_df))
    chunks = []
    for bucket_index in range(actual_bucket_count):
        start = math.floor(bucket_index * len(sorted_df) / actual_bucket_count)
        end = math.floor((bucket_index + 1) * len(sorted_df) / actual_bucket_count)
        chunk = sorted_df.iloc[start:end]
        if len(chunk):
            chunks.append(chunk)
    bins = []
    for chunk in chunks:
        lo = float(chunk["assigned_prob"].min())
        hi = float(chunk["assigned_prob"].max())
        label = f"{lo * 100:.1f}-{hi * 100:.1f}%"
        bins.append(_calibration_bin_record(label, lo * 100, hi * 100, chunk))
    return bins, _summarize_calibration_bins(bins, len(calibration_df))


def _make_team_calibration_frame(settled):
    if settled.empty:
        return pd.DataFrame(columns=["team", "opponent", "assigned_prob", "won", "odds", "match_url"])

    team_rows = []
    for _, row in settled.iterrows():
        team_rows.append(
            {
                "team": row["team_a"],
                "opponent": row["team_b"],
                "assigned_prob": row["model_prob_a"],
                "won": row["result"] == "team_a",
                "odds": row["odds_a"],
                "match_url": row["match_url"],
            }
        )
        team_rows.append(
            {
                "team": row["team_b"],
                "opponent": row["team_a"],
                "assigned_prob": 1 - row["model_prob_a"],
                "won": row["result"] == "team_b",
                "odds": row["odds_b"],
                "match_url": row["match_url"],
            }
        )

    return pd.DataFrame(team_rows)


def _make_favourite_calibration_frame(settled):
    if settled.empty:
        return pd.DataFrame(columns=["team", "opponent", "assigned_prob", "won", "odds", "match_url"])

    favourite_rows = []
    for _, row in settled.iterrows():
        team_a_favoured = row["model_prob_a"] >= 0.5
        favourite_rows.append(
            {
                "team": row["team_a"] if team_a_favoured else row["team_b"],
                "opponent": row["team_b"] if team_a_favoured else row["team_a"],
                "assigned_prob": row["model_prob_a"] if team_a_favoured else 1 - row["model_prob_a"],
                "won": row["result"] == ("team_a" if team_a_favoured else "team_b"),
                "odds": row["odds_a"] if team_a_favoured else row["odds_b"],
                "match_url": row["match_url"],
            }
        )
    return pd.DataFrame(favourite_rows)


def _make_biggest_upsets(settled, limit: int = 5):
    if settled.empty:
        return []

    upset_rows = []
    for _, row in settled.iterrows():
        model_prob_a = row.get("model_prob_a")
        if model_prob_a is None or pd.isna(model_prob_a):
            continue

        team_a_favoured = model_prob_a >= 0.5
        favourite_result = "team_a" if team_a_favoured else "team_b"
        if row.get("result") == favourite_result:
            continue

        favourite_prob = model_prob_a if team_a_favoured else 1 - model_prob_a
        upset_rows.append(
            {
                "match_url": row["match_url"],
                "match_date": row.get("match_date"),
                "match_time": row.get("match_time"),
                "format": row.get("format"),
                "version_id": row.get("version_id"),
                "favourite": row["team_a"] if team_a_favoured else row["team_b"],
                "underdog": row["team_b"] if team_a_favoured else row["team_a"],
                "favourite_prob": favourite_prob,
                "underdog_prob": 1 - favourite_prob,
                "favourite_odds": row.get("odds_a") if team_a_favoured else row.get("odds_b"),
                "underdog_odds": row.get("odds_b") if team_a_favoured else row.get("odds_a"),
            }
        )

    upset_rows.sort(
        key=lambda r: (
            r["favourite_prob"] if r["favourite_prob"] is not None else -1,
            r.get("match_date") or "",
            r.get("match_time") or "",
        ),
        reverse=True,
    )
    return [
        {key: _clean_json_value(value) for key, value in row.items()}
        for row in upset_rows[:limit]
    ]


def _make_calibration_bins(settled):
    team_df = _make_team_calibration_frame(settled)
    bins, summary = _make_fixed_calibration_bins(team_df, 0, 100, 5)
    return bins, summary


def _make_edge_stats(settled):
    empty = {
        "actionable_count": 0,
        "skipped_count": len(settled),
        "flat_roi": None,
        "confidence_roi": None,
        "flat_p_value": None,
        "buckets": [],
        "fav_dog": [],
    }
    if settled.empty:
        return empty

    has_edge = settled[(settled["best_edge"].notna()) & (settled["best_edge"] >= 0)].copy()
    if has_edge.empty:
        return empty

    has_edge["edge_bet_won"] = has_edge["best_bet"] == has_edge["result"]
    has_edge["bet_odds"] = has_edge.apply(
        lambda r: r["odds_a"] if r["best_bet"] == "team_a" else r["odds_b"], axis=1
    )
    has_edge["flat_profit"] = has_edge.apply(
        lambda r: (r["bet_odds"] - 1) if r["edge_bet_won"] else -1, axis=1
    )
    has_edge["conf_bet"] = has_edge["best_edge"].apply(lambda e: max(0, e))
    has_edge["conf_profit"] = has_edge.apply(
        lambda r: r["conf_bet"] * (r["bet_odds"] - 1) if r["edge_bet_won"] else -r["conf_bet"], axis=1
    )

    flat_p_value = None
    if len(has_edge) > 1:
        _, p_val = ttest_1samp(has_edge["flat_profit"].values, 0, alternative="greater")
        if pd.notna(p_val):
            flat_p_value = float(p_val)

    conf_invested = has_edge["conf_bet"].sum()
    stats = {
        "actionable_count": len(has_edge),
        "skipped_count": len(settled) - len(has_edge),
        "flat_roi": has_edge["flat_profit"].sum() / len(has_edge),
        "confidence_roi": has_edge["conf_profit"].sum() / conf_invested if conf_invested > 0 else None,
        "flat_p_value": flat_p_value,
        "buckets": [],
        "fav_dog": [],
    }

    for lo, hi, label in [(0, 2, "<2%"), (2, 5, "2-5%"), (5, 10, "5-10%"), (10, 999, "10%+")]:
        bucket = has_edge[(has_edge["best_edge"] >= lo) & (has_edge["best_edge"] < hi)]
        if bucket.empty:
            continue
        flat_p_value = None
        if len(bucket) > 1:
            _, p_val = ttest_1samp(bucket["flat_profit"].values, 0, alternative="greater")
            if pd.notna(p_val):
                flat_p_value = float(p_val)
        conf_invested = bucket["conf_bet"].sum()
        wins = int(bucket["edge_bet_won"].sum())
        stats["buckets"].append(
            {
                "bucket": label,
                "wins": wins,
                "losses": len(bucket) - wins,
                "win_rate": wins / len(bucket),
                "avg_edge": bucket["best_edge"].mean() / 100,
                "flat_roi": bucket["flat_profit"].sum() / len(bucket),
                "confidence_roi": bucket["conf_profit"].sum() / conf_invested if conf_invested > 0 else None,
                "p_value": flat_p_value,
            }
        )

    has_edge["bet_is_fav"] = has_edge.apply(
        lambda r: (r["best_bet"] == "team_a" and r["model_prob_a"] >= 0.5)
        or (r["best_bet"] == "team_b" and r["model_prob_a"] < 0.5),
        axis=1,
    )
    for label, bucket in [("Backing favourites", has_edge[has_edge["bet_is_fav"]]), ("Backing underdogs", has_edge[~has_edge["bet_is_fav"]])]:
        if bucket.empty:
            continue
        wins = int(bucket["edge_bet_won"].sum())
        conf_invested = bucket["conf_bet"].sum()
        stats["fav_dog"].append(
            {
                "label": label,
                "wins": wins,
                "total": len(bucket),
                "win_rate": wins / len(bucket),
                "flat_roi": bucket["flat_profit"].sum() / len(bucket),
                "confidence_roi": bucket["conf_profit"].sum() / conf_invested if conf_invested > 0 else None,
            }
        )

    return stats


def build_report_context():
    conn = get_db()
    try:
        df = _load_latest_snapshot_frame(conn)
        version_df = _load_version_frame(conn)
    finally:
        conn.close()

    if df.empty:
        return None

    df = _apply_median_odds_from_summary(df)
    df_all = df.copy()
    df = df[df["valid_for_eval"] == 1].copy()
    invalid_count = len(df_all) - len(df)
    settled = df[df["result"].isin(["team_a", "team_b"])].copy()
    pending = df[df["result"] == "Pending"].copy()
    other_results = df[~df["result"].isin(["team_a", "team_b", "Pending"])].copy()
    excluded_reasons = (
        df_all[df_all["valid_for_eval"] != 1]["eval_exclusion_reason"]
        .fillna("unspecified")
        .replace("", "unspecified")
        .value_counts()
        .rename_axis("reason")
        .reset_index(name="count")
        .to_dict("records")
    )
    other_result_counts = (
        other_results["result"]
        .fillna("unknown")
        .replace("", "unknown")
        .value_counts()
        .rename_axis("result")
        .reset_index(name="count")
        .to_dict("records")
    )

    model_correct = 0
    bookie_correct = 0
    overall_acc = None
    bookie_acc = None
    brier = None
    log_loss = None
    if not settled.empty:
        settled["actual_a"] = (settled["result"] == "team_a").astype(int)
        settled["model_fav"] = settled["model_prob_a"].apply(lambda p: "team_a" if p >= 0.5 else "team_b")
        settled["fav_correct"] = settled["model_fav"] == settled["result"]
        settled["bookmaker_fav"] = settled.apply(
            lambda r: "team_a" if r["odds_a"] < r["odds_b"] else "team_b", axis=1
        )
        settled["bookie_fav_correct"] = settled["bookmaker_fav"] == settled["result"]
        model_correct = int(settled["fav_correct"].sum())
        bookie_correct = int(settled["bookie_fav_correct"].sum())
        overall_acc = model_correct / len(settled)
        bookie_acc = bookie_correct / len(settled)
        brier = ((settled["model_prob_a"] - settled["actual_a"]) ** 2).mean()
        clipped = settled["model_prob_a"].clip(0.0001, 0.9999)
        log_loss = -(settled["actual_a"] * clipped.apply(math.log) + (1 - settled["actual_a"]) * (1 - clipped).apply(math.log)).mean()

    team_calibration_df = _make_team_calibration_frame(settled)
    favourite_calibration_df = _make_favourite_calibration_frame(settled)
    calibration_bins, calibration_summary = _make_fixed_calibration_bins(team_calibration_df, 0, 100, 5)
    adaptive_calibration_bins, adaptive_calibration_summary = _make_adaptive_calibration_bins(team_calibration_df)
    favourite_calibration_bins, favourite_calibration_summary = _make_fixed_calibration_bins(
        favourite_calibration_df, 50, 100, 5
    )
    favourite_adaptive_bins, favourite_adaptive_summary = _make_adaptive_calibration_bins(
        favourite_calibration_df
    )
    edge_stats = _make_edge_stats(settled)
    biggest_upsets = _make_biggest_upsets(settled)

    match_rows = []
    for row in _records_for_json(df_all):
        row.pop("odds_summary_json", None)
        row["model_prob_b"] = 1 - row["model_prob_a"] if row.get("model_prob_a") is not None else None
        match_rows.append(row)

    versions = _records_for_json(version_df)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "generated_at": generated_at,
        "summary": {
            "total_matches": len(df_all),
            "valid_matches": len(df),
            "settled": len(settled),
            "pending": len(pending),
            "other": len(other_results),
            "excluded": invalid_count,
            "excluded_reasons": excluded_reasons,
            "other_results": other_result_counts,
            "model_correct": model_correct,
            "bookie_correct": bookie_correct,
            "model_accuracy": overall_acc,
            "bookie_accuracy": bookie_acc,
            "brier": brier,
            "log_loss": log_loss,
        },
        "calibration_bins": calibration_bins,
        "calibration_summary": calibration_summary,
        "adaptive_calibration_bins": adaptive_calibration_bins,
        "adaptive_calibration_summary": adaptive_calibration_summary,
        "favourite_calibration_bins": favourite_calibration_bins,
        "favourite_calibration_summary": favourite_calibration_summary,
        "favourite_adaptive_bins": favourite_adaptive_bins,
        "favourite_adaptive_summary": favourite_adaptive_summary,
        "edge_stats": edge_stats,
        "biggest_upsets": biggest_upsets,
        "matches": match_rows,
        "versions": versions,
    }


def _load_shadow_report_template():
    template_path = Path(__file__).resolve().parent / "templates" / "shadow_ledger_report.html"
    with template_path.open("r", encoding="utf-8") as f:
        return f.read()


def render_shadow_report_html(context):
    data_json = json.dumps(context, ensure_ascii=False).replace("</", "<\\/")
    summary = context["summary"]
    fav_cal = context["favourite_calibration_summary"]
    fav_adaptive_cal = context["favourite_adaptive_summary"]
    edge = context["edge_stats"]

    def breakdown(items, label_key):
        if not items:
            return "none"
        parts = [f"{item[label_key]} {item['count']}" for item in items[:3]]
        remaining = sum(item["count"] for item in items[3:])
        if remaining:
            parts.append(f"other {remaining}")
        return "; ".join(parts)

    card_titles = {
        "Brier score": "Probability error; lower is better.",
        "Log loss": "Punishes confident misses; lower is better.",
        "Favourite calibration error": (
            "Average absolute gap between favourite win rate and model probability across 5% bins."
        ),
        "Favourite max miss": "Largest single 5% favourite-bin gap.",
        "Favourite bias": (
            "Signed gap: actual favourite wins minus expected; negative means overconfident."
        ),
        "Adaptive favourite error": (
            "Same average absolute gap, but with equal-count favourite bins."
        ),
        "Adaptive max miss": "Largest equal-count favourite-bin gap.",
    }

    def help_icon(title_text):
        if not title_text:
            return ""
        escaped = escape(title_text)
        return f'<button class="info" aria-label="{escaped}" title="{escaped}">?</button>'

    def card(label, value, note="", title=""):
        note_html = f"\n            <span>{escape(note)}</span>" if note else '\n            <span class="metric-note-placeholder" aria-hidden="true">&nbsp;</span>'
        title_text = title or card_titles.get(label, "")
        return f"""
        <div class="metric">
            <span class="metric-label">{escape(label)}{help_icon(title_text)}</span>
            <strong>{escape(value)}</strong>
            {note_html}
        </div>
        """

    cards = "\n".join(
        [
            card(
                "Eval-eligible matches",
                str(summary["valid_matches"]),
                f"Excluded {summary['excluded']} matches due to low sample size or roster anomalies",
                f"{summary['total_matches']} total matches. Excluded breakdown: {breakdown(summary['excluded_reasons'], 'reason')}",
            ),
            card(
                "Settled eval matches",
                str(summary["settled"]),
                f"{summary['pending']} pending; {summary['other']} forfeits",
                f"{summary['settled']} settled of {summary['valid_matches']} evaluation-eligible matches. Other results: {breakdown(summary['other_results'], 'result')}",
            ),
            card("Model favourite", _count_pct(summary["model_correct"], summary["settled"]), "latest snapshot per match"),
            card("Bookmaker favourite", _count_pct(summary["bookie_correct"], summary["settled"]), "latest available odds"),
            card("Brier score", _decimal(summary["brier"], 4)),
            card("Log loss", _decimal(summary["log_loss"], 4)),
            card("Favourite calibration error", _pct(fav_cal["ece"], 2)),
            card("Favourite max miss", _pct(fav_cal["mce"], 2)),
            card("Favourite bias", _pct(fav_cal["signed_bias"], 2)),
            card("Adaptive favourite error", _pct(fav_adaptive_cal["ece"], 2)),
            card("Adaptive max miss", _pct(fav_adaptive_cal["mce"], 2)),
            card("Actionable edge bets", str(edge["actionable_count"]), f"{edge['skipped_count']} skipped"),
        ]
    )

    replacements = {
        "__GENERATED_AT__": escape(context["generated_at"]),
        "__EXCLUDED_MATCHES__": str(summary["excluded"]),
        "__METRIC_CARDS__": cards,
        "__REPORT_DATA_JSON__": data_json,
    }
    html = _load_shadow_report_template()
    for placeholder, value in replacements.items():
        html = html.replace(placeholder, value)
    return html

def show_report(output_path: str = None, open_browser: bool = True):
    context = build_report_context()
    if context is None:
        print("Shadow ledger is empty.")
        return

    output_path = _report_output_path(output_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_shadow_report_html(context), encoding="utf-8")
    print(f"Shadow ledger HTML report saved to {output}")
    if open_browser:
        try:
            webbrowser.open(output.resolve().as_uri())
        except Exception as e:
            logger.warning(f"Failed to open report in browser: {e}")


def show_text_report():
    """Shows calibration analysis of resolved shadow bets."""
    conn = get_db()
    try:
        # Use each match's LATEST snapshot for analysis
        df = pd.read_sql_query(
            """
            SELECT m.match_url, m.team_a, m.team_b, m.result,
                   s.model_prob_a, s.best_bet, s.best_edge, s.version_id, s.valid_for_eval,
                   s.odds_a, s.odds_b, s.eval_exclusion_reason
            FROM matches m
            JOIN (
                SELECT match_url, MAX(id) as max_id
                FROM snapshots
                GROUP BY match_url
            ) latest ON m.match_url = latest.match_url
            JOIN snapshots s ON s.id = latest.max_id
            """,
            conn,
        )
    finally:
        conn.close()

    if df.empty:
        print("Shadow ledger is empty.")
        return

    df_all = df.copy()
    df = df[df["valid_for_eval"] == 1].copy()
    invalid_count = len(df_all) - len(df)
    
    settled = df[df["result"].isin(["team_a", "team_b"])].copy()
    pending = df[df["result"] == "Pending"].copy()
    other_results = df[~df["result"].isin(["team_a", "team_b", "Pending"])].copy()

    print(f"\n{'='*60}")
    print(f" SHADOW LEDGER CALIBRATION REPORT")
    print(f"{'='*60}")
    print(f" Total matches:    {len(df_all)}")
    print(f" Valid matches:    {len(df)} (Settled: {len(settled)}, Pending: {len(pending)}, Other: {len(other_results)})")
    if invalid_count > 0:
        reasons = df_all[df_all["valid_for_eval"] == 0]["eval_exclusion_reason"].fillna("unspecified")
        reason_text = ", ".join(f"{reason}: {count}" for reason, count in reasons.value_counts().items())
        print(f" Excluded matches: {invalid_count} ({reason_text})")
    print(f"{'='*60}")

    if settled.empty:
        print("\n No settled bets to analyze yet.")
        return

    # Model favourite accuracy
    settled["model_fav"] = settled["model_prob_a"].apply(
        lambda p: "team_a" if p >= 0.5 else "team_b"
    )
    settled["fav_correct"] = settled["model_fav"] == settled["result"]
    overall_acc = settled["fav_correct"].mean() * 100

    # Bookmaker favourite accuracy (how often the bookmaker gave favourite odds to the eventual winner)
    settled["bookmaker_fav"] = settled.apply(
        lambda r: "team_a" if r["odds_a"] < r["odds_b"] else "team_b", axis=1
    )
    settled["bookie_fav_correct"] = settled["bookmaker_fav"] == settled["result"]
    bookie_acc = settled["bookie_fav_correct"].mean() * 100

    # Print results with aligned columns
    n_total = len(settled)
    n_model = settled["fav_correct"].sum()
    n_bookie = settled["bookie_fav_correct"].sum()

    print(f"\n {'Model Favourite Accuracy:':<32} {n_model:>3}/{n_total} ({overall_acc:>5.1f}%)")
    print(f" {'Bookmaker Favourite Accuracy:':<32} {n_bookie:>3}/{n_total} ({bookie_acc:>5.1f}%)")

    # Edge-bucket analysis (Only count matches where we have a positive edge/actionable bet)
    has_edge = settled[(settled["best_edge"].notna()) & (settled["best_edge"] >= 0)].copy()
    no_edge_count = len(settled) - len(has_edge)

    if not has_edge.empty:
        has_edge["edge_bet_won"] = has_edge["best_bet"] == has_edge["result"]

        has_edge["bet_odds"] = has_edge.apply(
            lambda r: r["odds_a"] if r["best_bet"] == "team_a" else r["odds_b"], axis=1
        )
        has_edge["flat_profit"] = has_edge.apply(
            lambda r: (r["bet_odds"] - 1) if r["edge_bet_won"] else -1, axis=1
        )
        has_edge["conf_bet"] = has_edge["best_edge"].apply(lambda e: max(0, e))
        has_edge["conf_profit"] = has_edge.apply(
            lambda r: r["conf_bet"] * (r["bet_odds"] - 1) if r["edge_bet_won"] else -r["conf_bet"], axis=1
        )

        tot_flat_roi = (has_edge["flat_profit"].sum() / len(has_edge)) * 100
        tot_conf_inv = has_edge["conf_bet"].sum()
        tot_conf_roi = (has_edge["conf_profit"].sum() / tot_conf_inv * 100) if tot_conf_inv > 0 else 0.0

        p_str = " (1 unit per bet)"
        flat_profit_array = has_edge["flat_profit"].values
        if len(flat_profit_array) > 1:
            # We calculate p-value for the flat betting strategy return against a mean of 0
            _, p_val = ttest_1samp(flat_profit_array, 0, alternative='greater')
            if pd.notna(p_val):
                p_str = f" (p-val: {p_val:.3f}{'*' if p_val < 0.05 else ''})"

        print(f"\n{'-'*60}")
        print(f" Edge Betting Strategy Returns ({len(has_edge)} actionable bets)")
        if no_edge_count > 0:
            print(f" (Skipped {no_edge_count} matches with missing odds or negative edge)")
        print(f"\n Flat Betting Strategy ROI:       {tot_flat_roi:>+6.1f}%{p_str}")
        print(f" Confidence Betting Strategy ROI: {tot_conf_roi:>+6.1f}% (Units = edge %)")

        print(f"\n{'-'*60}")
        print(f" Edge Bucket Analysis (best edge side)")
        print(f" {'Bucket':>10} | {'W':>4} | {'L':>4} | {'Win%':>6} | {'Avg Edge':>9} | {'Flat ROI':>9} | {'Conf ROI':>9} | {'p-value':>7}")
        print(f" {'-'*10}-+-{'-'*4}-+-{'-'*4}-+-{'-'*6}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*7}")

        buckets = [(0, 2, "  <2%"), (2, 5, " 2-5%"), (5, 10, "5-10%"), (10, 999, " 10%+")]
        for lo, hi, label in buckets:
            bucket = has_edge[
                (has_edge["best_edge"] >= lo) & (has_edge["best_edge"] < hi)
            ]
            if not bucket.empty:
                w = bucket["edge_bet_won"].sum()
                l = len(bucket) - w
                wr = w / len(bucket) * 100
                avg_e = bucket["best_edge"].mean()
                flat_p = bucket["flat_profit"].sum()
                flat_roi = (flat_p / len(bucket)) * 100
                conf_p = bucket["conf_profit"].sum()
                conf_invested = bucket["conf_bet"].sum()
                conf_roi = (conf_p / conf_invested * 100) if conf_invested > 0 else 0.0
                
                p_val_str = "    -"
                flat_profit_array = bucket["flat_profit"].values
                if len(flat_profit_array) > 1:
                    _, p_val = ttest_1samp(flat_profit_array, 0, alternative='greater')
                    if pd.notna(p_val):
                        # Use an asterisk if statistically significant
                        p_val_str = f"{p_val:.3f}{'*' if p_val < 0.05 else ''}"

                print(f" {label:>10} | {w:>4} | {l:>4} | {wr:>5.1f}% | {avg_e:>+8.1f}% | {flat_roi:>+8.1f}% | {conf_roi:>+8.1f}% | {p_val_str:>7}")

    # Favourite vs underdog
    if has_edge is not None and not has_edge.empty:
        has_edge["bet_is_fav"] = has_edge.apply(
            lambda r: (r["best_bet"] == "team_a" and r["model_prob_a"] >= 0.5)
            or (r["best_bet"] == "team_b" and r["model_prob_a"] < 0.5),
            axis=1,
        )

        fav_bets = has_edge[has_edge["bet_is_fav"]]
        dog_bets = has_edge[~has_edge["bet_is_fav"]]

        print(f"\n{'-'*60}")
        print(f" Favourite vs Underdog (edge-side bets only)")

        if not fav_bets.empty:
            fw = fav_bets["edge_bet_won"].sum()
            flat_roi = (fav_bets["flat_profit"].sum() / len(fav_bets)) * 100
            conf_inv = fav_bets["conf_bet"].sum()
            conf_roi = (fav_bets["conf_profit"].sum() / conf_inv * 100) if conf_inv > 0 else 0.0
            print(f" Backing favourites:  {fw:>2}/{len(fav_bets):<2} ({fw/len(fav_bets)*100:>4.1f}%) | Flat ROI: {flat_roi:>+6.1f}% | Conf ROI: {conf_roi:>+6.1f}%")
        if not dog_bets.empty:
            dw = dog_bets["edge_bet_won"].sum()
            flat_roi = (dog_bets["flat_profit"].sum() / len(dog_bets)) * 100
            conf_inv = dog_bets["conf_bet"].sum()
            conf_roi = (dog_bets["conf_profit"].sum() / conf_inv * 100) if conf_inv > 0 else 0.0
            print(f" Backing underdogs:   {dw:>2}/{len(dog_bets):<2} ({dw/len(dog_bets)*100:>4.1f}%) | Flat ROI: {flat_roi:>+6.1f}% | Conf ROI: {conf_roi:>+6.1f}%")

    print(f"\n{'='*60}\n")


def show_list():
    """Shows all matches with their latest snapshot."""
    conn = get_db()
    try:
        df = pd.read_sql_query(
            """
            SELECT m.match_date, m.team_a, m.team_b, m.format,
                   s.model_prob_a, s.best_bet, s.best_edge, s.odds_a, s.odds_b,
                   s.odds_source, s.odds_book_count,
                   m.result, s.version_id, s.valid_for_eval, s.eval_exclusion_reason,
                   (SELECT COUNT(*) FROM snapshots WHERE match_url = m.match_url) as num_snapshots
            FROM matches m
            JOIN (
                SELECT match_url, MAX(id) as max_id
                FROM snapshots
                GROUP BY match_url
            ) latest ON m.match_url = latest.match_url
            JOIN snapshots s ON s.id = latest.max_id
            ORDER BY m.match_date, m.match_time
            """,
            conn,
        )
    finally:
        conn.close()

    if df.empty:
        print("Shadow ledger is empty.")
        return

    print("\n--- Shadow Ledger (Latest Snapshots) ---")
    print(df.to_string(index=False))
    total = len(df)
    pending = (df["result"] == "Pending").sum()
    print(f"\nTotal: {total} | Pending: {pending}")


def show_versions():
    """Shows all registered model versions."""
    conn = get_db()
    try:
        df = pd.read_sql_query(
            """
            SELECT v.version_id, v.trained_at, ROUND(v.test_brier_score, 4) as brier, ROUND(v.test_log_loss, 4) as logloss,
                   v.best_val_loss, v.epochs_run, v.num_features, v.architecture_hash,
                   (SELECT COUNT(DISTINCT s.match_url) FROM snapshots s WHERE s.version_id = v.version_id) as matches_predicted,
                   json_extract(v.data_stats_json, '$.total_maps') as training_maps
            FROM model_versions v
            ORDER BY v.trained_at DESC
            """,
            conn,
        )
    finally:
        conn.close()

    if df.empty:
        print("No model versions registered yet.")
        return

    print("\n--- Model Version History ---")
    print(df.to_string(index=False))


def show_odds_history(match_url: str):
    """Shows the full odds/prediction history for a specific match."""
    conn = get_db()
    try:
        match = conn.execute(
            "SELECT * FROM matches WHERE match_url = ?", (match_url,)
        ).fetchone()

        if not match:
            print(f"Match not found: {match_url}")
            return

        print(f"\n--- Odds History: {match['team_a']} vs {match['team_b']} ({match['format']}) ---")
        print(f"Result: {match['result']}\n")

        df = pd.read_sql_query(
            """
            SELECT timestamp, version_id, model_prob_a, odds_a, odds_b,
                   implied_prob_a, implied_prob_b, edge_a, edge_b,
                   best_bet, best_edge, odds_source, odds_book_count
            FROM snapshots
            WHERE match_url = ?
            ORDER BY timestamp
            """,
            conn,
            params=(match_url,),
        )
        print(df.to_string(index=False))

        raw_df = pd.read_sql_query(
            """
            SELECT bo.timestamp, bo.bookmaker, bo.market, bo.odds_a, bo.odds_b,
                   bo.overround
            FROM snapshot_bookmaker_odds bo
            JOIN snapshots s ON s.id = bo.snapshot_id
            WHERE s.match_url = ?
            ORDER BY bo.timestamp, bo.bookmaker
            """,
            conn,
            params=(match_url,),
        )
        if not raw_df.empty:
            print("\n--- Raw Bookmaker Odds ---")
            print(raw_df.to_string(index=False))
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Shadow Ledger - Model calibration and odds tracking"
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("refresh", help="Resolve pending shadow bets via HLTV")
    audit_parser = subparsers.add_parser("audit-rosters", help="Audit historical ledger matches for roster anomalies and participant changes")
    audit_parser.add_argument("--apply", action="store_true", help="Write roster exclusions to the shadow ledger")
    audit_parser.add_argument("--include-pending", action="store_true", help="Also audit matches that are still pending")
    report_parser = subparsers.add_parser("report", help="Generate interactive HTML calibration analysis")
    report_parser.add_argument("--output", help="HTML output path")
    report_parser.add_argument("--text", action="store_true", help="Print the legacy command-line report")
    report_parser.add_argument("--no-open", action="store_true", help="Do not open the HTML report in the default browser")
    subparsers.add_parser("list", help="Show all shadow bets (latest snapshot per match)")
    subparsers.add_parser("versions", help="Show model version history")

    odds_parser = subparsers.add_parser("odds", help="Show odds history for a match")
    odds_parser.add_argument("url", help="HLTV match URL")

    args = parser.parse_args()

    if args.command == "refresh":
        refresh_shadow()
    elif args.command == "audit-rosters":
        audit_roster_exclusions(apply_changes=args.apply, include_pending=args.include_pending)
    elif args.command == "report":
        if args.text:
            show_text_report()
        else:
            show_report(args.output, open_browser=not args.no_open)
    elif args.command == "list":
        show_list()
    elif args.command == "versions":
        show_versions()
    elif args.command == "odds":
        show_odds_history(args.url)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
