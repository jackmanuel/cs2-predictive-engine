"""Centralized SQLite Data Access Object (DAO) for canonical HLTV match data.

Stores core match metadata, vetoes, ranks, and slim map results in the `matches`
table while offloading heavy series/map `player_stats` payloads (~88% of raw
JSON volume) to a zlib-compressed `match_player_stats` table so routine pipeline
reads stay small and fast.
"""

from __future__ import annotations

import json
import re
import sqlite3
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import urlparse

from config import HLTV_MATCHES_DB, HLTV_MATCHES_FILE

MATCH_ID_RE = re.compile(r"/matches/(\d+)(?:/|$)")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS matches (
    url TEXT PRIMARY KEY,
    match_id INTEGER,
    date TEXT,
    start_unix_ms INTEGER,
    start_time_utc TEXT,
    team1 TEXT,
    team1_id INTEGER,
    team2 TEXT,
    team2_id INTEGER,
    event TEXT,
    event_id INTEGER,
    format TEXT,
    winner TEXT,
    score TEXT,
    is_finished INTEGER,
    error TEXT,
    scraped_at_utc TEXT,
    match_info TEXT,
    team_ranks TEXT,
    hltv_vetoes TEXT,
    hltv_maps TEXT
);

CREATE TABLE IF NOT EXISTS match_player_stats (
    url TEXT PRIMARY KEY,
    series_player_stats BLOB,
    map_player_stats BLOB,
    FOREIGN KEY (url) REFERENCES matches(url) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_matches_date ON matches(date);
CREATE INDEX IF NOT EXISTS idx_matches_match_id ON matches(match_id);
CREATE INDEX IF NOT EXISTS idx_matches_team1 ON matches(team1 COLLATE NOCASE, date);
CREATE INDEX IF NOT EXISTS idx_matches_team2 ON matches(team2 COLLATE NOCASE, date);
CREATE INDEX IF NOT EXISTS idx_matches_event_id ON matches(event_id);
"""

_JSON_SEPARATORS = (",", ":")
_SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}


def is_sqlite_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in _SQLITE_SUFFIXES


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_match_id(url: str | None) -> int | None:
    if not url:
        return None
    mt = MATCH_ID_RE.search(str(url))
    return int(mt.group(1)) if mt else None


def normalize_match_url(url: str | None) -> str:
    if not url:
        return ""
    parsed = urlparse(str(url).strip())
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{parsed.path.rstrip('/')}"
    return str(url).strip().rstrip("/")


def _compact_json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, separators=_JSON_SEPARATORS, ensure_ascii=False)


def _compress_json(value: Any) -> bytes | None:
    if value is None:
        return None
    raw = json.dumps(value, separators=_JSON_SEPARATORS, ensure_ascii=False).encode("utf-8")
    return zlib.compress(raw, level=6)


def _decompress_json(blob: bytes | None) -> Any:
    if blob is None:
        return None
    return json.loads(zlib.decompress(blob).decode("utf-8"))


def _extract_map_players(map_dict: dict[str, Any]) -> tuple[list[str], int]:
    """Extracts lightweight player names and count from a map dict."""
    if "player_stats" in map_dict and isinstance(map_dict["player_stats"], list):
        pstats = map_dict["player_stats"]
        seen: set[str] = set()
        players: list[str] = []
        for entry in pstats:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("player", "")).strip()
            norm = name.lower()
            if norm and norm not in seen:
                seen.add(norm)
                players.append(name)
        count = len(players) if players else len(pstats)
        return players, count

    existing_players = map_dict.get("players")
    if isinstance(existing_players, list):
        players = [str(p).strip() for p in existing_players if str(p).strip()]
        raw_count = map_dict.get("player_count")
        count = int(raw_count) if isinstance(raw_count, int) else len(players)
        return players, count

    return [], 0


def split_match_record(
    match: dict[str, Any],
    *,
    set_scraped_at: bool = False,
) -> tuple[tuple[Any, ...], tuple[Any, ...] | None]:
    """Splits a match dict into a `matches` row tuple and optional `match_player_stats` tuple."""
    url = match.get("url")
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Match record is missing a valid 'url'")

    match_id = match.get("match_id")
    if match_id is None:
        match_id = extract_match_id(url)

    scraped_at = match.get("scraped_at_utc")
    if set_scraped_at and not scraped_at:
        scraped_at = utc_now_iso()

    is_finished_raw = match.get("is_finished")
    is_finished = None if is_finished_raw is None else (1 if is_finished_raw else 0)

    raw_maps = match.get("hltv_maps")
    slim_maps = None
    map_player_stats_list: list[Any] | None = None
    has_map_pstats = False

    if isinstance(raw_maps, list):
        slim_maps = []
        extracted_map_stats: list[Any] = []
        for m in raw_maps:
            if not isinstance(m, dict):
                slim_maps.append(m)
                extracted_map_stats.append(None)
                continue
            slim_m = {k: v for k, v in m.items() if k != "player_stats"}
            players, player_count = _extract_map_players(m)
            if players or player_count or "player_stats" in m:
                slim_m["players"] = players
                slim_m["player_count"] = player_count
            slim_maps.append(slim_m)
            if "player_stats" in m and m["player_stats"] is not None:
                has_map_pstats = True
                extracted_map_stats.append(m["player_stats"])
            else:
                extracted_map_stats.append(None)
        if has_map_pstats:
            map_player_stats_list = extracted_map_stats

    series_pstats = match.get("player_stats")
    has_series_pstats = series_pstats is not None

    match_row = (
        url,
        match_id,
        match.get("date"),
        match.get("start_unix_ms"),
        match.get("start_time_utc"),
        match.get("team1"),
        match.get("team1_id"),
        match.get("team2"),
        match.get("team2_id"),
        match.get("event"),
        match.get("event_id"),
        match.get("format"),
        match.get("winner"),
        match.get("score"),
        is_finished,
        match.get("error"),
        scraped_at,
        _compact_json(match.get("match_info")) if "match_info" in match else None,
        _compact_json(match.get("team_ranks")) if "team_ranks" in match else None,
        _compact_json(match.get("hltv_vetoes")) if "hltv_vetoes" in match else None,
        _compact_json(slim_maps) if slim_maps is not None else None,
    )

    pstats_row = None
    if has_series_pstats or has_map_pstats:
        pstats_row = (
            url,
            _compress_json(series_pstats) if has_series_pstats else None,
            _compress_json(map_player_stats_list) if has_map_pstats else None,
        )

    return match_row, pstats_row


def _row_to_match_dict(
    row: tuple[Any, ...],
    series_pstats_blob: bytes | None = None,
    map_pstats_blob: bytes | None = None,
) -> dict[str, Any]:
    (
        url,
        match_id,
        date_str,
        start_unix_ms,
        start_time_utc,
        team1,
        team1_id,
        team2,
        team2_id,
        event,
        event_id,
        fmt,
        winner,
        score,
        is_finished,
        error,
        scraped_at_utc,
        match_info_json,
        team_ranks_json,
        hltv_vetoes_json,
        hltv_maps_json,
    ) = row

    record: dict[str, Any] = {
        "url": url,
        "date": date_str,
        "team1": team1,
        "team2": team2,
    }
    if match_id is not None:
        record["match_id"] = match_id
    if start_unix_ms is not None:
        record["start_unix_ms"] = start_unix_ms
    if start_time_utc is not None:
        record["start_time_utc"] = start_time_utc
    if team1_id is not None:
        record["team1_id"] = team1_id
    if team2_id is not None:
        record["team2_id"] = team2_id
    if event is not None:
        record["event"] = event
    if event_id is not None:
        record["event_id"] = event_id
    if fmt is not None:
        record["format"] = fmt
    if winner is not None:
        record["winner"] = winner
    if score is not None:
        record["score"] = score
    if is_finished is not None:
        record["is_finished"] = bool(is_finished)
    if error is not None:
        record["error"] = error
    if scraped_at_utc is not None:
        record["scraped_at_utc"] = scraped_at_utc
    if match_info_json is not None:
        record["match_info"] = json.loads(match_info_json)
    if team_ranks_json is not None:
        record["team_ranks"] = json.loads(team_ranks_json)
    if hltv_vetoes_json is not None:
        record["hltv_vetoes"] = json.loads(hltv_vetoes_json)
    if hltv_maps_json is not None:
        maps = json.loads(hltv_maps_json)
        if map_pstats_blob is not None:
            map_pstats_list = _decompress_json(map_pstats_blob)
            if isinstance(map_pstats_list, list):
                for m, ps in zip(maps, map_pstats_list):
                    if isinstance(m, dict) and ps is not None:
                        m["player_stats"] = ps
        record["hltv_maps"] = maps
    if series_pstats_blob is not None:
        record["player_stats"] = _decompress_json(series_pstats_blob)

    return record


def is_played_raw_map(map_data: dict[str, Any]) -> bool:
    score1 = str(map_data.get("team1_score", "")).strip()
    score2 = str(map_data.get("team2_score", "")).strip()
    return bool(score1 and score2 and score1 != "-" and score2 != "-")


class MatchStore:
    """SQLite DAO for canonical HLTV match storage."""

    def __init__(self, db_path: str | Path = HLTV_MATCHES_DB):
        self.db_path = Path(db_path)

    def _connect(self, *, readonly: bool = False) -> sqlite3.Connection:
        if readonly:
            if not self.db_path.exists():
                raise FileNotFoundError(f"Canonical match database not found: {self.db_path}")
            conn = sqlite3.connect(
                f"file:{self.db_path.as_posix()}?mode=ro",
                uri=True,
                timeout=15.0,
            )
            conn.execute("PRAGMA busy_timeout=15000;")
            return conn

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def validate_readable(self) -> None:
        """Verifies an existing database is a valid MatchStore SQLite DB."""
        if not self.db_path.exists():
            if self.db_path.is_symlink():
                raise ValueError(f"Canonical data link {self.db_path} has no target")
            return
        try:
            with self._connect(readonly=True) as conn:
                tables = {
                    row[0]
                    for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                if "matches" not in tables:
                    raise ValueError("missing required 'matches' table")
                conn.execute("SELECT url FROM matches LIMIT 1").fetchall()
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise ValueError(
                f"Cannot read canonical data at {self.db_path}. Repair or restore the file before retrying. {exc}"
            ) from exc

    def count(self) -> int:
        if not self.db_path.exists():
            return 0
        with self._connect(readonly=True) as conn:
            row = conn.execute("SELECT COUNT(*) FROM matches").fetchone()
            return int(row[0]) if row else 0

    def get_stored_url_status(self) -> dict[str, bool]:
        """Returns {url: has_error} for all stored matches without loading payloads."""
        if not self.db_path.exists():
            return {}
        with self._connect(readonly=True) as conn:
            return {
                url: (error is not None)
                for url, error in conn.execute("SELECT url, error FROM matches")
            }

    def upsert_match(self, match: dict[str, Any], *, set_scraped_at: bool = False) -> None:
        self.upsert_matches([match], set_scraped_at=set_scraped_at)

    def upsert_matches(
        self,
        matches: Iterable[dict[str, Any]],
        *,
        set_scraped_at: bool = False,
    ) -> int:
        match_rows: list[tuple[Any, ...]] = []
        pstats_rows: list[tuple[Any, ...]] = []
        clear_pstats_urls: list[tuple[str]] = []

        for m in matches:
            m_row, p_row = split_match_record(m, set_scraped_at=set_scraped_at)
            match_rows.append(m_row)
            if p_row is not None:
                pstats_rows.append(p_row)
            else:
                clear_pstats_urls.append((m_row[0],))

        if not match_rows:
            return 0

        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.executemany(
                """
                INSERT INTO matches (
                    url, match_id, date, start_unix_ms, start_time_utc,
                    team1, team1_id, team2, team2_id, event, event_id,
                    format, winner, score, is_finished, error, scraped_at_utc,
                    match_info, team_ranks, hltv_vetoes, hltv_maps
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(url) DO UPDATE SET
                    match_id=excluded.match_id,
                    date=excluded.date,
                    start_unix_ms=excluded.start_unix_ms,
                    start_time_utc=excluded.start_time_utc,
                    team1=excluded.team1,
                    team1_id=excluded.team1_id,
                    team2=excluded.team2,
                    team2_id=excluded.team2_id,
                    event=excluded.event,
                    event_id=excluded.event_id,
                    format=excluded.format,
                    winner=excluded.winner,
                    score=excluded.score,
                    is_finished=excluded.is_finished,
                    error=excluded.error,
                    scraped_at_utc=excluded.scraped_at_utc,
                    match_info=excluded.match_info,
                    team_ranks=excluded.team_ranks,
                    hltv_vetoes=excluded.hltv_vetoes,
                    hltv_maps=excluded.hltv_maps
                """,
                match_rows,
            )
            if pstats_rows:
                conn.executemany(
                    """
                    INSERT INTO match_player_stats (url, series_player_stats, map_player_stats)
                    VALUES (?, ?, ?)
                    ON CONFLICT(url) DO UPDATE SET
                        series_player_stats=excluded.series_player_stats,
                        map_player_stats=excluded.map_player_stats
                    """,
                    pstats_rows,
                )
            if clear_pstats_urls:
                conn.executemany(
                    "DELETE FROM match_player_stats WHERE url = ?",
                    clear_pstats_urls,
                )
        return len(match_rows)

    def get_match_by_url(
        self,
        url: str,
        *,
        include_player_stats: bool = False,
    ) -> dict[str, Any] | None:
        results = self.get_matches_by_urls([url], include_player_stats=include_player_stats)
        return results.get(normalize_match_url(url))

    def get_matches_by_urls(
        self,
        urls: Iterable[str],
        *,
        include_player_stats: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Returns {normalized_url: match_dict} for the requested URLs using indexed lookups."""
        if not self.db_path.exists():
            return {}

        url_list = [str(u).strip() for u in urls if u]
        if not url_list:
            return {}

        # Match by both exact URL and match_id (handles slug/scheme/trailing-slash differences)
        norm_targets = {normalize_match_url(u) for u in url_list}
        match_ids = sorted({mid for u in url_list if (mid := extract_match_id(u)) is not None})

        results: dict[str, dict[str, Any]] = {}
        with self._connect(readonly=True) as conn:
            select_prefix = (
                "SELECT m.*, p.series_player_stats, p.map_player_stats "
                "FROM matches m LEFT JOIN match_player_stats p ON m.url = p.url"
                if include_player_stats
                else "SELECT m.* FROM matches m"
            )

            # Query in chunks to stay well under SQLite variable limit
            chunk_size = 400
            unique_urls = sorted(set(url_list) | norm_targets)
            for i in range(0, len(unique_urls), chunk_size):
                chunk = unique_urls[i : i + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                for row in conn.execute(f"{select_prefix} WHERE m.url IN ({placeholders})", chunk):
                    rec = (
                        _row_to_match_dict(row[:-2], row[-2], row[-1])
                        if include_player_stats
                        else _row_to_match_dict(row)
                    )
                    results[normalize_match_url(rec["url"])] = rec

            # Fallback lookup by numeric match_id for any URL whose slug/casing differed
            missing_ids = [
                mid
                for mid in match_ids
                if not any(rec.get("match_id") == mid for rec in results.values())
            ]
            for i in range(0, len(missing_ids), chunk_size):
                chunk = missing_ids[i : i + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                for row in conn.execute(f"{select_prefix} WHERE m.match_id IN ({placeholders})", chunk):
                    rec = (
                        _row_to_match_dict(row[:-2], row[-2], row[-1])
                        if include_player_stats
                        else _row_to_match_dict(row)
                    )
                    norm = normalize_match_url(rec["url"])
                    results[norm] = rec
                    for u in url_list:
                        if extract_match_id(u) == rec.get("match_id"):
                            results[normalize_match_url(u)] = rec

        return results

    def get_team_veto_matches(
        self,
        team_name: str,
        *,
        since_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fast indexed lookup for veto_sim.py ban history."""
        if not self.db_path.exists():
            return []

        team_clean = str(team_name or "").strip()
        if not team_clean:
            return []

        params: list[Any] = [team_clean, team_clean]
        date_clause = ""
        if since_date:
            date_clause = " AND date >= ?"
            params.append(str(since_date)[:10])

        sql = (
            "SELECT url, date, team1, team2, format, match_info, hltv_vetoes, hltv_maps "
            "FROM matches "
            f"WHERE (team1 = ? COLLATE NOCASE OR team2 = ? COLLATE NOCASE){date_clause}"
        )

        out: list[dict[str, Any]] = []
        with self._connect(readonly=True) as conn:
            for url, dt, t1, t2, fmt, info_j, vetoes_j, maps_j in conn.execute(sql, params):
                rec: dict[str, Any] = {
                    "url": url,
                    "date": dt,
                    "team1": t1,
                    "team2": t2,
                    "format": fmt,
                }
                if info_j is not None:
                    rec["match_info"] = json.loads(info_j)
                if vetoes_j is not None:
                    rec["hltv_vetoes"] = json.loads(vetoes_j)
                if maps_j is not None:
                    rec["hltv_maps"] = json.loads(maps_j)
                out.append(rec)
        return out

    def count_played_maps_since(self, since_dt: datetime) -> int:
        """Counts played maps strictly after `since_dt` using the date index."""
        if not self.db_path.exists():
            return 0

        since_date_str = since_dt.strftime("%Y-%m-%d")
        total = 0
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                "SELECT date, start_time_utc, hltv_maps FROM matches "
                "WHERE date >= ? AND hltv_maps IS NOT NULL",
                (since_date_str,),
            )
            for date_str, start_time_utc, maps_json in rows:
                match_dt = _parse_match_datetime(start_time_utc or date_str)
                if match_dt is None or match_dt <= since_dt:
                    continue
                maps = json.loads(maps_json)
                if isinstance(maps, list):
                    total += sum(1 for mp in maps if isinstance(mp, dict) and is_played_raw_map(mp))
        return total

    def iter_matches(
        self,
        *,
        include_player_stats: bool = False,
        since_date: str | None = None,
        exclude_errors: bool = False,
    ) -> Iterator[dict[str, Any]]:
        if not self.db_path.exists():
            return

        clauses: list[str] = []
        params: list[Any] = []
        if since_date:
            clauses.append("m.date >= ?")
            params.append(str(since_date)[:10])
        if exclude_errors:
            clauses.append("m.error IS NULL")

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        if include_player_stats:
            sql = (
                "SELECT m.*, p.series_player_stats, p.map_player_stats "
                f"FROM matches m LEFT JOIN match_player_stats p ON m.url = p.url{where_sql}"
            )
        else:
            sql = f"SELECT m.* FROM matches m{where_sql}"

        with self._connect(readonly=True) as conn:
            cursor = conn.execute(sql, params)
            for row in cursor:
                if include_player_stats:
                    yield _row_to_match_dict(row[:-2], row[-2], row[-1])
                else:
                    yield _row_to_match_dict(row)

    def load_all_matches(
        self,
        *,
        include_player_stats: bool = False,
        since_date: str | None = None,
        exclude_errors: bool = False,
    ) -> list[dict[str, Any]]:
        return list(
            self.iter_matches(
                include_player_stats=include_player_stats,
                since_date=since_date,
                exclude_errors=exclude_errors,
            )
        )


def _parse_match_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return parsed.replace(tzinfo=None)


def resolve_canonical_path(path: str | Path | None = None) -> Path:
    """Resolves the canonical data path, preferring SQLite DB over legacy JSON."""
    if path is not None:
        return Path(path)
    if HLTV_MATCHES_DB.exists():
        return HLTV_MATCHES_DB
    return HLTV_MATCHES_FILE


def load_canonical_matches(
    path: str | Path | None = None,
    *,
    include_player_stats: bool = False,
    since_date: str | None = None,
    exclude_errors: bool = False,
) -> list[dict[str, Any]]:
    """Loads matches from either the SQLite MatchStore or a legacy JSON file."""
    resolved = resolve_canonical_path(path)
    if not resolved.exists():
        return []

    if is_sqlite_path(resolved):
        return MatchStore(resolved).load_all_matches(
            include_player_stats=include_player_stats,
            since_date=since_date,
            exclude_errors=exclude_errors,
        )

    with resolved.open("r", encoding="utf-8") as f:
        data = json.load(f)
    matches = data if isinstance(data, list) else [data]
    if since_date:
        cutoff = str(since_date)[:10]
        matches = [m for m in matches if isinstance(m, dict) and (m.get("date") or "") >= cutoff]
    if exclude_errors:
        matches = [m for m in matches if isinstance(m, dict) and "error" not in m]
    return matches
