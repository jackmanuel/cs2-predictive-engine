import json
from datetime import datetime, timezone

from ingestion.hltv_client import HLTVClient
from ingestion.match_store import MatchStore, load_canonical_matches
from model.veto_sim import load_team_ban_history
from processing.clean import get_nonstandard_roster_exclusion_reason
from scripts.migrate_json_to_sqlite import migrate_json_to_sqlite


def _sample_match(
    match_id: int = 2401198,
    date: str = "2026-12-18",
    team1: str = "Envy",
    team2: str = "WBT",
    player_count: int = 10,
):
    map_players = [{"player": f"Player{i}", "k-d": "15-12"} for i in range(player_count)]
    return {
        "url": f"https://www.hltv.org/matches/{match_id}/{team1.lower()}-vs-{team2.lower()}",
        "date": date,
        "start_unix_ms": 1797618600000,
        "start_time_utc": "2026-12-18T18:30:00Z",
        "team1": team1,
        "team1_id": 5991,
        "team2": team2,
        "team2_id": 12345,
        "event": "DraculaN Season 8",
        "event_id": 8888,
        "format": "bo3",
        "winner": team2,
        "score": "1-2",
        "is_finished": True,
        "match_info": ["Best of 3 (LAN)"],
        "team_ranks": {team1: {"world_rank": "#37"}, team2: {"world_rank": "#50"}},
        "hltv_vetoes": [
            f"1. {team2} removed Inferno",
            f"2. {team1} removed Mirage",
            f"3. {team2} picked Anubis",
            f"4. {team1} picked Ancient",
            f"5. {team1} removed Dust2",
            f"6. {team2} removed Nuke",
            "7. Overpass was left over",
        ],
        "hltv_maps": [
            {
                "map_name": "Anubis",
                "team1": team1,
                "team1_score": "4",
                "team2": team2,
                "team2_score": "13",
                "round_history": "TTTTTTTTTTTT",
                "player_stats": map_players,
            }
        ],
        "player_stats": [{team1.lower(): "Player0", "k-d": "20-18"}],
    }


def test_match_store_split_and_round_trip(tmp_path):
    db_path = tmp_path / "hltv_matches.db"
    store = MatchStore(db_path)
    sample = _sample_match()
    store.upsert_match(sample, set_scraped_at=True)

    assert store.count() == 1
    status = store.get_stored_url_status()
    assert status == {sample["url"]: False}

    # Slim load omits heavy player_stats but preserves lightweight players list & metadata
    slim = store.get_match_by_url(sample["url"], include_player_stats=False)
    assert slim is not None
    assert slim["match_id"] == 2401198
    assert slim["team1_id"] == 5991
    assert slim["team2_id"] == 12345
    assert slim["event_id"] == 8888
    assert slim["start_unix_ms"] == 1797618600000
    assert slim["start_time_utc"] == "2026-12-18T18:30:00Z"
    assert slim["scraped_at_utc"].endswith("Z")
    assert "player_stats" not in slim
    assert "player_stats" not in slim["hltv_maps"][0]
    assert slim["hltv_maps"][0]["player_count"] == 10
    assert len(slim["hltv_maps"][0]["players"]) == 10
    assert get_nonstandard_roster_exclusion_reason(slim) is None

    # Full load rehydrates series and per-map player_stats from match_player_stats
    full = store.get_match_by_url(sample["url"], include_player_stats=True)
    assert full["player_stats"] == sample["player_stats"]
    assert full["hltv_maps"][0]["player_stats"] == sample["hltv_maps"][0]["player_stats"]


def test_nonstandard_roster_check_with_slim_players(tmp_path):
    db_path = tmp_path / "hltv_matches.db"
    store = MatchStore(db_path)
    store.upsert_match(_sample_match(player_count=11))

    slim = store.load_all_matches(include_player_stats=False)[0]
    reason = get_nonstandard_roster_exclusion_reason(slim)
    assert reason is not None
    assert "11 players" in reason


def test_indexed_veto_and_map_count_queries(tmp_path):
    db_path = tmp_path / "hltv_matches.db"
    store = MatchStore(db_path)
    store.upsert_matches([
        _sample_match(match_id=1, date="2026-10-01", team1="Envy", team2="WBT"),
        _sample_match(match_id=2, date="2026-12-15", team1="Envy", team2="WBT"),
    ])

    ban_hist = load_team_ban_history("ENVY", cutoff=datetime(2026, 11, 1, tzinfo=timezone.utc), raw_path=db_path)
    assert ban_hist["series"] == 1
    assert ban_hist["team_ban_counts"]["Mirage"] == 1

    count = store.count_played_maps_since(datetime(2026, 11, 1))
    assert count == 1


def test_migrate_json_to_sqlite_deduplicates(tmp_path):
    src_json = tmp_path / "hltv_matches.json"
    dst_db = tmp_path / "hltv_matches.db"
    good = _sample_match(match_id=100)
    bad_dup = {**good, "error": "timeout"}
    src_json.write_text(json.dumps([bad_dup, good]), encoding="utf-8")

    stats = migrate_json_to_sqlite(src_json, dst_db)
    assert stats["source_records"] == 2
    assert stats["unique_written"] == 1
    assert stats["duplicates_collapsed"] == 1

    loaded = load_canonical_matches(dst_db)
    assert len(loaded) == 1
    assert "error" not in loaded[0]


def test_hltv_client_extracts_utc_start_time_and_ids(monkeypatch):
    class Driver:
        page_source = """
        <html><body>
          <div class="date" data-unix="1797618600000">18th of December 2026</div>
          <div class="team1-gradient"><a href="/team/5991/envy"><div class="teamName">Envy</div></a><div class="won">2</div></div>
          <div class="team2-gradient"><a href="/team/12345/wbt"><div class="teamName">WBT</div></a><div class="lost">1</div></div>
          <div class="event text-ellipsis"><a href="/events/8888/draculan">DraculaN</a></div>
          <div class="preformatted-text">Best of 3 (LAN)</div>
        </body></html>
        """

        def get(self, url):
            pass

    client = HLTVClient()
    client.driver = Driver()
    monkeypatch.setattr(client, "_wait_for_cloudflare", lambda: None)
    monkeypatch.setattr("ingestion.hltv_client.time.sleep", lambda _: None)

    details = client.fetch_match_details("https://www.hltv.org/matches/2401198/envy-vs-wbt")
    meta = details["metadata"]
    assert meta["match_id"] == 2401198
    assert meta["start_unix_ms"] == 1797618600000
    assert meta["start_time_utc"] == "2026-12-18T18:30:00Z"
    assert meta["team1_id"] == 5991
    assert meta["team2_id"] == 12345
    assert meta["event_id"] == 8888
