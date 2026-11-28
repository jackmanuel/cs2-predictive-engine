import json
from http import HTTPStatus
from types import SimpleNamespace

import pytest
from bs4 import BeautifulSoup

import dashboard_server
from ingestion import hltv_client


SINGAPORE_URL = "https://liquipedia.net/counterstrike/PGL/2026/Singapore"
SINGAPORE_STAGE_URLS = [f"{SINGAPORE_URL}/Stage_{stage}" for stage in range(1, 4)]


@pytest.fixture
def saved_links_path(monkeypatch, tmp_path):
    path = tmp_path / "data" / "liquipedia_links.json"
    monkeypatch.setattr(dashboard_server, "LIQUIPEDIA_LINKS_PATH", path)
    return path


@pytest.fixture
def event_alias_file(monkeypatch, tmp_path):
    alias_file = tmp_path / "liquipedia_team_aliases.csv"
    alias_file.write_text(
        "event_path,alias,team\n"
        "/counterstrike/PGL/2026/Singapore,GOSH,BC.Game\n"
        "/counterstrike/PGL/2026/Singapore,PVISION,PARIVISION\n"
        "/counterstrike/PGL/2026/Singapore,DENDELE CS,DENDELE\n"
        "/counterstrike/PGL/2026/Singapore,The One,1win\n"
        "/counterstrike/PGL/2026/Singapore,BB,BETBOOM\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(dashboard_server, "LIQUIPEDIA_ALIASES_PATH", alias_file)


def matchlist(title, matches):
    rows = []
    for left, right in matches:
        rows.append(
            '<div class="brkts-matchlist-match">'
            f'<div class="brkts-matchlist-opponent"><span class="team-template-text">{left}</span></div>'
            '<div class="brkts-matchlist-score"></div>'
            f'<div class="brkts-matchlist-opponent"><span class="team-template-text">{right}</span></div>'
            '<div class="brkts-popup">Match details</div>'
            '</div>'
        )
    return (
        '<div class="general-collapsible brkts-matchlist">'
        f'<div class="brkts-matchlist-title"><b>{title}</b><button>Hide</button></div>'
        '<div class="brkts-matchlist-collapse-area">'
        '<div class="brkts-matchlist-date">November 24, 2026</div>'
        f'{"".join(rows)}</div></div>'
    )


def test_import_uses_round_one_match_rows_in_simulator_seed_order(
    monkeypatch, tmp_path, event_alias_file, saved_links_path
):
    matches = [
        ("HEROIC", "Imperial"),
        ("9z", "LVG"),
        ("NIP", "M80"),
        ("100T", "CW"),
        ('<a title="PVISION">PV</a>', "DENDELE CS"),
        ("Liquid", "GOSH"),
        ("FaZe", "Wildcard"),
        ("EF", "FLY"),
    ]
    html = matchlist("Round 2 Matches", [("Other A", "Other B")] * 8)
    html += matchlist("Round 1 Matches", matches) + '<table class="swisstable"></table>'
    requested_urls = []
    driver = SimpleNamespace(get=requested_urls.append, page_source=html)
    client = SimpleNamespace(driver=driver, start=lambda: None, stop=lambda: None)
    monkeypatch.setattr(hltv_client, "HLTVClient", lambda: client)
    monkeypatch.setattr(dashboard_server.time, "sleep", lambda _: None)
    monkeypatch.setattr(dashboard_server, "CLEAN_MAPS_PATH", tmp_path / "missing.parquet")

    url = f"{SINGAPORE_URL}/Stage_1"
    payload, status = dashboard_server.liquipedia_event_teams_payload({"url": url})

    assert requested_urls == [url]
    assert status == HTTPStatus.OK
    assert payload["cached"] is False
    assert payload["saved_links"] == SINGAPORE_STAGE_URLS
    assert payload["cached_links"] == [url]
    assert dashboard_server.load_liquipedia_links() == SINGAPORE_STAGE_URLS
    teams = payload["teams"]
    assert list(zip(teams[:8], teams[8:])) == [
        ("HEROIC", "Imperial"),
        ("9z", "Lynn Vision"),
        ("Ninjas in Pyjamas", "M80"),
        ("100 Thieves", "Chinggis Warriors"),
        ("PARIVISION", "DENDELE"),
        ("Liquid", "BC.Game"),
        ("FaZe", "Wildcard"),
        ("Eternal Fire", "FlyQuest"),
    ]

    cached_payload, cached_status = dashboard_server.liquipedia_event_teams_payload({"url": url})
    assert cached_status == HTTPStatus.OK
    assert cached_payload["cached"] is True
    assert cached_payload["teams"] == teams
    assert cached_payload["saved_links"] == SINGAPORE_STAGE_URLS
    assert cached_payload["cached_links"] == [url]
    assert requested_urls == [url]

    trailing_payload, trailing_status = dashboard_server.liquipedia_event_teams_payload({"url": f"{url}/"})
    assert trailing_status == HTTPStatus.OK
    assert trailing_payload["cached"] is True
    assert trailing_payload["teams"] == teams
    assert requested_urls == [url]

    refreshed_payload, refreshed_status = dashboard_server.liquipedia_event_teams_payload({"url": url, "refresh": True})
    assert refreshed_status == HTTPStatus.OK
    assert refreshed_payload["cached"] is False
    assert refreshed_payload["teams"] == teams
    assert requested_urls == [url, url]


def test_removing_saved_link_clears_its_cached_matchups(saved_links_path):
    stage_one, stage_two, _ = SINGAPORE_STAGE_URLS
    stage_one_teams = [f"Stage 1 Team {i}" for i in range(1, 17)]
    stage_two_teams = [f"Stage 2 Team {i}" for i in range(1, 17)]

    dashboard_server.save_liquipedia_link(stage_one, teams=stage_one_teams)
    dashboard_server.save_liquipedia_link(stage_two, teams=stage_two_teams)

    links, matchups = dashboard_server.load_liquipedia_cache()
    assert links == SINGAPORE_STAGE_URLS
    assert matchups == {stage_one: stage_one_teams, stage_two: stage_two_teams}

    dashboard_server.remove_liquipedia_link(stage_one)
    links, matchups = dashboard_server.load_liquipedia_cache()
    assert stage_one not in links
    assert stage_one not in matchups
    assert matchups == {stage_two: stage_two_teams}


def test_invalid_cached_matchups_are_ignored(saved_links_path):
    stage_one = SINGAPORE_STAGE_URLS[0]
    saved_links_path.parent.mkdir(parents=True, exist_ok=True)
    saved_links_path.write_text(
        json.dumps({"links": [stage_one], "matchups": {stage_one: ["Only Two", "Teams"]}}),
        encoding="utf-8",
    )

    links, matchups = dashboard_server.load_liquipedia_cache()
    assert links == [stage_one]
    assert matchups == {}


def test_saved_links_remember_stages_without_duplicates(saved_links_path):
    assert dashboard_server.load_liquipedia_links() == []
    for url in [*SINGAPORE_STAGE_URLS, SINGAPORE_STAGE_URLS[0]]:
        dashboard_server.save_liquipedia_link(url)

    assert dashboard_server.load_liquipedia_links() == SINGAPORE_STAGE_URLS


def test_removal_keeps_other_shortcuts_from_older_caches(saved_links_path):
    stage_one, stage_two, stage_three = SINGAPORE_STAGE_URLS
    other_event = "https://liquipedia.net/counterstrike/An_Event"
    saved_links_path.parent.mkdir()
    saved_links_path.write_text(json.dumps([stage_one, other_event]), encoding="utf-8")

    assert dashboard_server.load_liquipedia_links() == [*SINGAPORE_STAGE_URLS, other_event]
    remaining_links = [stage_one, stage_three, other_event]
    assert dashboard_server.remove_liquipedia_link(stage_two) == remaining_links
    assert dashboard_server.load_liquipedia_links() == remaining_links
    assert dashboard_server.remove_liquipedia_link(stage_two) == remaining_links
    assert dashboard_server.save_liquipedia_link(stage_three) == remaining_links

    assert dashboard_server.save_liquipedia_link(stage_two) == [*SINGAPORE_STAGE_URLS, other_event]


def test_invalid_links_are_not_saved(saved_links_path):
    payload, status = dashboard_server.liquipedia_event_teams_payload({
        "url": "https://example.com/liquipedia.net/counterstrike/PGL/2026/Singapore/Stage_1",
    })

    assert status == HTTPStatus.BAD_REQUEST
    assert "Invalid Liquipedia event URL" in payload["error"]
    assert not saved_links_path.exists()


@pytest.mark.parametrize(
    ("stage", "invites", "expected"),
    [
        (
            2,
            ["FUT", "Nemiga", "G2", "The One", "NAVI", "Astralis", "MongolZ", "MIBR"],
            ["FUT", "Nemiga", "G2", "1win", "Natus Vincere", "Astralis", "The MongolZ", "MIBR"],
        ),
        (
            3,
            ["MOUZ", "Vitality", "FURIA", "Aurora", "Spirit", '<a title="BB Team">BB</a>', "Falcons", "Legacy"],
            ["MOUZ", "Vitality", "FURIA", "Aurora", "Spirit", "BetBoom", "Falcons", "Legacy"],
        ),
    ],
)
def test_import_resolves_later_stage_invites(stage, invites, expected, event_alias_file):
    qualifiers = [f"Qualifier {seed}" for seed in range(1, 9)]
    soup = BeautifulSoup(matchlist("Round 1 Matches", zip(invites, qualifiers)), "html.parser")
    aliases = dashboard_server._load_liquipedia_event_aliases(f"{SINGAPORE_URL}/Stage_{stage}")

    assert dashboard_server._liquipedia_round_one_seeds(soup, {"BetBoom"}, aliases) == expected + qualifiers


def test_local_aliases_only_apply_to_the_configured_event(event_alias_file):
    assert dashboard_server._load_liquipedia_event_aliases(f"{SINGAPORE_URL}_Qualifiers/Stage_1") == {}


@pytest.mark.parametrize("label", ['<a title="1w Team">1W</a>', '<a title="1w Team">The One</a>', "1W"])
def test_import_maps_liquipedia_1w_team_to_hltv_1win(label):
    teams = [f"Team {seed}" for seed in range(1, 16)]
    soup = BeautifulSoup(matchlist("Round 1 Matches", zip([label, *teams[:7]], teams[7:])), "html.parser")

    assert dashboard_server._liquipedia_round_one_seeds(soup, {"1win"})[0] == "1win"


def test_cached_matchups_pick_up_alias_fixes(event_alias_file, saved_links_path):
    stage_two = SINGAPORE_STAGE_URLS[1]
    stale_teams = ["1w Team", *(f"Team {seed}" for seed in range(2, 17))]
    dashboard_server.save_liquipedia_link(stage_two, teams=stale_teams)

    payload, status = dashboard_server.liquipedia_event_teams_payload({"url": stage_two})

    assert status == HTTPStatus.OK
    assert payload["cached"] is True
    assert payload["teams"] == ["1win", *stale_teams[1:]]


@pytest.mark.parametrize(
    ("matches", "error"),
    [
        ([("Alpha", "Bravo")] * 7, "eight two-team matches"),
        ([("Alpha", "Bravo")] * 7 + [("Alpha", '<a title="To Be Determined">TBD</a>')], "matchups are incomplete"),
        ([("Alpha", "Bravo")] * 8, "16 distinct teams"),
    ],
)
def test_import_rejects_incomplete_round_one_matches(matches, error):
    soup = BeautifulSoup(matchlist("Round 1 Matches", matches), "html.parser")

    with pytest.raises(ValueError, match=error):
        dashboard_server._liquipedia_round_one_seeds(soup, set())


def test_import_supports_legacy_swiss_standings():
    teams = [f"Team {seed}" for seed in range(1, 17)]
    rows = []
    for seed, name in enumerate(teams):
        opponent = teams[(seed + 8) % 16]
        rows.append(
            f'<tr><td>{seed + 1}</td><td>{name}</td><td></td><td></td><td></td><td></td>'
            f'<td><span class="team-template-team-icon"><a title="{opponent}"></a></span></td></tr>'
        )
    soup = BeautifulSoup(f'<table class="swisstable"><tr><th>Seed</th></tr>{"".join(rows)}</table>', "html.parser")

    expected_names = ["Team 1 Gaming", *teams[1:]]
    assert dashboard_server._liquipedia_round_one_seeds(soup, {"Team 1 Gaming"}) == expected_names


def test_import_reorders_schedule_sorted_matchlist_using_swisstable_seed_column():
    # Matchlist is in broadcast/schedule order (1v9, 7v15, 2v10, 6v14, 3v11, 4v12, 5v13, 8v16),
    # while swisstable carries each team's true initial seed 1..16.
    seeds = [f"Seed {i}" for i in range(1, 17)]
    schedule_order = [0, 6, 1, 5, 2, 3, 4, 7]
    r1_matches = [(seeds[i], seeds[i + 8]) for i in schedule_order]

    # Put swisstable rows in arbitrary standings order (reversed) with an explicit Seed column.
    swiss_rows = "".join(
        f"<tr><td>{i}</td><td>{seeds[i - 1]}</td><td>1-0</td></tr>"
        for i in range(16, 0, -1)
    )
    html = (
        matchlist("Round 1 Matches", r1_matches)
        + f'<table class="swisstable"><tr><th>Seed</th><th>Team</th><th>W-L</th></tr>{swiss_rows}</table>'
    )
    soup = BeautifulSoup(html, "html.parser")

    assert dashboard_server._liquipedia_round_one_seeds(soup, set()) == seeds


def test_import_reorders_matchlist_using_participant_teamcards():
    seeds = [f"Seed {i}" for i in range(1, 17)]
    # Broadcast order AND one pair has lower seed on the left.
    r1_matches = [
        (seeds[14], seeds[6]),
        (seeds[0], seeds[8]),
        (seeds[1], seeds[9]),
        (seeds[5], seeds[13]),
        (seeds[2], seeds[10]),
        (seeds[3], seeds[11]),
        (seeds[4], seeds[12]),
        (seeds[7], seeds[15]),
    ]
    teamcards = "".join(
        f'<div class="teamcard"><center><span class="team-template-text">{team}</span></center></div>'
        for team in seeds
    )
    soup = BeautifulSoup(teamcards + matchlist("Round 1 Matches", r1_matches), "html.parser")

    assert dashboard_server._liquipedia_round_one_seeds(soup, set()) == seeds


def test_import_reorders_matchlist_using_modern_standings_swiss_table():
    seeds = [f"Seed {i}" for i in range(1, 17)]
    schedule_order = [0, 6, 1, 5, 2, 3, 4, 7]
    r1_matches = [(seeds[i], seeds[i + 8]) for i in schedule_order]
    rows = "".join(
        f'<tr><td>{i}</td><td><span class="team-template-text">{seeds[i - 1]}</span></td><td>0 - 0</td><td>0 - 0</td><td>0</td></tr>'
        for i in range(1, 17)
    )
    html = (
        '<div class="table2 standings-swiss"><table class="table2__table">'
        f"<tr><th>#</th><th>Participant</th><th>Match</th><th>Round</th><th>BH</th></tr>{rows}"
        "</table></div>"
        + matchlist("Round 1 Matches", r1_matches)
    )
    soup = BeautifulSoup(html, "html.parser")

    assert dashboard_server._liquipedia_round_one_seeds(soup, set()) == seeds
