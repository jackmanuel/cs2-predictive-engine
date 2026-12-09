from collections import Counter
from http import HTTPStatus

import dashboard_server
import evaluation.shadow_ledger
import model.predict
from config import MC_ITERATIONS, SWISS_STAGE_ITERATIONS, SWISS_VETO_ITERATIONS
from model import veto_sim


def test_bracket_simulation_rejects_wrong_team_count():
    payload, status = dashboard_server.bracket_simulation_payload({"format": "6", "teams": ["A", "B"]})

    assert status == HTTPStatus.BAD_REQUEST
    assert "exactly 6 teams" in payload["error"]


def test_six_team_bracket_gives_top_byes_and_normalized_winners(monkeypatch):
    formats_seen = []

    def fake_series(team_a, team_b, **kwargs):
        formats_seen.append(kwargs["series_format"])
        probability = 0.7 if team_a < team_b else 0.3
        return {"expected_win_prob": probability}

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", fake_series)

    payload, status = dashboard_server.bracket_simulation_payload(
        {
            "format": "6",
            "series_format": "bo3",
            "grand_final_format": "bo5",
            "teams": ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"],
            "iters": 100,
        }
    )

    assert status == HTTPStatus.OK
    assert [round_info["name"] for round_info in payload["rounds"]] == [
        "Quarter-finals",
        "Semi-finals",
        "Grand final",
    ]
    assert payload["rounds"][1]["matches"][0]["left"] == ["Alpha"]
    assert payload["rounds"][1]["matches"][1]["left"] == ["Bravo"]
    assert set(payload["rounds"][1]["matches"][0]["right"]) == {"Charlie", "Foxtrot"}
    assert set(payload["rounds"][1]["matches"][1]["right"]) == {"Delta", "Echo"}
    assert payload["rounds"][2]["matches"][0]["format"] == "bo5"
    assert "bo5" in formats_seen
    assert round(sum(item["probability"] for item in payload["champion_probabilities"]), 8) == 1
    assert payload["unmatched_teams"] == []
    assert payload["warning"] is None


def test_bracket_warns_about_teams_without_match_history(monkeypatch):
    ctx = type("Ctx", (), {"gen_histories": {"1WIN": [object()], "ALPHA": [object()], "BRAVO": [object()]}})()
    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: ctx)
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", lambda *a, **k: {"expected_win_prob": 0.5})

    payload, status = dashboard_server.bracket_simulation_payload(
        {"format": "4", "teams": ["1win", "1w Team", "Alpha", "bravo"], "iters": 100}
    )

    assert status == HTTPStatus.OK
    assert payload["unmatched_teams"] == ["1w Team"]
    assert "1 team has no match history: 1w Team" in payload["warning"]


def test_bracket_defaults_grand_final_to_bo5(monkeypatch):
    formats_seen = []
    veto_iterations_seen = set()

    def fake_series(team_a, team_b, **kwargs):
        formats_seen.append(kwargs["series_format"])
        veto_iterations_seen.add(kwargs["iters"])
        return {"expected_win_prob": 0.5}

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", fake_series)

    payload, status = dashboard_server.bracket_simulation_payload(
        {
            "format": "8",
            "series_format": "bo3",
            "teams": ["A", "B", "C", "D", "E", "F", "G", "H"],
            "swiss_iters": 300,
        }
    )

    assert status == HTTPStatus.OK
    assert payload["settings"]["grand_final_format"] == "bo5"
    assert payload["rounds"][2]["matches"][0]["format"] == "bo5"
    assert "bo5" in formats_seen
    assert payload["settings"]["swiss_iterations"] is None
    assert veto_iterations_seen == {MC_ITERATIONS}


def test_sixteen_team_swiss_simulation(monkeypatch):
    veto_iterations_seen = set()
    model_version = "v_20261201_120000"

    def fake_series(team_a, team_b, **kwargs):
        veto_iterations_seen.add(kwargs["iters"])
        probability = 0.6 if team_a < team_b else 0.4
        return {"expected_win_prob": probability}

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", fake_series)

    monkeypatch.setattr(evaluation.shadow_ledger, "get_latest_version_id", lambda: model_version)

    teams = [f"Team_{i}" for i in range(1, 17)]
    payload, status = dashboard_server.bracket_simulation_payload(
        {
            "format": "16",
            "series_format": "bo3",
            "teams": teams,
            "veto_iters": "200",
            "swiss_iters": "100",
        }
    )

    assert status == HTTPStatus.OK
    assert payload["format"] == 16
    assert payload["code_commit"] == dashboard_server.get_latest_git_commit()
    assert payload["model_version"] == model_version
    assert payload["settings"]["veto_iterations"] == 200
    assert payload["settings"]["swiss_iterations"] == 100
    assert payload["settings"]["iterations"] == 100
    assert veto_iterations_seen == {200}
    assert len(payload["rounds"]) == 5
    assert len(payload["champion_probabilities"]) == 16

    # Assert Round 1 matches follow the 1 vs 9, 2 vs 10, etc. seeding rule
    round_1_matches = payload["rounds"][0]["matches"]
    assert len(round_1_matches) == 8
    for i in range(8):
        match = round_1_matches[i]
        assert match["left"] == [f"Team_{i + 1}"]
        assert match["right"] == [f"Team_{i + 9}"]

    for item in payload["champion_probabilities"]:
        assert "team" in item
        assert "probability" in item
        assert "records" in item
        assert isinstance(item["records"], dict)
        assert sum(item["records"].values()) == 100


def test_swiss_iteration_defaults_are_independent(monkeypatch):
    veto_iterations_seen = set()

    def fake_series(team_a, team_b, **kwargs):
        veto_iterations_seen.add(kwargs["iters"])
        return {"expected_win_prob": 0.5}

    def fake_swiss(teams, series_format, threshold, iters, lookup, *, bo3_only):
        assert iters == SWISS_STAGE_ITERATIONS
        lookup(teams[0], teams[8], "bo1")
        return [], [], None

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(dashboard_server, "simulate_swiss_stage", fake_swiss)
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", fake_series)

    payload, status = dashboard_server.bracket_simulation_payload(
        {"format": "16", "teams": [f"Team_{i}" for i in range(1, 17)]}
    )

    assert status == HTTPStatus.OK
    assert payload["settings"]["veto_iterations"] == SWISS_VETO_ITERATIONS
    assert payload["settings"]["swiss_iterations"] == SWISS_STAGE_ITERATIONS
    assert veto_iterations_seen == {SWISS_VETO_ITERATIONS}


def test_swiss_reuses_veto_stats_and_map_scores_per_request(monkeypatch):
    teams = [f"TEAM {i}" for i in range(1, 17)]
    history_reads = []
    team_stats_calls = []
    map_scores = Counter()
    ctx = object()

    def load_data():
        history = object()
        history_reads.append(history)
        return history

    def get_team_stats(team_id, history):
        assert history is history_reads[-1]
        team_stats_calls.append(team_id)
        return team_id

    def run_simulations(stats_a, stats_b, *, iters, series_format, starts_veto, major_rules=False):
        sequences = {
            "bo1": "Mirage",
            "bo3": "Mirage,Nuke,Ancient",
            "bo5": "Mirage,Inferno,Dust2,Nuke,Ancient",
        }
        return {sequences[series_format]: iters}, {}

    def get_win_probabilities(predictor_ctx, team_a, team_b, maps, *, picker_override):
        assert predictor_ctx is ctx
        for map_name in maps:
            map_scores[team_a, team_b, map_name, picker_override] += 1
        return [0.5] * len(maps)

    def simulate_swiss_stage(teams, series_format, threshold, iters, lookup, *, bo3_only):
        for team_a, team_b in zip(teams[:8], teams[8:]):
            lookup(team_a, team_b, "bo1")
        lookup(teams[0], teams[8], "bo3")
        lookup(teams[0], teams[8], "bo5")
        lookup(teams[8], teams[0], "bo3")
        return [], [], None

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: ctx)
    monkeypatch.setattr(dashboard_server, "simulate_swiss_stage", simulate_swiss_stage)
    monkeypatch.setattr(veto_sim, "load_data", load_data)
    monkeypatch.setattr(veto_sim, "get_team_stats", get_team_stats)
    monkeypatch.setattr(veto_sim, "run_simulations", run_simulations)
    monkeypatch.setattr(model.predict, "get_win_probabilities", get_win_probabilities)

    opening_pairs = list(zip(teams[:8], teams[8:]))
    first_a, first_b = opening_pairs[0]
    expected_scores = {(a, b, "Mirage", "neutral") for a, b in opening_pairs}
    expected_scores.update(
        (first_a, first_b, map_name, picker)
        for map_name in ("Mirage", "Nuke", "Inferno", "Dust2")
        for picker in ("a", "b")
    )
    expected_scores.update(
        (first_b, first_a, map_name, picker)
        for map_name in ("Mirage", "Nuke")
        for picker in ("a", "b")
    )
    expected_scores.update({(first_a, first_b, "Ancient", "neutral"), (first_b, first_a, "Ancient", "neutral")})

    request = {"format": "16", "teams": [team.lower() for team in teams], "iters": 100}
    for request_count in (1, 2):
        payload, status = dashboard_server.bracket_simulation_payload(request)

        assert status == HTTPStatus.OK
        assert payload["matchup_count"] == 11
        assert len(history_reads) == request_count
        assert Counter(team_stats_calls) == {team: request_count for team in teams}
        assert map_scores == {key: request_count for key in expected_scores}


def test_sixteen_team_swiss_pickem_optimization(monkeypatch):
    def fake_series(team_a, team_b, **kwargs):
        # Even probability for balanced Monte Carlo simulation distribution
        return {"expected_win_prob": 0.5}

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", fake_series)

    teams = [f"Team_{i}" for i in range(1, 17)]
    payload, status = dashboard_server.bracket_simulation_payload(
        {
            "format": "16",
            "series_format": "bo3",
            "teams": teams,
            "iters": 10,
        }
    )

    assert status == HTTPStatus.OK
    assert "pickem_optimization" in payload
    assert payload["settings"]["veto_iterations"] == 100
    assert payload["settings"]["swiss_iterations"] == 100
    
    pickem = payload["pickem_optimization"]
    assert "success_probability" in pickem
    assert isinstance(pickem["success_probability"], float)
    assert 0.0 <= pickem["success_probability"] <= 1.0

    picks_30 = pickem["picks_3_0"]
    picks_03 = pickem["picks_0_3"]
    picks_qual = pickem["picks_qual"]

    # Official Pick 'ems counts: exactly 2 for 3-0, 2 for 0-3, and 6 for non-undefeated qualifiers
    assert len(picks_30) == 2
    assert len(picks_03) == 2
    assert len(picks_qual) == 6

    # Verify disjointness - selections must be completely unique to avoid duplicate allocations
    all_picks = picks_30 + picks_03 + picks_qual
    assert len(set(all_picks)) == 10
    
    # Ensure they are valid competing teams
    for team in all_picks:
        assert team in teams

    # Verify top 10 combinations are returned, unique, valid, and sorted descending
    top_combos = pickem["top_combinations"]
    assert len(top_combos) == 10
    assert top_combos[0]["rank"] == 1
    assert top_combos[0]["success_probability"] == pickem["success_probability"]
    assert top_combos[0]["picks_3_0"] == picks_30
    assert top_combos[0]["picks_0_3"] == picks_03
    assert top_combos[0]["picks_qual"] == picks_qual

    seen_combos = set()
    prev_key = None
    for idx, combo in enumerate(top_combos, start=1):
        assert combo["rank"] == idx
        assert 0.0 <= combo["success_probability"] <= 1.0
        assert 0.0 <= combo["expected_correct"] <= 10.0
        assert len(combo["picks_3_0"]) == 2
        assert len(combo["picks_0_3"]) == 2
        assert len(combo["picks_qual"]) == 6
        combo_all = combo["picks_3_0"] + combo["picks_0_3"] + combo["picks_qual"]
        assert len(set(combo_all)) == 10
        assert all(team in teams for team in combo_all)
        combo_sig = (frozenset(combo["picks_3_0"]), frozenset(combo["picks_0_3"]), frozenset(combo["picks_qual"]))
        assert combo_sig not in seen_combos
        seen_combos.add(combo_sig)
        cur_key = (combo["success_probability"], combo["expected_correct"])
        if prev_key is not None:
            assert cur_key <= prev_key
        prev_key = cur_key


def test_sixteen_team_swiss_simulation_bo3_only(monkeypatch):
    formats_seen = set()

    def fake_series(team_a, team_b, **kwargs):
        formats_seen.add(kwargs.get("series_format"))
        return {"expected_win_prob": 0.5}

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", fake_series)

    teams = [f"Team_{i}" for i in range(1, 17)]
    payload, status = dashboard_server.bracket_simulation_payload(
        {
            "format": "16",
            "series_format": "bo3",
            "teams": teams,
            "iters": 10,
            "bo3_only": True,
        }
    )

    assert status == HTTPStatus.OK
    assert payload["format"] == 16
    assert payload["settings"]["bo3_only"] is True
    # In BO3-only Swiss, all matches should be evaluated/simulated as BO3, and only BO3 should be in formats_seen
    assert formats_seen == {"bo3"}
    
    # Also verify that every match returned has "BO3" format
    for round_info in payload["rounds"]:
        for match in round_info["matches"]:
            assert match["format"] == "BO3"


def test_six_team_swiss_pairings_follow_valve_priority_table():
    teams = [dashboard_server.SwissTeam(f"T{i}", i - 1) for i in range(1, 7)]
    # T2 has already played T4 and T5, while T1 vs T6 is legal.
    # Greedy backtracking on T1 would pick Priority #7 (1v6, 2v3, 4v5);
    # Valve's official table must pick Priority #3 (1v5, 2v6, 3v4).
    history = {t.name: set() for t in teams}
    history["T2"].update({"T4", "T5"})
    history["T4"].add("T2")
    history["T5"].add("T2")

    pairings = dashboard_server.find_swiss_pairings(teams, history)
    assert [(a.name, b.name) for a, b in pairings] == [("T1", "T5"), ("T2", "T6"), ("T3", "T4")]


def test_swiss_passes_major_rules_and_higher_seed_veto_probs(monkeypatch):
    from config import SWISS_LOWER_SEED_STARTS_VETO_PROB

    calls = []

    def fake_series(team_a, team_b, **kwargs):
        calls.append((kwargs["series_format"], kwargs.get("major_rules"), kwargs.get("team_a_starts_veto_prob")))
        return {"expected_win_prob": 0.5}

    def fake_swiss(teams, series_format, threshold, iters, lookup, *, bo3_only):
        lookup(teams[0], teams[8], "bo1")
        lookup(teams[0], teams[8], "bo3")
        return [], [], None

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(dashboard_server, "simulate_swiss_stage", fake_swiss)
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", fake_series)

    _, status = dashboard_server.bracket_simulation_payload(
        {"format": "16", "teams": [f"Team_{i}" for i in range(1, 17)], "iters": 100}
    )
    assert status == HTTPStatus.OK
    assert calls == [
        ("bo1", True, 1.0 - SWISS_LOWER_SEED_STARTS_VETO_PROB["bo1"]),
        ("bo3", True, 1.0 - SWISS_LOWER_SEED_STARTS_VETO_PROB["bo3"]),
    ]


def test_bo3_veto_second_ban_order_differs_between_standard_and_major(monkeypatch):
    def make_stats(name):
        stats = {
            m: {
                "win_rate": 0.5,
                "pick_rate": 0.5,
                "play_rate": 0.5,
                "loss_rate": 0.5,
                "sample_size": 10,
                "picks": 2,
                "ban_slot_counts": {},
                "eventual_ban_counts": {},
                "team_ban_count": 0,
            }
            for m in veto_sim.MAP_POOL
        }
        stats["metadata"] = {
            "name": name,
            "total_series": 10,
            "pickable_series": 10,
            "ban_series": 0,
            "ban_slot_totals": {},
            "eventual_ban_totals": {},
            "team_ban_total": 0,
        }
        return stats

    ban_actors = []

    def spy_ban_weight(current_stats, opponent_stats, pool, **kwargs):
        ban_actors.append(current_stats["metadata"]["name"])
        return [1.0] * len(pool)

    monkeypatch.setattr(veto_sim, "get_ban_weight", spy_ban_weight)
    stats_a, stats_b = make_stats("A"), make_stats("B")

    veto_sim.simulate_veto(stats_a, stats_b, series_format="bo3", major_rules=False)
    assert ban_actors == ["A", "B", "A", "B"]

    ban_actors.clear()
    veto_sim.simulate_veto(stats_a, stats_b, series_format="bo3", major_rules=True)
    assert ban_actors == ["A", "B", "B", "A"]


def test_get_latest_git_commit_returns_short_hash_and_handles_failure(monkeypatch):
    commit = dashboard_server.get_latest_git_commit()
    assert commit and commit != "unknown"

    def raise_os_error(*args, **kwargs):
        raise OSError("git unavailable")

    monkeypatch.setattr(dashboard_server.subprocess, "run", raise_os_error)
    assert dashboard_server.get_latest_git_commit() == "unknown"


def test_optimize_pickem_exact_scores_and_empty_guard():
    teams = [f"T{i}" for i in range(1, 17)]

    # Empty run records should not divide by zero
    empty = dashboard_server.optimize_pickem(teams, [], 0)
    assert empty["success_probability"] == 0.0
    assert empty["top_combinations"] == []

    # Deterministic 20-run fixture where T1..T2 always go 3-0, T15..T16 always go 0-3,
    # and T3..T8 always go 3-1/3-2 (so the unique 10/10 combo must be #1 with 1.0 prob and 10.0 expected).
    base_record = {}
    for idx, t in enumerate(teams):
        if idx < 2:
            base_record[t] = "3-0"
        elif idx < 5:
            base_record[t] = "3-1"
        elif idx < 8:
            base_record[t] = "3-2"
        elif idx < 11:
            base_record[t] = "2-3"
        elif idx < 14:
            base_record[t] = "1-3"
        else:
            base_record[t] = "0-3"
    run_records = [dict(base_record) for _ in range(20)]

    result = dashboard_server.optimize_pickem(teams, run_records, 20, top_k=10)
    assert result["success_probability"] == 1.0
    assert result["expected_correct"] == 10.0
    assert set(result["picks_3_0"]) == {"T1", "T2"}
    assert set(result["picks_0_3"]) == {"T15", "T16"}
    assert set(result["picks_qual"]) == {"T3", "T4", "T5", "T6", "T7", "T8"}

    # Verify every returned top-10 combination's reported success_probability and expected_correct
    # matches direct evaluation on run_records.
    assert len(result["top_combinations"]) == 10
    for combo in result["top_combinations"]:
        succ = 0
        total_hits = 0
        for rec in run_records:
            hits = (
                sum(1 for t in combo["picks_3_0"] if rec[t] == "3-0")
                + sum(1 for t in combo["picks_0_3"] if rec[t] == "0-3")
                + sum(1 for t in combo["picks_qual"] if rec[t] in ("3-1", "3-2"))
            )
            total_hits += hits
            if hits >= 5:
                succ += 1
        assert combo["success_probability"] == succ / len(run_records)
        assert combo["expected_correct"] == total_hits / len(run_records)


def test_swiss_ignores_hidden_playoff_series_format(monkeypatch):
    formats_by_pool = {}

    def fake_series(team_a, team_b, **kwargs):
        return {"expected_win_prob": 0.5}

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", fake_series)

    teams = [f"Team_{i}" for i in range(1, 17)]
    for stale_format in ("bo1", "bo5"):
        payload, status = dashboard_server.bracket_simulation_payload(
            {
                "format": "16",
                "series_format": stale_format,
                "bo3_only": False,
                "teams": teams,
                "swiss_iters": 100,
                "veto_iters": 100,
            }
        )
        assert status == HTTPStatus.OK
        for round_info in payload["rounds"]:
            for match in round_info["matches"]:
                pool = match["pool"]
                expected_fmt = "BO3" if pool in {"2-0", "0-2", "2-1", "1-2", "2-2"} else "BO1"
                assert match["format"] == expected_fmt, f"{stale_format} leaked into pool {pool}"

def test_optimize_playoff_pickem_deterministic_bracket():
    teams = [f"T{i}" for i in range(1, 9)]

    def left_always_wins(team_a, team_b, match_format):
        return 1.0 if int(team_a[1:]) < int(team_b[1:]) else 0.0

    result = dashboard_server.optimize_playoff_pickem(teams, "bo3", "bo5", left_always_wins)
    assert result["type"] == "playoff"
    assert result["default_mode"] == "expected_challenges"
    assert result["total_brackets_evaluated"] == 128
    assert result["expected_challenges"] == 3.0
    assert result["diamond_probability"] == 1.0
    assert result["qf_challenge_probability"] == 1.0
    assert result["sf_challenge_probability"] == 1.0
    assert result["gf_challenge_probability"] == 1.0
    assert result["expected_correct"] == 7.0
    assert result["picks"] == {
        "quarterfinals": ["T1", "T3", "T5", "T7"],
        "semifinals": ["T1", "T5"],
        "grand_final": "T1",
    }
    top_expected = result["modes"]["expected_challenges"]["top_combinations"][0]
    assert top_expected["challenge_distribution"]["3"] == 1.0


def test_optimize_playoff_pickem_exactness_and_dependencies():
    teams = [f"T{i}" for i in range(1, 9)]
    probs = {
        ("T1", "T2", "bo3"): 0.65,
        ("T3", "T4", "bo3"): 0.72,
        ("T5", "T6", "bo3"): 0.58,
        ("T7", "T8", "bo3"): 0.81,
        ("T1", "T3", "bo3"): 0.54,
        ("T1", "T4", "bo3"): 0.68,
        ("T2", "T3", "bo3"): 0.41,
        ("T2", "T4", "bo3"): 0.55,
        ("T5", "T7", "bo3"): 0.47,
        ("T5", "T8", "bo3"): 0.73,
        ("T6", "T7", "bo3"): 0.39,
        ("T6", "T8", "bo3"): 0.62,
    }

    def lookup(team_a, team_b, match_format):
        if (team_a, team_b, match_format) in probs:
            return probs[(team_a, team_b, match_format)]
        if (team_b, team_a, match_format) in probs:
            return 1.0 - probs[(team_b, team_a, match_format)]
        idx_a = int(team_a[1:])
        idx_b = int(team_b[1:])
        base = 0.63 if idx_a < idx_b else 0.37
        return base + 0.04 if match_format == "bo5" and idx_a < idx_b else base

    result = dashboard_server.optimize_playoff_pickem(teams, "bo3", "bo5", lookup, top_k=10)
    assert len(result["modes"]["expected_challenges"]["top_combinations"]) == 10
    assert len(result["modes"]["diamond"]["top_combinations"]) == 10

    for mode_key in ("expected_challenges", "diamond"):
        combos = result["modes"][mode_key]["top_combinations"]
        for expected_rank, combo in enumerate(combos, start=1):
            assert combo["rank"] == expected_rank
            dist_sum = sum(combo["challenge_distribution"].values())
            assert abs(dist_sum - 1.0) < 1e-12
            dist_expected = sum(int(k) * v for k, v in combo["challenge_distribution"].items())
            assert abs(combo["expected_challenges"] - dist_expected) < 1e-12
            linearity_sum = (
                combo["qf_challenge_probability"]
                + combo["sf_challenge_probability"]
                + combo["gf_challenge_probability"]
            )
            assert abs(combo["expected_challenges"] - linearity_sum) < 1e-12
            assert combo["diamond_probability"] <= (
                min(
                    combo["qf_challenge_probability"],
                    combo["sf_challenge_probability"],
                    combo["gf_challenge_probability"],
                )
                + 1e-12
            )

    # Independently brute-force verify the #1 Diamond bracket across all 128 outcomes.
    best_diamond = result["modes"]["diamond"]["top_combinations"][0]
    p_qf = best_diamond["picks"]["quarterfinals"]
    p_sf = best_diamond["picks"]["semifinals"]
    p_gf = best_diamond["picks"]["grand_final"]
    brute_diamond = 0.0
    brute_expected = 0.0
    for q0 in (teams[0], teams[1]):
        pq0 = lookup(teams[0], teams[1], "bo3") if q0 == teams[0] else 1.0 - lookup(teams[0], teams[1], "bo3")
        for q1 in (teams[2], teams[3]):
            pq1 = lookup(teams[2], teams[3], "bo3") if q1 == teams[2] else 1.0 - lookup(teams[2], teams[3], "bo3")
            for q2 in (teams[4], teams[5]):
                pq2 = lookup(teams[4], teams[5], "bo3") if q2 == teams[4] else 1.0 - lookup(teams[4], teams[5], "bo3")
                for q3 in (teams[6], teams[7]):
                    pq3 = lookup(teams[6], teams[7], "bo3") if q3 == teams[6] else 1.0 - lookup(teams[6], teams[7], "bo3")
                    for s0 in (q0, q1):
                        ps0 = lookup(q0, q1, "bo3") if s0 == q0 else 1.0 - lookup(q0, q1, "bo3")
                        for s1 in (q2, q3):
                            ps1 = lookup(q2, q3, "bo3") if s1 == q2 else 1.0 - lookup(q2, q3, "bo3")
                            for gf in (s0, s1):
                                pgf = lookup(s0, s1, "bo5") if gf == s0 else 1.0 - lookup(s0, s1, "bo5")
                                prob = pq0 * pq1 * pq2 * pq3 * ps0 * ps1 * pgf
                                qf_hits = (p_qf[0] == q0) + (p_qf[1] == q1) + (p_qf[2] == q2) + (p_qf[3] == q3)
                                sf_hits = (p_sf[0] == s0) + (p_sf[1] == s1)
                                gf_hit = 1 if p_gf == gf else 0
                                ch = int(qf_hits >= 2) + int(sf_hits >= 1) + gf_hit
                                brute_expected += prob * ch
                                if ch == 3:
                                    brute_diamond += prob

    assert abs(best_diamond["diamond_probability"] - brute_diamond) < 1e-12
    assert abs(best_diamond["expected_challenges"] - brute_expected) < 1e-12


def test_optimize_playoff_pickem_mode_divergence():
    teams = [f"T{i}" for i in range(1, 9)]
    probs = {
        ("T1", "T2"): 0.99,
        ("T3", "T4"): 0.50,
        ("T5", "T6"): 0.55,
        ("T7", "T8"): 0.50,
        ("T1", "T3"): 0.52,
        ("T1", "T4"): 0.52,
        ("T2", "T3"): 0.10,
        ("T2", "T4"): 0.10,
        ("T5", "T7"): 0.98,
        ("T5", "T8"): 0.98,
        ("T6", "T7"): 0.10,
        ("T6", "T8"): 0.10,
        ("T1", "T5"): 0.65,
        ("T1", "T6"): 0.99,
        ("T1", "T7"): 0.99,
        ("T1", "T8"): 0.99,
        ("T3", "T5"): 0.01,
        ("T3", "T6"): 0.90,
        ("T3", "T7"): 0.90,
        ("T3", "T8"): 0.90,
        ("T4", "T5"): 0.01,
        ("T4", "T6"): 0.90,
        ("T4", "T7"): 0.90,
        ("T4", "T8"): 0.90,
        ("T2", "T5"): 0.01,
    }

    def lookup(team_a, team_b, match_format):
        if (team_a, team_b) in probs:
            return probs[(team_a, team_b)]
        if (team_b, team_a) in probs:
            return 1.0 - probs[(team_b, team_a)]
        return 0.5

    result = dashboard_server.optimize_playoff_pickem(teams, "bo3", "bo5", lookup)
    best_expected = result["modes"]["expected_challenges"]["top_combinations"][0]
    best_diamond = result["modes"]["diamond"]["top_combinations"][0]

    assert best_expected["picks"] != best_diamond["picks"]
    assert best_expected["expected_challenges"] > best_diamond["expected_challenges"]
    assert best_diamond["diamond_probability"] > best_expected["diamond_probability"]


def test_bracket_simulation_payload_playoff_pickem_only_for_eight_teams(monkeypatch):
    def fake_series(team_a, team_b, **kwargs):
        probability = 0.7 if team_a < team_b else 0.3
        return {"expected_win_prob": probability}

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", fake_series)

    teams_8 = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel"]
    payload_8, status_8 = dashboard_server.bracket_simulation_payload(
        {"format": "8", "series_format": "bo3", "grand_final_format": "bo5", "teams": teams_8, "iters": 100}
    )
    assert status_8 == HTTPStatus.OK
    assert payload_8["pickem_optimization"]["type"] == "playoff"
    assert set(payload_8["pickem_optimization"]["modes"]) == {"expected_challenges", "diamond"}
    assert len(payload_8["pickem_optimization"]["modes"]["expected_challenges"]["top_combinations"]) == 10
    assert len(payload_8["pickem_optimization"]["modes"]["diamond"]["top_combinations"]) == 10

    for fmt, count in (("4", 4), ("6", 6)):
        payload, status = dashboard_server.bracket_simulation_payload(
            {"format": fmt, "series_format": "bo3", "grand_final_format": "bo5", "teams": teams_8[:count], "iters": 100}
        )
        assert status == HTTPStatus.OK
        assert payload["pickem_optimization"] is None


def test_swiss_partial_round_unlocks_only_guaranteed_opponents():
    from model.bracket_state import tournament_board

    picks = {"1:0-0:0:8": 0, "1:0-0:7:15": 15}
    board = tournament_board(16, picks)
    known = [m for m in board["rounds"][1]["matches"] if "id" in m]
    assert known == [{"id": "2:1-0:0:15", "pool": "1-0", "teams": [0, 15]}]
    picks[known[0]["id"]] = 15
    assert tournament_board(16, picks)["records"][15] == "2-0"

    # Changing a different opener preserves the guaranteed result. Reversing
    # seed 16's opener invalidates it without touching the other winners.
    picks["1:0-0:2:10"] = 10
    assert tournament_board(16, picks)["picks"] == picks
    picks["1:0-0:7:15"] = 7
    assert tournament_board(16, picks)["picks"] == {k: v for k, v in picks.items() if k != known[0]["id"]}

    _, status = dashboard_server.bracket_simulation_payload({
        "format": 16, "teams": [str(i) for i in range(16)], "picks": picks,
    })
    assert status == HTTPStatus.BAD_REQUEST


def test_playoff_fixed_finalist_with_unresolved_opponent(monkeypatch):
    calls = []
    def predict(a, b, **kwargs):
        calls.append((a, b))
        return {"expected_win_prob": 0.5}
    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", predict)
    teams = list("ABCDEFGH")
    payload, status = dashboard_server.bracket_simulation_payload({
        "format": 8, "teams": teams, "picks": {"Quarter-final 1": 1, "Semi-final 1": 1},
    })
    assert status == HTTPStatus.OK
    assert ("A", "B") not in calls
    assert ("B", "C") not in calls and ("B", "D") not in calls
    final = payload["rounds"][-1]["matches"][0]
    assert final["left"] == ["B"]
    assert final["outcomes"] == {"B": 0.5, **dict.fromkeys("EFGH", 0.125)}
    assert payload["rounds"][0]["matches"][1]["outcomes"] == {"C": 0.5, "D": 0.5}


def test_completed_swiss_card_and_conditional_search(monkeypatch):
    from model.bracket_state import tournament_board

    teams = [f"Team {i}" for i in range(16)]
    picks = {}
    for r in range(5):
        board = tournament_board(16, picks)
        for match in board["rounds"][r]["matches"]:
            picks[match["id"]] = match["teams"][-1]
    final_records = tournament_board(16, picks)["records"]
    perfect = {key: [t for t, rec in zip(teams, final_records) if rec in outcomes]
               for key, (_, outcomes) in dashboard_server.PICKEM_GROUPS.items()}
    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    def unexpected_lookup(*args, **kwargs):
        raise AssertionError("Every series has an entered result")
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", unexpected_lookup)
    payload, status = dashboard_server.bracket_simulation_payload({
        "format": 16, "teams": teams, "picks": picks, "swiss_iters": 100,
        "pickem_card": perfect, "search_pickems": True,
    })
    assert status == HTTPStatus.OK
    assert payload["matchup_count"] == 0
    assert payload["pickem_score"] == {"success_probability": 1.0, "expected_correct": 10.0}
    assert payload["pickem_optimization"]["expected_correct"] == 10
    for key in perfect:
        assert set(payload["pickem_optimization"][key]) == set(perfect[key])


def test_conditional_swiss_skips_fixed_games_and_optional_search(monkeypatch):
    teams = [str(i) for i in range(16)]
    picks = {"1:0-0:0:8": 0, "1:0-0:7:15": 15, "2:1-0:0:15": 15}
    def predict(a, b, **kwargs):
        assert {a, b} not in ({"0", "8"}, {"7", "15"}, {"0", "15"})
        return {"expected_win_prob": 0.5}

    monkeypatch.setattr(dashboard_server, "get_playground_predictor_context", lambda: object())
    monkeypatch.setattr(model.predict, "calculate_expected_series_win", predict)
    payload, status = dashboard_server.bracket_simulation_payload({
        "format": 16, "teams": teams, "picks": picks, "swiss_iters": 100, "search_pickems": False,
    })
    assert status == HTTPStatus.OK
    assert payload["pickem_optimization"] is None
    records = {row["team"]: row["records"] for row in payload["champion_probabilities"]}
    assert records["15"]["0-3"] == records["15"]["1-3"] == 0
    assert records["0"]["3-0"] == records["0"]["0-3"] == 0


def test_card_threshold_counts_joint_outcomes_and_rejects_duplicate_teams():
    teams = list("ABCDEFGHIJKLMNOP")
    card = {"picks_3_0": teams[:2], "picks_qual": teams[2:8], "picks_0_3": teams[8:10]}
    records = dict.fromkeys(teams, "2-3")
    records.update(A="3-0", B="3-0", C="3-1", D="3-2", E="3-0")
    assert dashboard_server.score_pickem(card, [records, {**records, "J": "0-3"}]) == {
        "success_probability": 0.5, "expected_correct": 4.5,
    }
    for invalid in ({**card, "picks_0_3": ["A", "J"]}, {**card, "picks_qual": ["C"]}):
        _, status = dashboard_server.bracket_simulation_payload({"format": 16, "teams": teams, "pickem_card": invalid})
        assert status == HTTPStatus.BAD_REQUEST

def test_unfinished_other_pool_can_change_buchholz_draw():
    from model.bracket_state import tournament_board

    picks = {}
    for r, winners in enumerate(([0, 1, 10, 3, 4, 5, 6, 7], [10, 1, 6, 5, 15, 14, 9, 12]), 1):
        matches = tournament_board(16, picks)["rounds"][r - 1]["matches"]
        for m, winner in zip(matches, winners):
            assert winner in m["teams"]
            picks[m["id"]] = winner
    matches = tournament_board(16, picks)["rounds"][2]["matches"]
    last = None
    for m in matches:
        winners = {1, 5, 4, 7, 0, 9, 13}.intersection(m["teams"])
        if winners:
            picks[m["id"]] = winners.pop()
        else:
            last = m
    assert last["pool"] == "0-2"
    def high_pool(results):
        return {frozenset(m["teams"]) for m in tournament_board(16, results)["rounds"][3]["matches"]
                if "id" in m and m["pool"] == "2-1"}
    partial = high_pool(picks)
    a, b = last["teams"]
    first = high_pool({**picks, last["id"]: a})
    second = high_pool({**picks, last["id"]: b})
    assert first != second
    assert partial == first & second == {frozenset((0, 4))}
