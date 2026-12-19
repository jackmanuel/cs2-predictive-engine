"""Analyze Major Swiss veto order and higher-seed Team A/B selection rates.

Usage:
    python scripts/analyze_major_veto_order.py
    python scripts/analyze_major_veto_order.py --raw-path data/raw/hltv_matches.json

Reads scraped HLTV matches, reconstructs round-by-round Swiss Buchholz seeds
for every complete 16-team Major Swiss stage in the dataset, and reports:
  1. How often the higher Swiss seed acts first (Team A) vs. second (Team B)
     in BO1 and BO3 matches.
  2. The unambiguous subset (Round 1 matches and matches where the two teams
     have strictly different Buchholz scores).
  3. BO3 second-ban phase order across Major vs. non-Major events.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import HLTV_MATCHES_DB, HLTV_MATCHES_FILE
from ingestion.match_store import load_canonical_matches, resolve_canonical_path
from processing.clean import normalize_format

ACTION_RE = re.compile(r"^\s*\d+\.\s*(.*?)\s+(removed|picked)\s+(.*?)\s*$", re.I)


def _norm(name: str | None) -> str:
    return str(name or "").strip().lower()


def _parse_rank_num(val) -> int | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, dict):
        for key in ("vrs_before_rank", "world_rank"):
            text = str(val.get(key) or "")
            mt = re.search(r"VRS:\s*#(\d+)", text) if key == "world_rank" else re.search(r"#(\d+)", text)
            if not mt:
                mt = re.search(r"#(\d+)", text)
            if mt:
                return int(mt.group(1))
        return None
    mt = re.search(r"#(\d+)", str(val))
    return int(mt.group(1)) if mt else None


def _get_ranks(match: dict) -> tuple[int | None, int | None]:
    ranks = match.get("team_ranks") or {}
    t1, t2 = _norm(match.get("team1")), _norm(match.get("team2"))
    r1 = r2 = None
    for key, val in ranks.items():
        if _norm(key) == t1:
            r1 = _parse_rank_num(val)
        elif _norm(key) == t2:
            r2 = _parse_rank_num(val)
    return r1, r2


def _parse_veto_actors(match: dict) -> list[str]:
    actors = []
    for line in match.get("hltv_vetoes") or []:
        text = str(line)
        # Skip concatenated full-veto summary lines (e.g. "1. A removed X2. B removed Y...")
        if "2." in text and text.strip().startswith("1."):
            continue
        mt = ACTION_RE.match(text)
        if mt:
            actors.append(mt.group(1).strip())
    return actors


def _first_actor(match: dict) -> str | None:
    actors = _parse_veto_actors(match)
    if not actors:
        return None
    first = _norm(actors[0])
    if first == _norm(match.get("team1")):
        return match["team1"]
    if first == _norm(match.get("team2")):
        return match["team2"]
    return None


def _swiss_round(match: dict) -> int | None:
    info = " ".join(str(x) for x in (match.get("match_info") or [])).lower()
    mt = re.search(r"swiss round\s+(\d+)", info)
    return int(mt.group(1)) if mt else None


def _winner(match: dict) -> str | None:
    w1 = w2 = 0
    for mp in match.get("hltv_maps") or []:
        s1, s2 = mp.get("team1_score"), mp.get("team2_score")
        if s1 is None or s2 is None:
            continue
        try:
            i1, i2 = int(s1), int(s2)
        except ValueError:
            continue
        if i1 > i2:
            w1 += 1
        elif i2 > i1:
            w2 += 1
    if w1 > w2:
        return match["team1"]
    if w2 > w1:
        return match["team2"]
    return None


def analyze_matches(matches: list[dict]) -> None:
    # 1. Discover all Major events with Swiss rounds
    by_event: dict[str, list[dict]] = defaultdict(list)
    for match in matches:
        event = str(match.get("event") or "")
        if "major" in event.lower() and _swiss_round(match) is not None:
            by_event[event].append(match)

    total_exact: dict[str, Counter] = defaultdict(Counter)
    total_unambiguous: dict[str, Counter] = defaultdict(Counter)

    for event in sorted(by_event):
        stage_matches = by_event[event]
        r1 = [m for m in stage_matches if _swiss_round(m) == 1]
        if len(r1) != 8:
            continue

        # Approximate initial 1..16 seeds from Round 1 pairs using pre-match VRS ranks.
        top8, bot8 = [], []
        for m in r1:
            r1_v, r2_v = _get_ranks(m)
            r1_v = r1_v if r1_v is not None else 999
            r2_v = r2_v if r2_v is not None else 999
            if r1_v <= r2_v:
                top8.append((m["team1"], r1_v))
                bot8.append((m["team2"], r2_v))
            else:
                top8.append((m["team2"], r2_v))
                bot8.append((m["team1"], r1_v))
        top8.sort(key=lambda x: x[1])
        bot8.sort(key=lambda x: x[1])
        seed_map = {t: i for i, (t, _) in enumerate(top8, 1)}
        seed_map.update({t: i for i, (t, _) in enumerate(bot8, 9)})

        wins: Counter = Counter()
        losses: Counter = Counter()
        opps: dict[str, list[str]] = defaultdict(list)
        ev_stats: dict[str, Counter] = defaultdict(Counter)

        for rnd in range(1, 6):
            rnd_matches = [m for m in stage_matches if _swiss_round(m) == rnd]
            buch = {t: sum(wins[o] - losses[o] for o in opps[t]) for t in seed_map}
            for m in rnd_matches:
                t1, t2 = m["team1"], m["team2"]
                b1, b2 = buch.get(t1, 0), buch.get(t2, 0)
                s1, s2 = seed_map.get(t1, 999), seed_map.get(t2, 999)
                higher_seed = t1 if (-b1, s1) < (-b2, s2) else t2
                starter = _first_actor(m)
                fmt = normalize_format(m.get("format"))
                if starter and fmt in ("bo1", "bo3"):
                    key = "higher_first" if starter == higher_seed else "lower_first"
                    ev_stats[fmt][key] += 1
                    total_exact[fmt][key] += 1
                    if rnd == 1 or b1 != b2:
                        total_unambiguous[fmt][key] += 1
            for m in rnd_matches:
                t1, t2 = m["team1"], m["team2"]
                w = _winner(m)
                if w == t1:
                    wins[t1] += 1
                    losses[t2] += 1
                elif w == t2:
                    wins[t2] += 1
                    losses[t1] += 1
                opps[t1].append(t2)
                opps[t2].append(t1)

        print(f"=== {event} ({len(stage_matches)} Swiss matches) ===")
        for fmt in ("bo1", "bo3"):
            c = ev_stats[fmt]
            tot = c["higher_first"] + c["lower_first"]
            if tot:
                print(
                    f"  {fmt.upper()}: higher_seed_first={c['higher_first']:2d}/{tot:2d} "
                    f"({c['higher_first'] / tot:5.1%}), "
                    f"lower_seed_first={c['lower_first']:2d}/{tot:2d} "
                    f"({c['lower_first'] / tot:5.1%})"
                )

    print("\n=== COMBINED MAJOR SWISS STAGES ===")
    for label, bucket in (
        ("All Swiss matches", total_exact),
        ("Unambiguous (R1 or different Buchholz)", total_unambiguous),
    ):
        print(f"{label}:")
        for fmt in ("bo1", "bo3"):
            c = bucket[fmt]
            tot = c["higher_first"] + c["lower_first"]
            if tot:
                print(
                    f"  {fmt.upper()}: higher_seed_first={c['higher_first']:3d}/{tot:3d} "
                    f"({c['higher_first'] / tot:5.1%}), "
                    f"lower_seed_first={c['lower_first']:3d}/{tot:3d} "
                    f"({c['lower_first'] / tot:5.1%})"
                )

    # 2. Check BO3 second-ban order across Major vs non-Major events
    major_ban2 = Counter()
    non_major_ban2 = Counter()
    for m in matches:
        if normalize_format(m.get("format")) != "bo3":
            continue
        actors = [_norm(a) for a in _parse_veto_actors(m)]
        if len(actors) != 6:
            continue
        order = ("A" if actors[4] == actors[0] else "B") + ("A" if actors[5] == actors[0] else "B")
        if "major" in str(m.get("event") or "").lower():
            major_ban2[order] += 1
        else:
            non_major_ban2[order] += 1

    print("\n=== BO3 SECOND-BAN PHASE ORDER ===")
    print(f"  Major events:     {dict(major_ban2)}")
    print(f"  Non-Major events: {dict(non_major_ban2)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Major Swiss veto order and starter rates.")
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=resolve_canonical_path(),
        help="Path to raw HLTV matches DB or JSON file (default: config.HLTV_MATCHES_DB).",
    )
    args = parser.parse_args()
    matches = load_canonical_matches(args.raw_path, include_player_stats=False)
    analyze_matches(matches)


if __name__ == "__main__":
    main()
