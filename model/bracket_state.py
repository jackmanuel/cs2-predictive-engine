"""Tournament draws and editable results, indexed by zero-based entrant slot."""

from itertools import product


SWISS_POOLS = (
    {"0-0": 8},
    {"1-0": 4, "0-1": 4},
    {"2-0": 2, "1-1": 4, "0-2": 2},
    {"2-1": 3, "1-2": 3},
    {"2-2": 3},
)
SWISS_MATCH_COUNT = sum(sum(pools.values()) for pools in SWISS_POOLS)

# Valve's priority order for rounds four and five.
SIX_TEAM_PRIORITIES = (
    ((0, 5), (1, 4), (2, 3)), ((0, 5), (1, 3), (2, 4)),
    ((0, 4), (1, 5), (2, 3)), ((0, 4), (1, 3), (2, 5)),
    ((0, 3), (1, 5), (2, 4)), ((0, 3), (1, 4), (2, 5)),
    ((0, 5), (1, 2), (3, 4)), ((0, 4), (1, 2), (3, 5)),
    ((0, 2), (1, 5), (3, 4)), ((0, 2), (1, 4), (3, 5)),
    ((0, 3), (1, 2), (4, 5)), ((0, 2), (1, 3), (4, 5)),
    ((0, 1), (2, 5), (3, 4)), ((0, 1), (2, 4), (3, 5)),
    ((0, 1), (2, 3), (4, 5)),
)


def pair_pool(seeds, history, use_table=False, rematches_allowed=0):
    if not seeds:
        return []
    if use_table:
        for row in SIX_TEAM_PRIORITIES:
            pairs = [(seeds[a], seeds[b]) for a, b in row]
            if sum(b in history[a] for a, b in pairs) <= rematches_allowed:
                return pairs
        return None
    first = seeds[0]
    for i in range(len(seeds) - 1, 0, -1):
        rematch = seeds[i] in history[first]
        if rematch <= rematches_allowed:
            rest = pair_pool(seeds[1:i] + seeds[i + 1:], history, rematches_allowed=rematches_allowed - rematch)
            if rest is not None:
                return [(first, seeds[i]), *rest]
    return None


def swiss_key(round_number, pool, a, b):
    return f"{round_number}:{pool}:{min(a, b)}:{max(a, b)}"


def swiss_draw(round_number, wins, history):
    """Freeze the whole draw before applying any result from this round."""
    if round_number == 1:
        return {"0-0": [(i, i + 8) for i in range(8)]}
    pools = {pool: [] for pool in SWISS_POOLS[round_number - 1]}
    margins = [2 * w - len(opps) for w, opps in zip(wins, history)]
    for i, w in enumerate(wins):
        losses = len(history[i]) - w
        if max(w, losses) < 3:
            pools[f"{w}-{losses}"].append(i)
    draw = {}
    for pool, seeds in pools.items():
        seeds.sort(key=lambda i: (-sum(margins[j] for j in history[i]), i))
        # Relax rematch avoidance only if every higher-priority draw fails.
        for allowance in range(len(seeds) // 2 + 1):
            pairs = pair_pool(seeds, history, use_table=round_number >= 4, rematches_allowed=allowance)
            if pairs is not None:
                draw[pool] = pairs
                break
    return draw


def possible_draws(target, locks, round_number=1, wins=None, history=None):
    """Enumerate draws lazily so the intersection can stop at the first disproof."""
    if wins is None:
        wins, history = [0] * 16, [()] * 16
    draw = swiss_draw(round_number, wins, history)
    if round_number == target:
        yield draw
        return
    next_history = history.copy()
    choices = []
    for pool, pairs in draw.items():
        for a, b in pairs:
            next_history[a] += (b,)
            next_history[b] += (a,)
            key = swiss_key(round_number, pool, a, b)
            choices.append((locks[key],) if key in locks else (a, b))
    for winners in product(*choices):
        next_wins = wins.copy()
        for winner in winners:
            next_wins[winner] += 1
        yield from possible_draws(target, locks, round_number + 1, next_wins, next_history)


def guaranteed_pairs(round_number, locks, eligible):
    """Intersect actual opponent identities, even when their slot or seed order moves."""
    if not any(len(seeds) >= 2 for seeds in eligible.values()):
        return {}
    certain = None
    for draw in possible_draws(round_number, locks):
        pairs = {
            swiss_key(round_number, pool, a, b): (pool, a, b)
            for pool, seeds in eligible.items() for a, b in draw[pool]
            if a in seeds and b in seeds
        }
        certain = pairs if certain is None else {key: row for key, row in certain.items() if key in pairs}
        if not certain:
            break
    return certain


def swiss_board(picks):
    locks, rounds = {}, []
    wins, losses = [0] * 16, [0] * 16
    for r, pools in enumerate(SWISS_POOLS, 1):
        # A known pool requires an entered result in every preceding round for
        # both entrants. Only explore completions if a pair could be playable.
        eligible = {pool: set() for pool in pools}
        for i, (w, l) in enumerate(zip(wins, losses)):
            if f"{w}-{l}" in pools:
                eligible[f"{w}-{l}"].add(i)
        certain = guaranteed_pairs(r, locks, eligible)
        rows = []
        for pool, size in pools.items():
            pool_rows = []
            for key, (record, a, b) in certain.items():
                if record != pool:
                    continue
                winner = picks.get(key)
                if winner in (a, b):
                    locks[key] = winner
                    wins[winner] += 1
                    losses[b if winner == a else a] += 1
                pool_rows.append({"id": key, "pool": pool, "teams": [a, b]})
            rows.extend(pool_rows)
            rows.extend({"pool": pool} for _ in range(size - len(pool_rows)))
        rounds.append({"name": f"Round {r}", "matches": rows})
    return {"rounds": rounds, "picks": locks,
            "records": [f"{w}-{l}" for w, l in zip(wins, losses)]}


def playoff_layout(count):
    if count == 6:
        quarters = [(2, 5), (3, 4)]
        semis = [(0, "Quarter-final 1"), (1, "Quarter-final 2")]
    elif count == 8:
        quarters = [(0, 1), (2, 3), (4, 5), (6, 7)]
        semis = [("Quarter-final 1", "Quarter-final 2"), ("Quarter-final 3", "Quarter-final 4")]
    else:
        quarters = []
        semis = [(0, 1), (2, 3)]
    rounds = []
    if quarters:
        rounds.append(("Quarter-finals", "quarterfinal", [(f"Quarter-final {i}", *pair) for i, pair in enumerate(quarters, 1)]))
    rounds.append(("Semi-finals", "semifinal", [(f"Semi-final {i}", *pair) for i, pair in enumerate(semis, 1)]))
    rounds.append(("Grand final", "final", [("Grand final", "Semi-final 1", "Semi-final 2")]))
    return rounds


def playoff_board(count, picks):
    locks, rounds = {}, []
    possible = {i: [i] for i in range(count)}
    for name, _, fixtures in playoff_layout(count):
        matches = []
        for label, left, right in fixtures:
            sides = [possible[left], possible[right]]
            options = sides[0] + sides[1]
            winner = picks.get(label)
            if [winner] in sides:
                locks[label] = winner
            possible[label] = [winner] if label in locks else options
            matches.append({"id": label, "sources": [left, right], "sides": sides})
        rounds.append({"name": name, "matches": matches})
    return {"rounds": rounds, "picks": locks}


def tournament_board(count, picks):
    if not isinstance(picks, dict) or any(type(v) is not int or not 0 <= v < count for v in picks.values()):
        raise ValueError("Each result must identify a winning entrant.")
    if count == 16:
        return swiss_board(picks)
    if count in (4, 6, 8):
        return playoff_board(count, picks)
    raise ValueError("Choose a 4-, 6-, or 8-team playoff or a 16-team Swiss stage.")
