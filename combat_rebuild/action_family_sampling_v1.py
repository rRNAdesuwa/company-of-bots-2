"""Training strata, never runtime action restrictions or tactical rules."""
from collections import defaultdict

FAMILIES = {
    "production": {3},
    "technology_construction": {15, 45, 79},
    "skills": {13, 48},
    "direct_combat": {43, 47},
    "territory": {42},
    "movement": {38},
}


def family(opcode):
    hits = [name for name, ops in FAMILIES.items() if opcode in ops]
    assert len(hits) <= 1
    return hits[0] if hits else "support_other"


def strata(rows):
    result = defaultdict(lambda: defaultdict(list))
    for row in rows:
        op = row["decision"]["opcode"]
        result[family(op)][op].append(row)
    assert sum(len(v) for ops in result.values() for v in ops.values()) == len(rows)
    return result


def batch(rows_by_family, step, size, rng):
    names = sorted(rows_by_family)
    result = []
    # Rotating strata ensure that a rare family cannot disappear by chance.
    # The game, actor, opcode, argument and target still come from real records.
    for offset in range(size):
        name = names[((step-1)*size+offset) % len(names)]
        ops = rows_by_family[name]
        op = rng.choice(sorted(ops))
        games = defaultdict(list)
        for row in ops[op]:
            games[row["game"]].append(row)
        game = rng.choice(sorted(games))
        result.append((name, rng.choice(games[game])))
    return result
