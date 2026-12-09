"""Pre-indexed, game-balanced sampling; no repeated million-row scans."""
from collections import defaultdict
from .action_family_sampling_v1 import family


class FamilySampler:
    def __init__(self, rows):
        self.index = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for row in rows:
            op = row['decision']['opcode']
            self.index[family(op)][op][row['game']].append(row)
        self.names = sorted(self.index)
        self.ops = {name: sorted(ops) for name, ops in self.index.items()}
        self.games = {(name, op): sorted(games) for name, ops in self.index.items() for op, games in ops.items()}

    def batch(self, step, size, rng):
        result = []
        for offset in range(size):
            name = self.names[((step-1)*size+offset) % len(self.names)]
            op = rng.choice(self.ops[name])
            game = rng.choice(self.games[name, op])
            result.append((name, rng.choice(self.index[name][op][game])))
        return result
