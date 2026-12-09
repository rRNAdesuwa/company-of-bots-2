from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib"))
import matplotlib.pyplot as plt

from .bridge import emit_command
from .env import PromoterCOH2Env


def train(episodes: int, output: Path):
    env = PromoterCOH2Env(max_steps=30)
    rows = []
    for episode in range(episodes):
        _, _ = env.reset(seed=42 + episode); total = 0.0; start = time.perf_counter(); done = False
        while not done:
            _, reward, done, truncated, _ = env.step(env.action_space.sample()); total += reward; done |= truncated
        rows.append((episode, time.perf_counter() - start, total))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerows(rows)  # intentionally headerless
    plt.plot([r[0] for r in rows], [r[1] for r in rows], marker="o")
    plt.xlabel("episode"); plt.ylabel("seconds"); plt.tight_layout(); plt.savefig(output / "episode_time.png"); plt.close()


def main():
    parser = argparse.ArgumentParser(prog="cohtrain")
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train"); p_train.add_argument("--episodes", type=int, default=5); p_train.add_argument("--mode", default="mock"); p_train.add_argument("--output", type=Path, default=Path("runs/latest"))
    p_bridge = sub.add_parser("bridge"); p_bridge.add_argument("--once", action="store_true"); p_bridge.add_argument("--output", type=Path, default=Path("runtime/commands/command.json"))
    args, extras = parser.parse_known_args()
    if args.command == "train": train(args.episodes, args.output)
    else: emit_command(args.output, {"action": "noop", "parameters": {"extra_cli": extras}})


if __name__ == "__main__": main()
