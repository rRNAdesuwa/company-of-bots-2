"""共享配置。相对路径始终以安装目录为基准，允许显式指定外部只读输入。"""
import json
import os
from pathlib import Path

GYM = Path(__file__).resolve().parents[1]
REPO = GYM.parent


def config(name):
    return json.loads((GYM / "config" / (name + ".json")).read_text("utf-8"))


ROSTER = config("roster")
POLICY = config("policy")
TRAINING = config("training")
RUNTIME = config("runtime")
COMMANDERS = config("commanders")


def local_path(key, variable):
    return (REPO / (os.environ.get(variable) or RUNTIME[key])).resolve()


POOL = local_path("pool", "COH2_WORKER_POOL")
RULES = local_path("rules", "COH2_BLUEPRINTS")
GAME = local_path("game", "COH2_GAME_DIR")
SEED = POOL / RUNTIME["seed"]
HOSTS = tuple(ROSTER["hosts"])
ACTIONS = tuple(row["key"] for row in POLICY["actions"])
LABELS = {row["key"]: row["label"] for row in POLICY["actions"]}
if (POLICY["magic"] != "U1V2" or POLICY["head_width"] != 184 or POLICY["backbone"] != 97961
        or len(LABELS) != 24 or [r["id"] for r in POLICY["actions"]] != list(range(1, 25))
        or HOSTS != ("soviet", "german") or len({m["id"] for m in ROSTER["maps"]}) != 8):
    raise ValueError("配置与 U1V2 二进制布局或八图池不兼容")
