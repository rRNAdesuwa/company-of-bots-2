"""MJA4 的固定接口和离线训练配置。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "architecture.json").read_text("utf8"))
if SPEC["format"] != "MJA4" or SPEC["embedding"] or SPEC["language"] != "zh":
    raise ValueError("需要纯中文、无 Embedding 的 MJA4 配置")
PATHS = {k: ROOT / v for k, v in SPEC["paths"].items()}
