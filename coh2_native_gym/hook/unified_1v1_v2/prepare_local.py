"""在本机校验已有正版资源。只有 --stage 才会准备新的私有目录。"""
import argparse
import json

import safety
from policy import ROOT, require
from promoter_coh2.settings import GAME, RULES, SEED
from promoter_coh2.battle_runtime import register_battle_build, stage_battle_instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true", help="首次从正版安装准备私有副本及自研规则包")
    args = parser.parse_args()
    safety.no_games()
    require((GAME / "RelicCoH2.exe").is_file(), "请设置 COH2_GAME_DIR 指向正版游戏目录")
    require(RULES.is_file(), "请设置 COH2_BLUEPRINTS 指向本人本地的 blueprints.jsonl")
    if args.stage:
        from build import build
        require(not SEED.exists(), "私有目录已存在，请先运行不带 --stage 的检查")
        require(not (safety.CM / "cm_pair_vp.sga").exists(), "已有规则包，请先检查其来源")
        require((GAME / "Archive.exe").is_file(), "缺少本地 Archive.exe")
        require(not SEED.is_relative_to(GAME) and not GAME.is_relative_to(SEED), "请分开游戏与私有目录")
        safety.no_games()
        info = stage_battle_instance(GAME, SEED, ROOT / "session.scar", engine_threads=2, human_vs_ai=True)
        register_battle_build(info)
        safety.personal()
        build("B")
    else:
        require((SEED / "manifest.json").is_file(), "缺少私有副本，请检查 COH2_WORKER_POOL")
        register_battle_build(json.loads((SEED / "manifest.json").read_text("utf8")))
    print(json.dumps(safety.authorized(), ensure_ascii=False))


if __name__ == "__main__":
    main()
