"""Launch the protected visible duel with an isolated, pinned TTC2 configuration."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import realtime_duel as rt
import tactical_v2_ppo as ppo


def visible_adapter(bases):
    """Give this invocation its own pin table. Never replace shared P4 globals."""
    spec = importlib.util.spec_from_file_location("ttc2_visible_adapter",rt.__file__)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    demo.CHAMPIONS = {fac:b.path for fac,b in bases.items()}
    demo.CHAMPION_SHA256 = {fac:b.sha256 for fac,b in bases.items()}
    if demo.V2_BRIDGE.resolve(strict=True)!=rt.V2_BRIDGE:
        raise ValueError("Expected the private realtime_tactical_v2 bridge")
    return demo


def main():
    if "--tactical-v2" not in sys.argv[1:] and not any(x in sys.argv[1:] for x in ("--help","-h")):
        return rt.main()  # Original P4 R3/R4 CLI, pins and default behaviour.

    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--tactical-v2",action="store_true",required=True,
                        help="Without this flag all arguments go to the original P4 entry point")
    parser.add_argument("--base-backbone",choices=ppo.BACKBONES,default=ppo.DEFAULT_BACKBONE)
    parser.add_argument("--faction",choices=["both",*ppo.sp.SIDES],default="both")
    parser.add_argument("--map",default="across_the_rhine_2v2")
    parser.add_argument("--tactical-v2-model",type=Path)
    parser.add_argument("--export-playback",action="store_true")
    parser.add_argument("--windowed",action="store_true")
    parser.add_argument("--with-sound",action="store_true")
    parser.add_argument("--no-duplex",action="store_true")
    parser.add_argument("--smoke-seconds",type=int,choices=range(30,61),metavar="30..60",default=0)
    parser.add_argument("--out-root",type=Path)
    a = parser.parse_args()
    if a.faction=="both" and (a.tactical_v2_model or a.smoke_seconds):
        parser.error("Select a single faction for a model override or a short smoke")
    sides = range(2) if a.faction=="both" else [ppo.sp.SIDES.index(a.faction)]
    bases = {ppo.sp.SIDES[j]:ppo.backbone(j,a.base_backbone) for j in sides}
    demo = visible_adapter(bases)
    actors = ({sides[0]:a.tactical_v2_model.resolve(strict=True)} if a.tactical_v2_model else
              ppo.eval_sources(sides,None,a.base_backbone))
    # Validate the full pair before the first visible session.
    for j,path in actors.items():
        ppo.verify_actor_base(path,j,a.base_backbone)
        demo.tactical_weights(ppo.sp.SIDES[j],path,True)
    out = a.out_root or rt.GYM/time.strftime("eval_realtime_d3_%Y%m%d_%H%M%S")
    for j,path in actors.items():
        fac = ppo.sp.SIDES[j]
        demo.run_one_realtime(fac,bases[fac].path,out,map_id=a.map,export_playback=a.export_playback,
            smoke_seconds=a.smoke_seconds,windowed=a.windowed,duplex=not a.no_duplex,with_sound=a.with_sound,
            tactical_branch=False,tactical_v2=True,tactical_v2_model=path)


if __name__=="__main__":
    main()
