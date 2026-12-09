"""One capacity-limited continuation, separately accounted from the old 815 games."""
from pathlib import Path
from .compact import W
DATA=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68')
ROOT=DATA/'diagnostics/combat_rebuild_20261026/standard_storage_001'
OUT=W/'combat_rebuild/standard_storage_20261026'
READY=W/'fresh_start_20261006_trial/native_live_ui_candidate_v102/DIAGNOSTIC_NATIVE.json'
READY_SHA='48b9cc0de1b7719f06489a2f42f4c495280bbff18afeb9a728d6687a4ecd9f9c'
MIN_FREE=200*1024**3
START_FREE=300*1024**3
INFLIGHT_RESERVE_PER_GAME=10*1024**3
LANES=8

def may_launch(free,active,started):
    """Keep 200 GiB plus a bounded reserve for every in-flight lifetime."""
    floor=MIN_FREE+INFLIGHT_RESERVE_PER_GAME*(active+1)
    return free>=max(floor,START_FREE if not started else 0) and active<LANES
