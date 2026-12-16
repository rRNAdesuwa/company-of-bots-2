"""Disposable silent private desktops for audited matches and the field construction probe."""
import argparse
import concurrent.futures
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

import isolated_stage
import realtime_duel as rt
import smoke_gym as gym

MAPS = ("across_the_rhine_2v2", "arnhem_checkpoint", "crossing_in_the_woods", "angoville",
        "crossroads", "caen", "bayeux", "novgorod_outskirts")
ROOT = rt.GYM / "realtime_tactics_audit/p2_p3"
GEN = {"soviet": 1587, "german": 1595}


def single(folder, side, index, arm):
    probe = arm in ("field", "idle")
    diff = 1 if probe else 3
    model = rt.CHAMPIONS[side]
    if not probe:
        data = model.read_bytes()
        _, fac, gen, _, count = struct.unpack_from("<16s4i",data)
        if (fac,gen,count,len(data)) != (int(side=="german"),GEN[side],97961,391892):
            raise ValueError("unexpected champion")
    folder.mkdir(parents=True, exist_ok=False)
    job = folder / "job"
    job.mkdir()
    request = gym.build_1v1_request(MAPS[index], own_faction=side, diff=diff, tickets=500)
    request = replace(request, runtime=replace(request.runtime,speed=1.0, disable_rendering=False))
    if request.validate() or request.runtime.save_replays or request.runtime.export_replays_to_playback:
        raise ValueError(request.validate())
    script = job / "promoter_session.lua"
    script.write_text(rt._render_hosted_match_lua(request), encoding="utf8", newline="\n")
    result = dict(faction=side, map=MAPS[index], arm=arm, sequence=0)
    with isolated_stage.private_archive_pool(human=True):
        stage = Path(os.environ["COH2_GYM_ARCHIVES"]).parent / f"stage_{os.getpid()}"
        with rt.duel_environment(stage, folder, side, diff, "" if probe else model, index, folder) as logs:
            for k in ("TRACE_DIR","VISIBLE_DUEL_STAGE","EXT_SCAR","DUPLEX_MJA","ANNEAL"):
                os.environ.pop("COH2_GYM_"+k, None)
            os.environ.update(COH2_FASTSIM_BURST="8", COH2_FASTSIM_NOSLEEP="1", COH2_FASTSIM_SKIP_UI="1",
                COH2_GYM_MAP_IDX=str(index), COH2_GYM_AT_AUDIT=str(int(not probe)),
                COH2_GYM_SAFE_REVERSE=str(int(arm in ("R","P"))), COH2_GYM_SAFE_ANTI_ARMOR=str(int(arm=="P")))
            scar = gym.build_gym_scar(folder/"session.scar", side, diff, german_1v1=side=="german")
            if probe:
                from fieldcraft_exec import make_probe
                make_probe(scar, idle=arm=="idle")
            elif arm=="P" and "SAFE_AT " not in scar.read_text("utf8"):
                raise RuntimeError("missing anti-armor layer")
            manifest = isolated_stage.stage_private(stage, scar, True)
            isolated_stage.select_duel_faction(stage, side)
            user = Path(manifest["user_data"])
            # Block the native temp writer before launch, even if no export is requested.
            blocker = user / "playback"
            barrier = blocker / "temp.rec" / "no_recording"
            barrier.parent.mkdir(parents=True,exist_ok=False)
            barrier.touch()
            gym.register_battle_build(manifest)
            cfg = rt.NativeAdapterConfiguration(
                policy_path=Path(manifest["authorization"]),
                arguments=("-multiple_instances","-userdir",str(user),"-window","-nomovies",
                           "-refresh","60",*gym.PRUNE_FLAGS),
                required_steam_launch_options=("-window","-nomovies","-nosound"),launch_via_steam=False,
                hook_dll=gym.BRIDGE_DLL,expected_hook_sha256=hashlib.sha256(gym.BRIDGE_DLL.read_bytes()).hexdigest(),
                control_pipe_prefix="COH2AILAB_LOOP_CTL_",bootstrap_marker_name=rt.CAPABILITY_MARKER_NAME,
                session_scar_path=Path(manifest["scar"]),expected_session_scar_sha256=manifest["scar_sha256"],
                capability_session_observer=True,session_loop=True,hide_game_window=False,
                isolate_game_desktop=True,visibility_probe_enabled=False,bootstrap_timeout=150.0,
                restart_timeout=25.0,bridge_time_scale=1.0,user_data_root=user,
                replay_root=blocker,game_module_name="Coh2Battle.exe")
            adapter = rt.PinnedNativeRuntimeAdapter(cfg)
            session = adapter.launch(request, job)
            print("owned PID",session.pid,flush=True)
            result.update(pid=session.pid, private=cfg.isolate_game_desktop, scar=manifest["scar_sha256"])
            try:
                if not adapter.authorize(session).native_path_intact:
                    raise RuntimeError("session authorization failed")
                boot = adapter.bootstrap(session,request,script,1)
                if boot.failure or not boot.start_called:
                    raise RuntimeError(f"bootstrap failed: {boot}")
                log = logs / f"coh2_frame_bridge_{session.pid}.log"
                start = time.monotonic()
                if probe:
                    while time.monotonic()-start<125:
                        data = log.read_text("utf8",errors="replace")
                        if any(x in data for x in ("PROBE_ERROR","Gym_Init ERR","GYM_STEP #")):
                            raise RuntimeError(data[-900:])
                        if "PROBE_DONE" in data:
                            break
                        time.sleep(.3)
                    else:
                        raise TimeoutError("field probe failed")
                else:
                    rt._watch(adapter,session,log,result,side,3,GEN[side],480)
                    for _ in range(50):
                        data = log.read_text("utf8",errors="replace")
                        if "GYM_TRAJ_COMMIT ep=1 " in data:
                            break
                        time.sleep(.1)
                    if not result.get("winner_team") or not rt.verify_start(data,side,3,GEN[side]) or not all(
                            x in data for x in ("OPP_AI_VERIFIED","GYM_EP_END ep=1 ","AT_TOTAL ","GYM_TRAJ_COMMIT ep=1 ")):
                        raise RuntimeError("unverified episode")
                    if any(x in data for x in (" ERR:", "AT_AUDIT error","SAFE_AT error","fallback=error")):
                        raise RuntimeError("SCAR error")
                result["wall_s"] = round(time.monotonic()-start,2)
            finally:
                try:
                    closed = adapter.shutdown(session)
                finally:
                    for traj in folder.glob("*.traj*"):
                        traj.unlink()
                if (user/"warnings.log").exists():
                    shutil.copy2(user/"warnings.log",job)
                if not closed.process_exited or not closed.loose_files_restored or closed.details.get("failures"):
                    raise RuntimeError(f"incomplete shutdown: {closed}")
                if not barrier.is_file() or any(p.is_file() for p in user.rglob("*.rec")):
                    raise RuntimeError("replay blocker failed")
                result.update(exited=True, replay_blocked=True)
    (folder/"result.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result, flush=True)


def batch(root, arms, sides, indices, jobs):
    root.mkdir(parents=True,exist_ok=True)
    def launch(task):
        side,idx,arm = task
        name = f"{side}_{idx}_{arm}"
        folder = root/name
        if (folder/"result.json").is_file():
            return 0
        with (root/(name+".log")).open("x",encoding="utf8") as log:
            rc = subprocess.call([sys.executable,"-B","-u",__file__,str(folder),"--single",
                                  "--side",side,"--indices",str(idx),"--arms",arm],
                                 stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        print(name,rc,flush=True)
        return rc
    tasks = [(side,i,a) for i in indices for side in sides for a in (arms if i%2==0 else arms[::-1])]
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        codes=list(pool.map(launch,tasks))
    return int(any(codes))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--arms",nargs="+",choices=["B","R","P","field","idle"],required=True)
    parser.add_argument("--side",nargs="+",choices=GEN,default=list(GEN))
    parser.add_argument("--indices",type=int,nargs="+",choices=range(8),default=list(range(8)))
    parser.add_argument("--jobs",type=int,choices=range(1,9),default=6)
    parser.add_argument("--single",action="store_true")
    args=parser.parse_args()
    dest=(ROOT/args.directory).resolve()
    if not dest.is_relative_to(ROOT):
        parser.error("output must be inside the audit directory")
    if args.single:
        single(dest,args.side[0],args.indices[0],args.arms[0])
    else:
        sys.exit(batch(dest,args.arms,args.side,args.indices,args.jobs))
