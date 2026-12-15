"""Benchmark runner for pruned native RelicCoH2.exe (no-render, no-sound, no-fx, no-sleep)."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import sys

TOOLCHAIN = Path(r"F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261004\toolchain")
sys.path.insert(0, str(TOOLCHAIN / "src"))
sys.path.insert(0, str(TOOLCHAIN / "tools"))
import collect_spectator_loop as collector
from promoter_coh2.native_adapter import PinnedNativeRuntimeAdapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--battle-root", type=Path, default=Path(r"E:\work\Programming\Promoter_Game_training\battle\worker_00"))
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--tickets", type=int, default=500)
    parser.add_argument("--speed", type=float, default=200.0)
    parser.add_argument("--burst", type=int, default=1)
    parser.add_argument("--nosleep", action="store_true")
    parser.add_argument("--extra-flags", nargs="*", default=[
        "-norender", "-nosound", "-nospeech", "-nospeechcache",
        "-nofx", "-noshadows", "-noreflections", "-nodisplacement",
        "-nodebugrender", "-noprecache", "-fastload",
        "-no_multithreaded_ai", "-nophysicsthreads",
    ])
    parser.add_argument("--bridge", type=Path, default=Path(r"E:\work\Programming\Promoter_Game_training\coh2_native_gym\hook\build\bin\Release\coh2_fastsim_bridge.dll"))
    args = parser.parse_args()

    args.map = "across_the_rhine_2v2"
    args.bootstrap_timeout = 180
    args.episode_timeout = 86400
    args.per_match_timeout = 1500
    args.max_seconds = 0
    args.export_replay = False
    args.stop_file = None
    args.accepted_target = 0
    args.require_pure_observation = False

    os.environ["COH2_LOOP_LOCAL_PARTY"] = "1"
    os.environ["COH2_LOOP_LOCAL_ONLY"] = "1"
    os.environ["COH2_LOOP_OFFLINE"] = "1"
    os.environ["COH2_FASTSIM_BURST"] = str(args.burst)
    os.environ["COH2_FASTSIM_NOSLEEP"] = "1" if args.nosleep else "0"
    os.environ["COH2_FASTSIM_LOG"] = str((args.batch_root / "fastsim_perf.log").resolve())

    original_request = collector.build_request
    def renderless_request(options):
        request = original_request(options)
        return replace(request, runtime=replace(request.runtime, disable_rendering=True))
    collector.build_request = renderless_request

    def factory(options):
        base = collector.make_adapter(options)
        bridge = args.bridge.resolve()
        extra = tuple(f for f in args.extra_flags if f not in base.configuration.arguments)
        return PinnedNativeRuntimeAdapter(replace(
            base.configuration,
            hook_dll=bridge,
            expected_hook_sha256=hashlib.sha256(bridge.read_bytes()).hexdigest(),
            arguments=base.configuration.arguments + extra,
        ))

    return collector.run(args, adapter_factory=factory)


if __name__ == "__main__":
    raise SystemExit(main())
