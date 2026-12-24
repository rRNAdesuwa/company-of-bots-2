"""Shared visible 1× adapter. Launch and evidence checks live in realtime_demo."""
import ctypes
from contextlib import contextmanager
import os
import re
import struct
import tempfile

import smoke_gym
from smoke_gym import NativeAdapterConfiguration, PinnedNativeRuntimeAdapter
from smoke_gym import _render_hosted_match_lua, CAPABILITY_MARKER_NAME
from replay_archive import archive_replay
from promoter_coh2.settings import local_path

DUPLEX = local_path("duplex", "COH2_DUPLEX_WEIGHTS")


class VisibleAdapter(PinnedNativeRuntimeAdapter):
    """The base adapter adds -window unconditionally, even for a presenting game."""
    def _background_arguments(self):
        args = super()._background_arguments()
        cfg = self.configuration
        if cfg.hide_game_window or cfg.isolate_game_desktop or cfg.launch_via_steam:
            raise ValueError("Visible direct launch only")
        if "-window" in cfg.arguments:
            return args
        # Keep the base argument filtering, preflight, Steam registration and authorization.
        return tuple(arg for arg in args if arg.casefold() != "-window")


def desktop_mode():
    # DEVMODEW, ENUM_CURRENT_SETTINGS. Physical pixels even with desktop DPI scaling.
    mode = ctypes.create_string_buffer(220)
    struct.pack_into("<H", mode, 68, len(mode))  # dmSize
    if not ctypes.windll.user32.EnumDisplaySettingsW(None, -1, mode):
        raise OSError("Cannot read primary display mode")
    width, height, _, hz = struct.unpack_from("<4I", mode, 172)
    if not width or not height or hz < 2:
        raise ValueError("Incomplete desktop mode")
    return width, height, hz


def demo_display(user, windowed):
    if windowed:
        return {"windowed": True}, ("-window", "-refresh", "60")
    width, height, hz = desktop_mode()
    path = user / "configuration_system.lua"
    if path.resolve() != path or path.stat().st_nlink != 1 or path.parent.name != "user":
        raise ValueError("Expected private display configuration")
    data = path.read_bytes()
    for key, value in dict(window=0, width=width, height=height,
                           refreshratenumerator=hz*100, refreshratedenominator=100).items():
        pattern = rb'(setting\s*=\s*"' + key.encode() + rb'"\s*,\s*value\s*=\s*)\d+'
        data, n = re.subn(pattern, lambda m: m[1] + str(value).encode(), data)
        if n != 1:
            raise ValueError(f"Expected one private display setting {key}")
    path.write_bytes(data)
    return dict(windowed=False, width=width, height=height, hz=hz), ()


@contextmanager
def duel_environment(stage, batch, faction, diff, model, worker_id, traj_dir, map_idx=0):
    logs = batch / "bridge"
    logs.mkdir()
    old_temp = tempfile.tempdir
    settings = {
        "COH2_LOOP_LOCAL_PARTY": "1", "COH2_LOOP_LOCAL_ONLY": "1", "COH2_LOOP_OFFLINE": "1",
        "PROMOTER_FOW_PROBE": "0", "COH2_FASTSIM_BURST": "1", "COH2_FASTSIM_NOSLEEP": "0",
        "COH2_FASTSIM_SKIP_UI": "0", "COH2_FASTSIM_LOG": str(batch / f"perf_{faction}_rt.log"),
        "COH2AILAB_LOG_DIR": str(logs), "COH2_GYM_MODEL_PATH": str(model),
        "COH2_GYM_TRACE_DIR": str(batch), "COH2_GYM_TRAJ_DIR": str(traj_dir),
        "COH2_GYM_FACTION": faction, "COH2_GYM_DIFF": str(diff), "COH2_GYM_EXPLORE": "0",
        "COH2_GYM_WORKER_ID": str(worker_id), "COH2_GYM_MAP_IDX": str(map_idx),
        "COH2_GYM_GERMAN_1V1": "1" if faction == "german" else None,
        "COH2_GYM_VISIBLE_DUEL_STAGE": str(stage) if faction == "german" else None,
        "COH2_LOOP_GERMAN_1V1": None, "COH2_GYM_LEGACY_EVAL": None,
        "COH2_GYM_SHADOW_QUEUE": None, "COH2_GYM_SELFPLAY": None, "COH2_GYM_HF_BIAS": None,
    }
    previous = {k: os.getenv(k) for k in settings}
    def apply(values):
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    try:
        tempfile.tempdir = str(logs)
        apply(settings)
        yield logs
    finally:
        apply(previous)
        tempfile.tempdir = old_temp
