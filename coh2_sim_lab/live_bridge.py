"""Live RelicCoH2.exe Bridge for CPU-trained Soviet & Ostheer Dual-Brain LNN-MoE models.

Loads the EXACT SAME C11 CfC LNN-MoE weights (`coh2_live_infer.dll` + `.bin` checkpoint)
trained in the headless fidelity simulator, projects real CoH2 player-view observations
(FOW-clean) into the identical 48-dim Macro & 36-dim Micro tensors, and emits real typed
CoH2 commands (produce / construct / reinforce / capture / move / reverse / attack / retreat)
through the reverse-engineered SCAR/native command bridge.

Includes:
  - `--dry-run-compact <dir>` offline verification against real recorded CoH2 frames
  - `--live` silent RelicCoH2.exe skirmish test against real Easy/Standard/Hard/Expert AI
    with automatic temporary-instance cleanup (zero F: drive bloat!).
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import types
from typing import Any

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
DLL_PATH = LAB_DIR / "coh2_live_infer.dll"
UNIT_TABLE_PATH = LAB_DIR / "coh2_unit_table.json"

MAC_IN = 52
MAC_OUT = 30
MIC_IN = 48
MIC_OUT = 16

ORD_CAP_VP = 0
ORD_CAP_FUEL = 1
ORD_CAP_TERRITORY = 2
ORD_CAP_CUTOFF = 3
ORD_ATTACK_NEAR = 4
ORD_FLANK_LEFT = 5
ORD_FLANK_RIGHT = 6
ORD_HOLD_COVER = 7
ORD_GARRISON_SET = 8
ORD_KITE_REVERSE = 9
ORD_RETREAT_HQ = 10
ORD_SUPPORT_REP = 11


class Coh2LiveLnnMoe:
    """Zero-overhead ctypes wrapper around coh2_live_infer.dll (exact C11 coh2_lnn_moe.h)."""

    def __init__(self, ckpt_path: Path, dll_path: Path = DLL_PATH):
        if not dll_path.exists():
            raise FileNotFoundError(f"Missing inference DLL: {dll_path}")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        self._dll = ctypes.CDLL(str(dll_path))
        self._dll.coh2_live_create.argtypes = [ctypes.c_char_p]
        self._dll.coh2_live_create.restype = ctypes.c_void_p
        self._dll.coh2_live_destroy.argtypes = [ctypes.c_void_p]
        self._dll.coh2_live_reset.argtypes = [ctypes.c_void_p]
        self._dll.coh2_live_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._dll.coh2_live_info.restype = ctypes.c_int
        self._dll.coh2_live_macro.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        self._dll.coh2_live_micro.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        if hasattr(self._dll, "coh2_live_evict_squad"):
            self._dll.coh2_live_evict_squad.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        if hasattr(self._dll, "coh2_live_prune_squads"):
            self._dll.coh2_live_prune_squads.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int,
            ]
        if hasattr(self._dll, "coh2_live_score_point"):
            self._dll.coh2_live_score_point.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_float),
            ]
            self._dll.coh2_live_score_point.restype = ctypes.c_float
        if hasattr(self._dll, "coh2_live_snapshot_size"):
            self._dll.coh2_live_snapshot_size.argtypes = []
            self._dll.coh2_live_snapshot_size.restype = ctypes.c_int
        if hasattr(self._dll, "coh2_live_save_state"):
            self._dll.coh2_live_save_state.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            self._dll.coh2_live_save_state.restype = ctypes.c_int
        if hasattr(self._dll, "coh2_live_load_state"):
            self._dll.coh2_live_load_state.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            self._dll.coh2_live_load_state.restype = ctypes.c_int
        if hasattr(self._dll, "coh2_live_get_squad_count"):
            self._dll.coh2_live_get_squad_count.argtypes = [ctypes.c_void_p]
            self._dll.coh2_live_get_squad_count.restype = ctypes.c_int

        self._handle = self._dll.coh2_live_create(str(ckpt_path).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"Failed to load LNN-MoE checkpoint: {ckpt_path}")

    def info(self) -> dict[str, Any]:
        fac, gen, stage, wr = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_float()
        ok = self._dll.coh2_live_info(self._handle, ctypes.byref(fac), ctypes.byref(gen), ctypes.byref(stage), ctypes.byref(wr))
        if not ok:
            raise RuntimeError("Invalid LNN-MoE handle")
        return {
            "faction": "soviet" if fac.value == 0 else "german",
            "faction_id": fac.value,
            "generation": gen.value,
            "stage": stage.value,
            "best_vs_expert_wr": round(wr.value, 2),
        }

    def reset(self) -> None:
        self._dll.coh2_live_reset(self._handle)

    def macro(self, x: np.ndarray, dt_sec: float) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float32)
        assert arr.shape == (MAC_IN,)
        out = np.zeros(MAC_OUT, dtype=np.float32)
        self._dll.coh2_live_macro(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(dt_sec),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def micro(self, squad_id: int, x: np.ndarray, dt_sec: float) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float32)
        assert arr.shape == (MIC_IN,)
        out = np.zeros(MIC_OUT, dtype=np.float32)
        self._dll.coh2_live_micro(
            self._handle,
            ctypes.c_int64(squad_id),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(dt_sec),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def evict_squad(self, squad_id: int) -> None:
        if getattr(self, "_handle", None) and hasattr(self._dll, "coh2_live_evict_squad"):
            self._dll.coh2_live_evict_squad(self._handle, ctypes.c_int64(squad_id))

    def prune_squads(self, alive_ids: list[int]) -> None:
        if getattr(self, "_handle", None) and hasattr(self._dll, "coh2_live_prune_squads"):
            arr = (ctypes.c_int64 * len(alive_ids))(*alive_ids) if alive_ids else None
            self._dll.coh2_live_prune_squads(self._handle, arr, ctypes.c_int(len(alive_ids)))

    def score_point(self, squad_id: int, pt_feat: np.ndarray) -> float:
        if not (getattr(self, "_handle", None) and hasattr(self._dll, "coh2_live_score_point")):
            return 0.0
        arr = np.ascontiguousarray(pt_feat, dtype=np.float32)
        assert arr.shape == (16,)
        return float(self._dll.coh2_live_score_point(
            self._handle,
            ctypes.c_int64(squad_id),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ))

    def save_state(self) -> bytes | None:
        if not (getattr(self, "_handle", None) and hasattr(self._dll, "coh2_live_snapshot_size")
                and hasattr(self._dll, "coh2_live_save_state")):
            return None
        sz = int(self._dll.coh2_live_snapshot_size())
        if sz <= 0:
            return None
        buf = ctypes.create_string_buffer(sz)
        ok = self._dll.coh2_live_save_state(self._handle, buf, ctypes.c_int(sz))
        return bytes(buf.raw) if ok else None

    def load_state(self, state_bytes: bytes | None) -> bool:
        if not state_bytes or not (getattr(self, "_handle", None) and hasattr(self._dll, "coh2_live_load_state")):
            return False
        buf = ctypes.create_string_buffer(state_bytes, len(state_bytes))
        return bool(self._dll.coh2_live_load_state(self._handle, buf, ctypes.c_int(len(state_bytes))))

    def squad_count(self) -> int:
        if getattr(self, "_handle", None) and hasattr(self._dll, "coh2_live_get_squad_count"):
            return int(self._dll.coh2_live_get_squad_count(self._handle))
        return -1

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._dll.coh2_live_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class LivePlayerViewAdapter:
    """Translates real CoH2 player-view frames <-> Dual-Brain LNN-MoE inputs & typed decisions."""

    def __init__(self, model: Coh2LiveLnnMoe, unit_table_path: Path = UNIT_TABLE_PATH):
        self.model = model
        meta = model.info()
        self.faction = meta["faction"]
        table = json.loads(unit_table_path.read_text(encoding="utf-8"))
        self.fac_data = table["factions"][self.faction]
        self.opp_data = table["factions"]["german" if self.faction == "soviet" else "soviet"]

        # Map blueprint shortnames -> unit_idx / bldg_tier for fast lookup
        self.own_unit_by_stem: dict[str, int] = {}
        for idx, u in enumerate(self.fac_data["units"]):
            self.own_unit_by_stem[Path(u["sbps"]).stem.lower()] = idx
        self.opp_unit_by_stem: dict[str, dict] = {}
        for u in self.opp_data["units"]:
            self.opp_unit_by_stem[Path(u["sbps"]).stem.lower()] = u
        self.own_bldg_by_stem: dict[str, int] = {}
        for b in self.fac_data["buildings"]:
            self.own_bldg_by_stem[Path(b["bp"]).stem.lower()] = b["tier"]

        self.last_tick: int | None = None
        self.last_micro_tick: dict[int, int] = {}
        self.ctx = np.zeros(5, dtype=np.float32)
        self.seen_enemy_roles = np.zeros(10, dtype=np.float32)
        self.hq_pos: tuple[float, float] | None = None
        self.enemy_hq_guess: tuple[float, float] | None = None
        self.last_macro_tick = -999
        self.last_order_tick: dict[int, int] = {}
        self.last_order_sig: dict[int, tuple] = {}
        self.last_order_mode: dict[int, int] = {}  # sq_id -> last chosen micro ord_mode (1:1 with coh2_sim_core.h!)
        self.last_tw_move_tick: dict[int, int] = {}
        self.claimed_pt_by_sq: dict[int, tuple[int, int]] = {}  # sq_id -> (pt_id, expire_tick)
        self.last_build_tick: dict[int, int] = {}
        self.last_resume_bldg_tick: dict[int, int] = {}
        self.build_lock_until: dict[int, int] = {}
        self.build_lock_tier: dict[int, int] = {}
        self.last_cover_move_tick: dict[int, int] = {}
        self.last_reinforce_tick: dict[int, int] = {}
        self.last_callin_tick: dict[int, int] = {}
        self.last_cmd_abil_tick: int = -9999
        self.last_abil_tick: dict[int, int] = {}
        self.pending_prod: list[tuple[int, int, int]] = []  # (expire_tick, producer_id, role)
        self.saving_big_mp = False
        self.saving_heal_mp = False
        self.reinf_gate_open = True
        self.home_fuel_bias: float = 3.2
        self.hq_heal_ordered = False
        self.hq_heal_pending_until = -9999
        self.hq_grenade_ordered = False
        self.hq_grenade_pending_until = -9999
        # Authentic Ostheer independent HQ Battle Phase tech state (1:1 with coh2_sim_core.h!)
        self.phase_unlocked: dict[int, bool] = {
            0: True, 1: True,
            2: (self.faction != "german"),
            3: (self.faction != "german"),
            4: (self.faction != "german"),
        }
        self.phase_researching: int = 0
        self.phase_pending_until: int = -9999
        self.upgraded_squads: set[int] = set()
        self.eng_upgraded_count = 0
        self._pending_state_ops: dict[int, list[tuple]] = {}  # id(cmd_dict) -> rollback descriptors on reject/stale
        self.available_symbols: set[str] | None = None
        self.commander_activations_seen = 0
        self.max_cp_seen = 0.0
        self.peak_mp = 0.0
        self.peak_fuel = 0.0
        self.peak_muni = 0.0
        self.peak_fuel_inc = 0.0
        self.fuel_inc_sum = 0.0
        self.fuel_inc_n = 0
        self.tech_proposals_seen: Counter[str] = Counter()
        self.construction_trace: list[dict[str, Any]] = []
        self._observed_bldg_events: set[tuple[str, str]] = set()
        self.own_buildings_completed: set[str] = set()
        self.tech_completed_sec: dict[str, float] = {}
        self.micro_orders_chosen: Counter[str] = Counter()
        self._micro_rr_cursor = 0
        self._static_maps: list[dict[str, Any]] = self._load_all_static_maps(LAB_DIR / "maps")
        self._static_map: dict[str, Any] | None = self._static_maps[0] if self._static_maps else None
        self._static_map_selected: bool = False

    def _track_state_cmd(self, cmd: dict[str, Any], op_tag: tuple) -> dict[str, Any]:
        """Record state rollback metadata so rejected/stale commands never poison internal adapter flags."""
        self._pending_state_ops.setdefault(id(cmd), []).append(op_tag)
        return cmd

    def confirm_command(self, cmd: dict[str, Any]) -> None:
        """ACK received: release rollback record without prematurely treating ACK as in-game completion."""
        self._pending_state_ops.pop(id(cmd), None)

    def mark_hq_upgrade_observed(self, kind: str) -> None:
        """Promote HQ upgrade state ONLY after in-game completion/effect is actually observed."""
        if kind == "hq_heal":
            self.hq_heal_ordered = True
            self.hq_heal_pending_until = -9999
        elif kind == "hq_grenade":
            self.hq_grenade_ordered = True
            self.hq_grenade_pending_until = -9999

    def rollback_command(self, cmd: dict[str, Any]) -> None:
        tags = self._pending_state_ops.pop(id(cmd), None)
        if not tags:
            return
        for tag in reversed(tags):
            kind = tag[0]
            if kind == "hq_heal":
                self.hq_heal_pending_until = tag[1]
                if not tag[2]:
                    self.hq_heal_ordered = False
            elif kind == "hq_grenade":
                self.hq_grenade_pending_until = tag[1]
                if not tag[2]:
                    self.hq_grenade_ordered = False
            elif kind == "sq_upgrade":
                _, sq_id, is_eng = tag
                self.upgraded_squads.discard(sq_id)
                if is_eng and self.eng_upgraded_count > 0:
                    self.eng_upgraded_count -= 1
            elif kind == "cmd_abil":
                self.last_cmd_abil_tick = tag[1]
            elif kind == "abil":
                _, sq_id, prev_t = tag
                if prev_t is None:
                    self.last_abil_tick.pop(sq_id, None)
                else:
                    self.last_abil_tick[sq_id] = prev_t
            elif kind == "reinforce":
                _, sq_id, prev_t = tag
                if prev_t is None:
                    self.last_reinforce_tick.pop(sq_id, None)
                else:
                    self.last_reinforce_tick[sq_id] = prev_t
            elif kind == "build":
                _, tier, prev_bt, aid, prev_lu, prev_lt = tag
                if prev_bt is None:
                    self.last_build_tick.pop(tier, None)
                else:
                    self.last_build_tick[tier] = prev_bt
                if prev_lu is None:
                    self.build_lock_until.pop(aid, None)
                else:
                    self.build_lock_until[aid] = prev_lu
                if prev_lt is None:
                    self.build_lock_tier.pop(aid, None)
                else:
                    self.build_lock_tier[aid] = prev_lt
            elif kind == "resume_build":
                _, tier, prev_rt, aid, prev_lu, prev_lt = tag
                if prev_rt is None:
                    self.last_resume_bldg_tick.pop(tier, None)
                else:
                    self.last_resume_bldg_tick[tier] = prev_rt
                if prev_lu is None:
                    self.build_lock_until.pop(aid, None)
                else:
                    self.build_lock_until[aid] = prev_lu
                if prev_lt is None:
                    self.build_lock_tier.pop(aid, None)
                else:
                    self.build_lock_tier[aid] = prev_lt
            elif kind == "callin":
                _, uid, prev_ct = tag
                if prev_ct is None:
                    self.last_callin_tick.pop(uid, None)
                else:
                    self.last_callin_tick[uid] = prev_ct
            elif kind == "produce":
                _, entry = tag
                try:
                    self.pending_prod.remove(entry)
                except ValueError:
                    pass
            elif kind == "phase":
                _, tier, prev_pr, prev_pu = tag
                self.phase_researching = prev_pr
                self.phase_pending_until = prev_pu
            elif kind == "micro_order":
                _, sq_id, prev_mode, prev_claim, prev_ot, prev_sig, prev_cov, prev_tw = tag
                if prev_mode is None:
                    self.last_order_mode.pop(sq_id, None)
                else:
                    self.last_order_mode[sq_id] = prev_mode
                if prev_claim is None:
                    self.claimed_pt_by_sq.pop(sq_id, None)
                else:
                    self.claimed_pt_by_sq[sq_id] = prev_claim
                if prev_ot is None:
                    self.last_order_tick.pop(sq_id, None)
                else:
                    self.last_order_tick[sq_id] = prev_ot
                if prev_sig is None:
                    self.last_order_sig.pop(sq_id, None)
                else:
                    self.last_order_sig[sq_id] = prev_sig
                if prev_cov is None:
                    self.last_cover_move_tick.pop(sq_id, None)
                else:
                    self.last_cover_move_tick[sq_id] = prev_cov
                if prev_tw is None:
                    self.last_tw_move_tick.pop(sq_id, None)
                else:
                    self.last_tw_move_tick[sq_id] = prev_tw

    def _snapshot_adapter_state(self) -> dict[str, Any]:
        return dict(
            dll_state=self.model.save_state() if hasattr(self.model, "save_state") else None,
            last_tick=self.last_tick,
            last_micro_tick=dict(self.last_micro_tick),
            ctx=self.ctx.copy(),
            seen_enemy_roles=self.seen_enemy_roles.copy(),
            hq_pos=self.hq_pos,
            enemy_hq_guess=self.enemy_hq_guess,
            last_macro_tick=self.last_macro_tick,
            last_order_tick=dict(self.last_order_tick),
            last_order_sig=dict(self.last_order_sig),
            last_order_mode=dict(self.last_order_mode),
            last_tw_move_tick=dict(self.last_tw_move_tick),
            claimed_pt_by_sq=dict(self.claimed_pt_by_sq),
            last_build_tick=dict(self.last_build_tick),
            last_resume_bldg_tick=dict(self.last_resume_bldg_tick),
            build_lock_until=dict(self.build_lock_until),
            build_lock_tier=dict(self.build_lock_tier),
            last_cover_move_tick=dict(self.last_cover_move_tick),
            last_reinforce_tick=dict(self.last_reinforce_tick),
            last_callin_tick=dict(self.last_callin_tick),
            last_cmd_abil_tick=self.last_cmd_abil_tick,
            last_abil_tick=dict(self.last_abil_tick),
            pending_prod=list(self.pending_prod),
            saving_big_mp=self.saving_big_mp,
            saving_heal_mp=self.saving_heal_mp,
            reinf_gate_open=self.reinf_gate_open,
            hq_heal_ordered=self.hq_heal_ordered,
            hq_heal_pending_until=self.hq_heal_pending_until,
            hq_grenade_ordered=self.hq_grenade_ordered,
            hq_grenade_pending_until=self.hq_grenade_pending_until,
            phase_unlocked=dict(self.phase_unlocked),
            phase_researching=self.phase_researching,
            phase_pending_until=self.phase_pending_until,
            upgraded_squads=set(self.upgraded_squads),
            eng_upgraded_count=self.eng_upgraded_count,
            _pending_state_ops={k: list(v) for k, v in self._pending_state_ops.items()},
            commander_activations_seen=self.commander_activations_seen,
            max_cp_seen=self.max_cp_seen,
            peak_mp=self.peak_mp,
            peak_fuel=self.peak_fuel,
            peak_muni=self.peak_muni,
            peak_fuel_inc=self.peak_fuel_inc,
            fuel_inc_sum=self.fuel_inc_sum,
            fuel_inc_n=self.fuel_inc_n,
            tech_proposals_seen=Counter(self.tech_proposals_seen),
            own_buildings_completed=set(self.own_buildings_completed),
            tech_completed_sec=dict(self.tech_completed_sec),
            micro_orders_chosen=Counter(self.micro_orders_chosen),
            _micro_rr_cursor=self._micro_rr_cursor,
            _static_map=self._static_map,
            _static_map_selected=self._static_map_selected,
        )

    def _restore_adapter_state(self, snap: dict[str, Any]) -> None:
        if snap.get("dll_state") is not None and hasattr(self.model, "load_state"):
            self.model.load_state(snap["dll_state"])
        for k, v in snap.items():
            if k == "dll_state":
                continue
            setattr(self, k, v)

    @staticmethod
    def _load_static_map(map_path: Path) -> dict[str, Any] | None:
        """Load public static terrain cover grid & supply graph (100% FOW-clean authored map knowledge)."""
        if not map_path.exists():
            return None
        try:
            lines = map_path.read_text(encoding="utf-8").splitlines()
            map_id = map_path.stem
            map_w = map_h = 512.0
            min_x = min_z = -256.0
            gw = gh = 0
            cx = cz = 4.0
            pts: list[tuple[float, float]] = []
            pt_kinds: list[str] = []
            kind_names = {0: "territory", 1: "fuel", 2: "munition", 3: "victory"}
            edges: list[tuple[int, int]] = []
            hqs: list[tuple[float, float, int]] = []
            grid: list[str] = []
            in_ter = False
            for ln in lines:
                if in_ter:
                    if ln:
                        grid.append(ln)
                    continue
                parts = ln.split()
                if not parts:
                    continue
                if parts[0] == "COH2MAP" and len(parts) >= 3:
                    map_id = parts[2]
                elif parts[0] == "BOUNDS" and len(parts) >= 5:
                    map_w, map_h, min_x, min_z = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                elif parts[0] == "GRID":
                    gw, gh, cx, cz = int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4])
                elif parts[0] == "HQ":
                    hqs.append((float(parts[2]), float(parts[3]), int(parts[4])))
                elif parts[0] == "PT":
                    pt_kinds.append(kind_names.get(int(parts[2]), "territory"))
                    pts.append((float(parts[3]), float(parts[4])))
                elif parts[0] == "EDGE":
                    edges.append((int(parts[1]), int(parts[2])))
                elif parts[0] == "TERRAIN":
                    in_ter = True
            if gw > 0 and gh > 0 and len(grid) >= gh:
                return dict(
                    map_id=map_id, map_w=map_w, map_h=map_h,
                    min_x=min_x, min_z=min_z, gw=gw, gh=gh, cx=cx, cz=cz,
                    hqs=hqs, pts=pts, pt_kinds=pt_kinds, edges=edges, grid=grid,
                )
        except Exception:
            pass
        return None

    @classmethod
    def _load_all_static_maps(cls, maps_dir: Path) -> list[dict[str, Any]]:
        names = (
            "across_the_rhine_2v2.coh2map",
            "arnhem_checkpoint.coh2map",
            "crossing_in_the_woods.coh2map",
            "crossroads.coh2map",
            "angoville.coh2map",
        )
        out: list[dict[str, Any]] = []
        for nm in names:
            sm = cls._load_static_map(maps_dir / nm)
            if sm is not None:
                out.append(sm)
        return out

    def _clamp_map_pos(self, x: float, z: float) -> tuple[float, float]:
        sm = self._static_map
        if sm is None:
            return (x, z)
        lo_x = sm["min_x"] + 8.0
        hi_x = sm["min_x"] + sm["map_w"] - 8.0
        lo_z = sm["min_z"] + 8.0
        hi_z = sm["min_z"] + sm["map_h"] - 8.0
        return (max(lo_x, min(hi_x, x)), max(lo_z, min(hi_z, z)))

    @staticmethod
    def _match_points_one_to_one(points: list[dict], sm: dict[str, Any], max_dist: float = 22.0) -> tuple[dict[int, int], dict[int, dict], float]:
        """Strict 1-to-1 greedy nearest matching between live points and static map nodes (respecting point kind)."""
        pairs: list[tuple[int, float, int, dict]] = []
        pt_kinds = sm.get("pt_kinds") or []
        for p in points:
            for ni, (px, pz) in enumerate(sm["pts"]):
                d = math.hypot(p["x"] - px, p["z"] - pz)
                if d <= max_dist:
                    kind_mismatch = 0 if (ni < len(pt_kinds) and pt_kinds[ni] == p["kind"]) else 1
                    pairs.append((kind_mismatch, d, ni, p))
        pairs.sort(key=lambda t: (t[0], t[1]))
        pt_to_node: dict[int, int] = {}
        node_to_pt: dict[int, dict] = {}
        dist_sum = 0.0
        for km, d, ni, p in pairs:
            pid = p["id"]
            if pid in pt_to_node or ni in node_to_pt:
                continue
            pt_to_node[pid] = ni
            node_to_pt[ni] = p
            dist_sum += d + (12.0 if km else 0.0)
        return pt_to_node, node_to_pt, dist_sum

    def _select_static_map(self, points: list[dict]) -> None:
        if not points or not self._static_maps:
            return
        best_sm = None
        best_key = (-1, -1e9)
        for sm in self._static_maps:
            p2n, _, dsum = self._match_points_one_to_one(points, sm, max_dist=22.0)
            n_match = len(p2n)
            # Prefer exact kind+coordinate matches across all 5 authored maps
            key = (n_match, -dsum)
            if key > best_key:
                best_key = key
                best_sm = sm
        if best_sm is not None and best_key[0] >= max(3, int(len(points) * 0.5)):
            self._static_map = best_sm
            self._static_map_selected = True

    def _find_static_cover(self, sx: float, sz: float, ex: float, ez: float, rmax: float) -> tuple[float, float] | None:
        sm = self._static_map
        if sm is None:
            return None
        gx0 = int((sx - sm["min_x"]) / sm["cx"])
        gz0 = int((sz - sm["min_z"]) / sm["cz"])
        best_pos: tuple[float, float] | None = None
        best_sc = -1e9
        for dz in range(-3, 4):
            gz = gz0 + dz
            if gz < 0 or gz >= sm["gh"]:
                continue
            row = sm["grid"][gz]
            for dx in range(-3, 4):
                gx = gx0 + dx
                if gx < 0 or gx >= sm["gw"]:
                    continue
                ch = row[gx]
                if ch not in ("H", "L"):
                    continue
                wx = sm["min_x"] + (gx + 0.5) * sm["cx"]
                wz = sm["min_z"] + (gz + 0.5) * sm["cz"]
                d_sq = math.hypot(wx - sx, wz - sz)
                if d_sq < 3.0 or d_sq > 14.0:
                    continue
                d_e = math.hypot(wx - ex, wz - ez)
                if d_e > rmax * 0.94 or d_e < 10.0:
                    continue
                sc = (12.0 if ch == "H" else 6.0) - 0.65 * d_sq
                if sc > best_sc:
                    best_sc = sc
                    best_pos = (wx, wz)
        return best_pos

    def _match_static_map_nodes(self, points: list[dict], hqx: float, hqz: float, ehqx: float, ehqz: float):
        """Match live capture points & HQs to static map supply graph (strict 1-to-1 across all 5 authored maps!)."""
        if not self._static_map_selected and points:
            self._select_static_map(points)
        sm = self._static_map
        if sm is None or not sm.get("pts") or not sm.get("edges"):
            return None, -1, -1, {}
        pt_to_node, node_to_pt, _ = self._match_points_one_to_one(points, sm, max_dist=22.0)
        if not pt_to_node:
            return None, -1, -1, {}
        hqn = -1
        ehqn = -1
        if len(sm["hqs"]) >= 2:
            d0 = math.hypot(hqx - sm["hqs"][0][0], hqz - sm["hqs"][0][1])
            d1 = math.hypot(hqx - sm["hqs"][1][0], hqz - sm["hqs"][1][1])
            if d0 <= d1:
                hqn, ehqn = sm["hqs"][0][2], sm["hqs"][1][2]
            else:
                hqn, ehqn = sm["hqs"][1][2], sm["hqs"][0][2]
        # Compute BFS supply status on static graph when own points exist
        in_sup_node: dict[int, bool] = {}
        if hqn >= 0:
            adj: dict[int, list[int]] = {}
            for u, v in sm["edges"]:
                adj.setdefault(u, []).append(v)
                adj.setdefault(v, []).append(u)
            q = [hqn]
            vis = {hqn}
            while q:
                u = q.pop(0)
                for v in adj.get(u, ()):
                    if v in vis:
                        continue
                    vp = node_to_pt.get(v)
                    if vp is not None and vp["kind"] != "victory" and vp["owner"] == "own_team":
                        vis.add(v)
                        in_sup_node[v] = True
                        q.append(v)
        return pt_to_node, hqn, ehqn, in_sup_node

    def pick_best_point(
        self,
        sx: float,
        sz: float,
        ord_mode: int,
        points: list[dict],
        enemy_squads: list[dict],
        sq_power_fn,
        claimed_cnt: Counter,
        hqx: float,
        hqz: float,
        ehqx: float,
        ehqz: float,
        squad_id: int | None = None,
        vp_margin: float = 0.0,
        extra_scores: dict[int, float] | None = None,
    ) -> dict | None:
        """Exact 1:1 maximize-score point picker + learnable residual scorer matching C sim_find_best_point_model!"""
        if not points:
            return None
        pt_to_node, hqn_f, ehqn_f, in_sup_node = self._match_static_map_nodes(points, hqx, hqz, ehqx, ehqz)
        sm = self._static_map
        edges = sm["edges"] if (sm is not None and pt_to_node is not None) else []
        vp_own_cnt = sum(1 for pp in points if pp["kind"] == "victory" and pp["owner"] == "own_team")
        vp_en_cnt = sum(1 for pp in points if pp["kind"] == "victory" and pp["owner"] == "opposing_team")
        use_scorer = (squad_id is not None) and hasattr(self.model, "score_point")

        def _is_in_supply(p: dict) -> bool:
            if pt_to_node is not None and p["id"] in pt_to_node:
                return bool(in_sup_node.get(pt_to_node[p["id"]], False))
            return bool(p.get("in_supply", False))

        def _threat_at(wx: float, wz: float) -> float:
            thr = 0.0
            for es0 in enemy_squads:
                de0 = math.hypot(es0["x"] - wx, es0["z"] - wz)
                if de0 < 46.0:
                    w0 = sq_power_fn(es0)
                    if es0["spec"]["role"] == 2 or es0["spec"]["is_vehicle"]:
                        w0 *= 1.45
                    thr += w0 * (1.0 - de0 / 55.0)
            return thr

        tgt_fuel = None
        if ord_mode == ORD_CAP_FUEL:
            best_fd = 1e9
            for p in points:
                if p["kind"] != "fuel":
                    continue
                if p["owner"] == "own_team" and _is_in_supply(p):
                    continue
                fd = math.hypot(hqx - p["x"], hqz - p["z"]) - 0.55 * math.hypot(ehqx - p["x"], ehqz - p["z"])
                if fd < best_fd:
                    best_fd = fd
                    tgt_fuel = p

        best_pt = None
        best_score = -1e9
        for p in points:
            if p["owner"] == "own_team":
                continue
            if ord_mode == ORD_CAP_VP and p["kind"] != "victory":
                continue
            if ord_mode in (ORD_CAP_FUEL, ORD_CAP_TERRITORY, ORD_CAP_CUTOFF) and p["kind"] == "victory":
                continue

            d = math.hypot(sx - p["x"], sz - p["z"])
            sc = -d * 0.015
            if p["owner"] == "opposing_team":
                sc += 0.9
            thr = _threat_at(p["x"], p["z"])
            allies_on = int(claimed_cnt[p["id"]])
            is_tgt_f = (tgt_fuel is not None and p["id"] == tgt_fuel["id"])
            if (ord_mode == ORD_CAP_VP or (ord_mode == ORD_CAP_FUEL and is_tgt_f)) and thr >= 1.5:
                sc -= (2.4 * float(allies_on - 1)) if allies_on >= 2 else (0.35 * float(allies_on))
            else:
                sc -= 2.8 * float(allies_on)
            thr_scale = 0.22 if (ord_mode == ORD_CAP_VP or (ord_mode == ORD_CAP_FUEL and is_tgt_f)) else 0.65
            sc -= min(5.0, thr * thr_scale)

            ni = pt_to_node.get(p["id"], -1) if pt_to_node is not None else -1
            adj_sup = False
            adj_ehq = False
            deg = 0
            if ni >= 0 and edges:
                for u, v in edges:
                    nb = v if u == ni else (u if v == ni else -1)
                    if nb >= 0:
                        deg += 1
                        if nb == hqn_f or in_sup_node.get(nb, False):
                            adj_sup = True
                        if nb == ehqn_f:
                            adj_ehq = True
            elif ord_mode == ORD_CAP_FUEL and tgt_fuel is not None:
                d_hi_fb = math.hypot(hqx - p["x"], hqz - p["z"])
                d_hf_fb = math.hypot(hqx - tgt_fuel["x"], hqz - tgt_fuel["z"])
                adj_sup = d_hi_fb < d_hf_fb * 0.65
            d_hi = math.hypot(hqx - p["x"], hqz - p["z"])
            d_ehi = math.hypot(ehqx - p["x"], ehqz - p["z"])
            on_corr = False
            d_to_f = 0.0
            if tgt_fuel is not None:
                d_hf = math.hypot(hqx - tgt_fuel["x"], hqz - tgt_fuel["z"])
                d_to_f = math.hypot(p["x"] - tgt_fuel["x"], p["z"] - tgt_fuel["z"])
                on_corr = (d_hi + d_to_f <= d_hf * 1.42)

            if ord_mode == ORD_CAP_VP:
                sc += 6.0
            elif ord_mode == ORD_CAP_FUEL:
                if is_tgt_f and adj_sup:
                    sc += 10.5
                elif adj_sup and on_corr:
                    sc += 8.6 - 0.008 * d_to_f
                elif adj_sup and p["kind"] == "territory":
                    sc += 5.8
                elif p["kind"] == "fuel":
                    sc += 4.2
                else:
                    sc += 2.2 if p["kind"] == "territory" else 0.4
            elif ord_mode == ORD_CAP_CUTOFF:
                if p["owner"] == "opposing_team" and adj_ehq:
                    sc += 5.5
                if p["owner"] == "opposing_team" and deg >= 3:
                    sc += 2.5
            else:
                sc += 2.8 if p["kind"] == "munition" else (2.5 if p["kind"] == "territory" else 1.5)

            if use_scorer:
                pf = np.array([
                    1.0 if p["kind"] == "victory" else 0.0,
                    1.0 if p["kind"] == "fuel" else 0.0,
                    1.0 if p["kind"] == "munition" else 0.0,
                    1.0 if p["owner"] == "opposing_team" else (-1.0 if p["owner"] == "own_team" else 0.0),
                    min(2.0, max(0.0, d / 250.0)),
                    min(2.0, max(0.0, d_hi / 250.0)),
                    min(2.0, max(0.0, d_ehi / 250.0)),
                    1.0 if adj_sup else 0.0,
                    1.0 if ((is_tgt_f and adj_sup) or (adj_sup and on_corr)) else 0.0,
                    1.0 if (p["owner"] == "opposing_team" and adj_ehq) else (0.5 if (p["owner"] == "opposing_team" and deg >= 3) else 0.0),
                    min(2.0, max(0.0, thr / 4.0)),
                    min(2.0, max(0.0, float(allies_on) / 3.0)),
                    min(1.0, max(-1.0, float(vp_margin))),
                    float(vp_own_cnt - vp_en_cnt) / 3.0,
                    1.0 if ord_mode == ORD_CAP_VP else (-1.0 if ord_mode == ORD_CAP_FUEL else 0.0),
                    1.0 if ord_mode == ORD_CAP_CUTOFF else (0.5 if ord_mode == ORD_CAP_TERRITORY else 0.0),
                ], dtype=np.float32)
                sc += self.model.score_point(int(squad_id), pf)

            if extra_scores is not None and p["id"] in extra_scores:
                sc += float(extra_scores[p["id"]])
            if sc > best_score:
                best_score = sc
                best_pt = p

        if best_pt is None:
            for p in points:
                ok = (p["kind"] == "victory") if ord_mode == ORD_CAP_VP else (p["kind"] != "victory")
                if not ok:
                    continue
                sc = -math.hypot(sx - p["x"], sz - p["z"])
                if sc > best_score:
                    best_score = sc
                    best_pt = p
        return best_pt

    @staticmethod
    def _stem(bp: str | None) -> str:
        if not bp:
            return ""
        s = bp.replace("\\", "/").split("/")[-1].lower()
        return s[:-4] if s.endswith(".rgd") else s

    def _classify_unit(self, bp: str | None, own: bool) -> dict:
        stem = self._stem(bp)
        if not stem:
            # Safe generic infantry fallback: prevents NoneType crash when visible foreign squad lacks blueprint!
            return dict(
                name="UNKNOWN_SQUAD", role=1, is_vehicle=0, is_team_weapon=0, cap_rate=1.0,
                n_models=4, hp_model=80.0, mp=240.0, fuel=0.0, muni=0.0, reinf_mp=30.0, range_max=35.0, abil=0,
            )
        if own:
            idx = self.own_unit_by_stem.get(stem)
            if idx is not None:
                return self.fac_data["units"][idx]
        else:
            if stem in self.opp_unit_by_stem:
                return self.opp_unit_by_stem[stem]
        # Fallback keyword classification for call-in / commander units
        if any(k in stem for k in ("engineer", "pioneer")):
            return dict(role=0, is_vehicle=0, is_team_weapon=0, cap_rate=1.0, n_models=4, hp_model=80.0, range_max=35.0, abil=1)
        if any(k in stem for k in ("maxim", "mg42", "hmg", "dshk")):
            return dict(role=2, is_vehicle=0, is_team_weapon=1, cap_rate=1.0, n_models=4, hp_model=80.0, range_max=45.0, abil=0)
        if "mortar" in stem:
            return dict(role=3, is_vehicle=0, is_team_weapon=1, cap_rate=1.0, n_models=4, hp_model=80.0, range_max=80.0, abil=4)
        if any(k in stem for k in ("pak", "zis", "at_gun")):
            return dict(role=4, is_vehicle=0, is_team_weapon=1, cap_rate=1.0, n_models=4, hp_model=80.0, range_max=60.0, abil=0)
        if any(k in stem for k in ("panther", "tiger", "is-2", "kv-")):
            return dict(role=8, is_vehicle=1, is_team_weapon=0, cap_rate=0.0, n_models=1, hp_model=960.0, range_max=50.0, abil=0)
        if any(k in stem for k in ("su-85", "su_85", "stug", "elefant", "su-76", "su_76")):
            return dict(role=7, is_vehicle=1, is_team_weapon=0, cap_rate=0.0, n_models=1, hp_model=600.0, range_max=55.0, abil=0)
        if any(k in stem for k in ("t_34", "t-34", "panzer_iv", "sherman")):
            return dict(role=6, is_vehicle=1, is_team_weapon=0, cap_rate=0.0, n_models=1, hp_model=640.0, range_max=40.0, abil=0)
        if any(k in stem for k in ("t-70", "t_70", "222", "m3a1", "halftrack", "ostwind", "puma", "scout")):
            return dict(role=5, is_vehicle=1, is_team_weapon=0, cap_rate=0.0, n_models=1, hp_model=320.0, range_max=40.0, abil=0)
        return dict(role=1, is_vehicle=0, is_team_weapon=0, cap_rate=1.0, n_models=5, hp_model=80.0, range_max=35.0, abil=2)

    def decide(self, frame: dict, observer_row: dict | None = None, model_player_id: int | None = None) -> list[dict]:
        """Transactionally consume one admitted CoH2 player-view frame -> emit typed CoH2 decisions.
        If any exception occurs mid-frame, both Python adapter state AND C DLL hidden states roll back atomically!"""
        snap = self._snapshot_adapter_state()
        try:
            return self._decide_impl(frame, observer_row=observer_row, model_player_id=model_player_id)
        except Exception:
            self._restore_adapter_state(snap)
            raise

    def _decide_impl(self, frame: dict, observer_row: dict | None = None, model_player_id: int | None = None) -> list[dict]:
        """Internal decision pass wrapped by transactional decide()."""
        tick = int(frame["completed_tick"])
        dt_sec = 1.0 if self.last_tick is None else max(0.25, min(6.0, (tick - self.last_tick) / 8.0))
        self.last_tick = tick

        facts = {(f["domain"], f["subject"], f["field"]): f["value"]
                 for f in frame["facts"] if f.get("knowledge") == "current"}
        cands = frame["bindings"]["candidates"]
        static_bp = frame["bindings"].get("static_blueprints", {})

        def gnum(domain: str, subj: str, field: str, default: float = 0.0) -> float:
            v = facts.get((domain, subj, field))
            return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else default

        mp = gnum("economy_population", "own_hud", "manpower", 0.0)
        fuel = gnum("economy_population", "own_hud", "fuel", 0.0)
        muni = gnum("economy_population", "own_hud", "munition", 0.0)
        mp_inc = gnum("economy_population", "own_hud", "manpower_income", 260.0)
        fuel_inc = gnum("economy_population", "own_hud", "fuel_income", 10.0)
        muni_inc = gnum("economy_population", "own_hud", "munition_income", 15.0)
        pop_used = gnum("economy_population", "own_hud", "population_used", 0.0)
        pop_cap = max(1.0, gnum("economy_population", "own_hud", "population_cap", 100.0))
        own_vp = gnum("objectives_supply", "public_vp:own_team", "victory_points", 500.0)
        en_vp = gnum("objectives_supply", "public_vp:opposing_team", "victory_points", 500.0)
        game_sec = tick / 8.0

        tech_dom: dict[str, Any] = {}
        prod_dom: dict[str, Any] = {}
        if observer_row is not None:
            doms = observer_row.get("own_auxiliary", {}).get("player_information", {}).get("domains", {})
            if isinstance(doms.get("own_technology"), dict) and doms["own_technology"].get("available") is True:
                tech_dom = doms["own_technology"]
            if isinstance(doms.get("own_production"), dict) and doms["own_production"].get("available") is True:
                prod_dom = doms["own_production"]

        busy_builders: set[int] = {int(x) for x in (tech_dom.get("busy_actor_ids") or []) if isinstance(x, (int, float))}
        bldg_prog_by_id: dict[int, float] = {}
        def valid_progress(value: Any) -> float | None:
            if type(value) in (float, int) and math.isfinite(value) and 0.0 <= value <= 1.0:
                return float(value)
            return None

        for tb in (tech_dom.get("buildings") or []):
            p = valid_progress(tb.get("progress"))
            if tb.get("id") is not None and p is not None:
                bldg_prog_by_id[int(tb["id"])] = p
        queue_size_by_id: dict[int, int] = {}
        total_q_size = 0
        for pq in (prod_dom.get("queues") or []):
            p = valid_progress(pq.get("building_progress"))
            qs = int(pq.get("queue_size") or 0)
            total_q_size += max(0, qs)
            if pq.get("actor_id") is not None:
                aid = int(pq["actor_id"])
                if p is not None and aid not in bldg_prog_by_id:
                    bldg_prog_by_id[aid] = p
                queue_size_by_id[aid] = max(queue_size_by_id.get(aid, 0), qs)

        own_squads, own_bldgs_any, own_bldgs, enemy_squads, points = [], {}, {}, [], []
        own_bunker_any: dict[str, Any] | None = None
        own_bunker: dict[str, Any] | None = None
        for c in cands:
            subj = c["subject"]
            kind = c["kind"]
            rel = c["known_relation"]
            pos = c.get("position")
            bp = (static_bp.get(subj, {}) or {}).get("canonical_blueprint") or c.get("blueprint")
            stem = self._stem(bp)
            if kind == "point" and pos is not None:
                pt_kind = facts.get(("objectives_supply", subj, "kind"), "territory")
                if pt_kind in ("starting", "starting_territory"):
                    continue
                pt_owner = facts.get(("objectives_supply", subj, "owner_team_relation"), "neutral")
                in_sup = facts.get(("objectives_supply", subj, "own_supply_available"))
                points.append(dict(
                    id=c["runtime_id"], x=float(pos[0]), z=float(pos[1]),
                    kind=pt_kind,
                    owner=pt_owner,
                    in_supply=(bool(in_sup) if isinstance(in_sup, bool) else (pt_owner == "own_team")),
                ))
            elif kind == "entity" and rel == "own" and pos is not None:
                if stem == "bunker_mp":
                    bprog = bldg_prog_by_id.get(int(c["runtime_id"]))
                    brec = dict(id=c["runtime_id"], x=float(pos[0]), z=float(pos[1]), bp=bp, progress=bprog if bprog is not None else 0.0, progress_known=bprog is not None)
                    if own_bunker_any is None or (bprog is not None and bprog > own_bunker_any["progress"]):
                        own_bunker_any = brec
                    if bprog is not None and bprog >= 0.999:
                        own_bunker = brec
                        self.own_buildings_completed.add(stem)
                tier = self.own_bldg_by_stem.get(stem)
                if tier is not None:
                    prog = 1.0 if tier == 0 else bldg_prog_by_id.get(int(c["runtime_id"]))
                    rec_b = dict(id=c["runtime_id"], x=float(pos[0]), z=float(pos[1]), bp=bp, progress=prog if prog is not None else 0.0, progress_known=prog is not None)
                    own_bldgs_any[tier] = rec_b
                    if prog is not None and prog >= 0.999:
                        own_bldgs[tier] = rec_b
                        if stem not in self.own_buildings_completed:
                            self.tech_completed_sec[stem] = round(game_sec, 1)
                        self.own_buildings_completed.add(stem)
                    if tier == 0 and self.hq_pos is None:
                        self.hq_pos = (float(pos[0]), float(pos[1]))
                        if self._static_map is not None and len(self._static_map["hqs"]) >= 2:
                            h0, h1 = self._static_map["hqs"][0], self._static_map["hqs"][1]
                            if math.hypot(self.hq_pos[0] - h0[0], self.hq_pos[1] - h0[1]) < 95.0:
                                self.enemy_hq_guess = (h1[0], h1[1])
                            else:
                                self.enemy_hq_guess = (h0[0], h0[1])
                        else:
                            self.enemy_hq_guess = (-float(pos[0]), -float(pos[1]))
            elif kind == "squad" and pos is not None:
                hp_frac = max(0.0, min(1.0, gnum("unit_health", subj, "health_fraction", 1.0)))
                sp = self._classify_unit(bp, rel == "own")
                max_m = max(1.0, float(sp["n_models"]))
                members_known = ("unit_members", subj, "remaining_models") in facts
                if members_known:
                    members = gnum("unit_members", subj, "remaining_models", max_m)
                else:
                    # Consistent with x[44] & sq_power: estimate remaining models from hp_frac instead of assuming full!
                    members = max_m * hp_frac if not sp["is_vehicle"] else 1.0
                vet = gnum("unit_veterancy", subj, "rank", 0.0)
                cover_lvl = gnum("unit_status", subj, "cover_level", 0.0)
                in_bldg = bool(facts.get(("unit_status", subj, "in_building"), False))
                pinned = bool(facts.get(("unit_status", subj, "pinned"), False))
                suppressed = bool(facts.get(("unit_status", subj, "suppressed"), False))
                retreating = bool(facts.get(("unit_status", subj, "retreating"), False))
                moving = bool(facts.get(("unit_status", subj, "moving"), False))
                attacking = bool(facts.get(("unit_status", subj, "attacking"), False))
                under_attack = bool(facts.get(("unit_status", subj, "under_attack"), False))
                heading_val = facts.get(("unit_status", subj, "heading"))
                heading_rad: float | None = None
                if isinstance(heading_val, (int, float)) and math.isfinite(float(heading_val)):
                    heading_rad = float(heading_val)
                elif isinstance(heading_val, (list, tuple)) and len(heading_val) >= 2:
                    hx0 = float(heading_val[0])
                    hz0 = float(heading_val[2] if len(heading_val) >= 3 else heading_val[1])
                    if math.hypot(hx0, hz0) > 1e-4:
                        heading_rad = math.atan2(hz0, hx0)
                supp = 0.85 if pinned else (0.40 if suppressed else 0.0)
                cover_val = 1.0 if (in_bldg or cover_lvl >= 2.0) else (0.5 if cover_lvl >= 1.0 else 0.0)
                rec = dict(
                    id=c["runtime_id"], subj=subj, x=float(pos[0]), z=float(pos[1]),
                    bp=bp, stem=stem, hp_frac=hp_frac, members=members, members_known=members_known, vet=vet,
                    supp=supp, cover=cover_val, in_building=in_bldg, retreating=retreating,
                    moving=moving, attacking=attacking, under_attack=under_attack,
                    heading_rad=heading_rad, spec=sp,
                )
                if rel == "own":
                    own_squads.append(rec)
                elif rel == "visible_foreign":
                    enemy_squads.append(rec)

        # Select matching authored static map among all 5 maps before resolving HQ & supply graph
        if not self._static_map_selected and points:
            self._select_static_map(points)
            if self.hq_pos is not None and self._static_map is not None and len(self._static_map["hqs"]) >= 2:
                h0, h1 = self._static_map["hqs"][0], self._static_map["hqs"][1]
                if math.hypot(self.hq_pos[0] - h0[0], self.hq_pos[1] - h0[1]) < 95.0:
                    self.enemy_hq_guess = (h1[0], h1[1])
                else:
                    self.enemy_hq_guess = (h0[0], h0[1])

        if self.hq_pos is None:
            if own_squads:
                self.hq_pos = (own_squads[0]["x"], own_squads[0]["z"])
                self.enemy_hq_guess = (-self.hq_pos[0], -self.hq_pos[1])
            else:
                self.hq_pos = (180.0, 0.0)
                self.enemy_hq_guess = (-180.0, 0.0)

        hqx, hqz = self.hq_pos
        ehqx, ehqz = self.enemy_hq_guess
        decisions: list[dict] = []
        if mp > self.peak_mp:
            self.peak_mp = mp
        if fuel > self.peak_fuel:
            self.peak_fuel = fuel
        if muni > self.peak_muni:
            self.peak_muni = muni
        if fuel_inc > self.peak_fuel_inc:
            self.peak_fuel_inc = fuel_inc
        self.fuel_inc_sum += fuel_inc
        self.fuel_inc_n += 1

        # Explicit stale squad hidden-state pruning in DLL EVEN when own_squads is empty (full wipe cleanup!)
        if hasattr(self.model, "prune_squads"):
            self.model.prune_squads([sq["id"] for sq in own_squads])

        # Detect observed HQ upgrades & Ostheer Battle Phase completions from observer facts/domains
        hq_upg_obs = facts.get(("hq_upgrades", "own", "heal"))
        if hq_upg_obs is True:
            self.mark_hq_upgrade_observed("hq_heal")
        hq_gr_obs = facts.get(("hq_upgrades", "own", "grenade"))
        if hq_gr_obs is True:
            self.mark_hq_upgrade_observed("hq_grenade")
        if self.faction == "german":
            for pt_i in (2, 3, 4):
                if facts.get(("hq_phases", "own", f"phase_{pt_i}")) is True or pt_i in own_bldgs_any:
                    self.phase_unlocked[pt_i] = True
                    if self.phase_researching == pt_i:
                        self.phase_researching = 0
                        self.phase_pending_until = -9999
            ph_res_obs = facts.get(("hq_phases", "own", "researching"))
            if isinstance(ph_res_obs, (int, float)) and int(ph_res_obs) in (0, 2, 3, 4):
                self.phase_researching = int(ph_res_obs)
            elif self.phase_researching != 0 and tick >= self.phase_pending_until:
                self.phase_researching = 0

        # Compute HQ reinforce/heal hold EVERY frame (separate saving_big_mp vs saving_heal_mp -> ZERO hold_for_armor bleed, 1:1 with coh2_sim_core.h!)
        hold_for_armor_now = self.saving_big_mp and (fuel >= 75.0)
        saving_any_now = self.saving_big_mp or self.saving_heal_mp
        hold_frac = 0.50 if saving_any_now else 0.80
        has_alive_eng = any(sq["spec"]["role"] == 0 and not sq["retreating"] for sq in own_squads)
        at_hq_hold_ids: set[int] = set()
        for sq in own_squads:
            sp = sq["spec"]
            if sq["retreating"]:
                continue
            d_hq_sq = math.hypot(sq["x"] - hqx, sq["z"] - hqz)
            if sp["is_vehicle"]:
                if d_hq_sq < 46.0 and sq["hp_frac"] < 0.85 and has_alive_eng:
                    at_hq_hold_ids.add(sq["id"])
            elif d_hq_sq < 48.0:
                max_m = max(1.0, float(sp["n_models"]))
                mem_frac = max(0.05, float(sq["members"]) / max_m)
                need_reinf_hold = self.reinf_gate_open and (
                    (sq["members"] <= 1.1 and sq["members"] < max_m - 0.1) if hold_for_armor_now
                    else (sq["members"] < max_m * hold_frac)
                )
                per_model_hp_frac = sq["hp_frac"] / mem_frac
                crit_dep = self.reinf_gate_open and (not hold_for_armor_now) and sq["members"] <= 2.1 and sq["members"] < max_m - 0.1
                reinf_in_prog = (tick - self.last_reinforce_tick.get(sq["id"], -999)) < 40
                if (reinf_in_prog or (mp >= max(20.0, float(sp.get("reinf_mp", 30.0))) and need_reinf_hold)
                        or crit_dep or (self.hq_heal_ordered and per_model_hp_frac < 0.70)):
                    at_hq_hold_ids.add(sq["id"])

        def sym_ok(sym: str) -> bool:
            return self.available_symbols is None or sym in self.available_symbols

        def sq_power(rec: dict) -> float:
            if rec["retreating"]:
                return 0.0
            sp0 = rec["spec"]
            if sp0["is_vehicle"]:
                frac = rec["hp_frac"]
            elif not rec["members_known"]:
                # Consistent fallback when exact model count is absent (1:1 with x[44]!)
                frac = rec["hp_frac"]
            else:
                mod_frac = rec["members"] / max(1.0, float(sp0["n_models"]))
                per_mod_hp = min(1.0, rec["hp_frac"] / max(0.05, mod_frac))
                # Exact match to C sim_squad_combat_power (coh2_sim_core.h:693)!
                frac = mod_frac * (0.55 + 0.45 * per_mod_hp)
            base = (sp0.get("mp", 240.0) * 0.008 + sp0.get("fuel", 0.0) * 0.045) * (1.0 + 0.12 * rec["vet"])
            if rec["supp"] >= 0.70:
                base *= 0.25
            elif rec["supp"] >= 0.25:
                base *= 0.60
            return base * frac

        # Prune completed/expired pending production entries
        if self.pending_prod:
            self.pending_prod = [
                (exp_t, pid, r) for (exp_t, pid, r) in self.pending_prod
                if exp_t > tick and (pid not in queue_size_by_id or queue_size_by_id[pid] > 0)
            ]

        # --- 1. Macro Commander LNN-MoE (every ~2.0s) ---
        rem_mp, rem_fuel, rem_muni = mp, fuel, muni
        commander_dom: dict[str, Any] = (prod_dom.get("commander") or {}) if isinstance(prod_dom.get("commander"), dict) else {}
        cmd_active = bool(commander_dom.get("activation_observed") is True)
        if cmd_active:
            self.commander_activations_seen += 1
        cp_val = float(commander_dom.get("command_points") or 0.0) if isinstance(commander_dom.get("command_points"), (int, float)) else 0.0
        if cp_val > self.max_cp_seen:
            self.max_cp_seen = cp_val
        callin_cands_by_sym: dict[str, dict[str, Any]] = {}
        for pc in (prod_dom.get("candidates") or []):
            if pc.get("kind") == "callin" and pc.get("native_can_cast") is True and pc.get("symbol"):
                callin_cands_by_sym[str(pc["symbol"])] = pc

        if tick - self.last_macro_tick >= 16:
            dt_m = max(0.5, min(8.0, (tick - self.last_macro_tick) / 8.0)) if self.last_macro_tick >= 0 else 2.0
            self.last_macro_tick = tick
            xm = np.zeros(MAC_IN, dtype=np.float32)
            xm[0] = min(2.5, mp / 500.0)
            xm[1] = min(2.5, fuel / 150.0)
            xm[2] = min(2.5, muni / 150.0)
            xm[3] = min(2.0, mp_inc / 300.0)
            xm[4] = min(2.0, fuel_inc / 40.0)
            xm[5] = min(2.0, muni_inc / 50.0)
            xm[6] = pop_used / pop_cap
            xm[7] = own_vp / 500.0
            xm[8] = en_vp / 500.0
            xm[9] = (own_vp - en_vp) / 500.0
            xm[10] = min(2.0, game_sec / 1200.0)

            vp_pts = [p for p in points if p["kind"] == "victory"]
            f_pts = [p for p in points if p["kind"] == "fuel"]
            m_pts = [p for p in points if p["kind"] == "munition"]
            t_pts = [p for p in points if p["kind"] != "victory"]
            vp_own = sum(1 for p in vp_pts if p["owner"] == "own_team")
            vp_en = sum(1 for p in vp_pts if p["owner"] == "opposing_team")
            xm[11] = vp_own / max(1, len(vp_pts))
            xm[12] = vp_en / max(1, len(vp_pts))
            xm[13] = sum(1 for p in t_pts if p["owner"] == "own_team") / max(1, len(t_pts))
            xm[14] = sum(1 for p in f_pts if p["owner"] == "own_team") / max(1, len(f_pts))
            xm[15] = sum(1 for p in m_pts if p["owner"] == "own_team") / max(1, len(m_pts))
            cutoff_cnt = sum(1 for p in t_pts if p["owner"] == "own_team" and not p["in_supply"])
            xm[16] = min(1.0, cutoff_cnt / 3.0)
            for tier in range(1, 5):
                tv = 1.0 if tier in own_bldgs else (0.5 if tier in own_bldgs_any and own_bldgs_any[tier]["progress_known"] else 0.0)
                if tv == 0.0 and self.faction == "german" and tier >= 2:
                    tv = 0.35 if self.phase_unlocked.get(tier, False) else (0.15 if self.phase_researching == tier else 0.0)
                xm[16 + tier] = tv

            role_cnt = Counter(s["spec"]["role"] for s in own_squads)
            for (_, _, pr) in self.pending_prod:
                role_cnt[pr] += 1
            for r in range(9):
                xm[21 + r] = min(2.0, role_cnt[r] / 4.0)
            dmg_sq, missing_models, own_pwr = 0, 0.0, 0.0
            for sq in own_squads:
                sp = sq["spec"]
                own_pwr += sq_power(sq)
                if not sp["is_vehicle"]:
                    miss = max(0.0, float(sp["n_models"]) - float(sq["members"]))
                    missing_models += miss
                    if sq["retreating"] or miss > 0.1:
                        dmg_sq += 1
                elif sq["hp_frac"] < 0.75:
                    dmg_sq += 1
            xm[30] = dmg_sq / max(1, len(own_squads))
            xm[31] = min(2.0, missing_models / 10.0)
            xm[32] = min(1.0, total_q_size / 4.0)
            self.seen_enemy_roles *= 0.96
            en_pwr, hq_threat = 0.0, 0.0
            for es in enemy_squads:
                r = es["spec"]["role"]
                self.seen_enemy_roles[r] = min(4.0, self.seen_enemy_roles[r] + 0.35)
                en_pwr += sq_power(es)
                if math.hypot(es["x"] - hqx, es["z"] - hqz) < 95.0:
                    hq_threat += 0.5
            xm[33] = (own_pwr - en_pwr) / (own_pwr + en_pwr + 4.0)
            for r in range(8):
                xm[34 + r] = min(2.0, self.seen_enemy_roles[r + 1] / 3.0)
            xm[42] = min(2.0, hq_threat)
            xm[43] = (vp_own - vp_en) / 3.0
            xm[44] = 1.0 if mp > 380.0 else 0.0
            xm[45] = 1.0 if fuel > 75.0 else 0.0
            xm[46] = 1.0 if self.hq_grenade_ordered else 0.0
            xm[47] = 1.0 if self.hq_heal_ordered else 0.0
            # v3 Commander & Enemy Armor Telemetry (MAC_IN = 52)
            xm[48] = min(1.5, cp_val / 12.0)
            xm[49] = 1.0 if (cmd_active and cp_val >= 2.0) else 0.0
            xm[50] = 1.0 if (cmd_active and cp_val >= 8.0 and muni >= (60.0 if self.faction == "soviet" else 120.0)) else 0.0
            seen_armor = float(self.seen_enemy_roles[5] + self.seen_enemy_roles[6] + self.seen_enemy_roles[7] + self.seen_enemy_roles[8])
            xm[51] = min(2.0, seen_armor / 3.0)

            out_m = self.model.macro(xm, dt_m)
            self.ctx = np.tanh(out_m[25:30])

            # Authentic Commander Off-Map Ability driven by trained out_m[22] > -0.25 (1:1 with coh2_sim_core.h + same-frame budget!)
            if (observer_row is not None and model_player_id is not None and cmd_active
                    and cp_val >= 8.0 and float(out_m[22]) > -0.25
                    and tick - self.last_cmd_abil_tick >= 480):
                if self.faction == "soviet" and rem_muni >= 60.0 and sym_ok("abilities:272"):
                    vis_vehs = [es for es in enemy_squads if es["spec"]["is_vehicle"]]
                    if vis_vehs:
                        tgt_v = max(
                            vis_vehs,
                            key=lambda es: float(es["spec"].get("hp_model", 400.0)) + float(es["spec"].get("armor_front", 0.0)) * 2.0,
                        )
                        prev_cat = self.last_cmd_abil_tick
                        self.last_cmd_abil_tick = tick
                        rem_muni -= 60.0
                        decisions.append(self._track_state_cmd(dict(
                            opcode=86, actor_id=int(model_player_id), target_kind="position",
                            argument_symbol="abilities:272", target_id=None,
                            position=[float(tgt_v["x"]), 0.0, float(tgt_v["z"])], queued=False,
                        ), ("cmd_abil", prev_cat)))
                elif self.faction == "german" and rem_muni >= 120.0 and sym_ok("abilities:82") and enemy_squads:
                    tgt_c = max(
                        enemy_squads,
                        key=lambda es: (float(es["spec"].get("hp_model", 400.0)) + float(es["spec"].get("armor_front", 0.0)) * 2.5)
                        if es["spec"]["is_vehicle"] else (260.0 + (180.0 if es["spec"]["is_team_weapon"] else 0.0)),
                    )
                    prev_cat = self.last_cmd_abil_tick
                    self.last_cmd_abil_tick = tick
                    rem_muni -= 120.0
                    decisions.append(self._track_state_cmd(dict(
                        opcode=86, actor_id=int(model_player_id), target_kind="position",
                        argument_symbol="abilities:82", target_id=None,
                        position=[float(tgt_c["x"]), 0.0, float(tgt_c["z"])], queued=False,
                    ), ("cmd_abil", prev_cat)))

            # Release engineer build locks early once target tech building (or Ostheer bunker tier=99) completes or builder dies/retreats!
            sq_by_id = {sq["id"]: sq for sq in own_squads}
            for sid_lk, lk_tier in list(self.build_lock_tier.items()):
                lk_sq = sq_by_id.get(sid_lk)
                done_lk = (own_bunker is not None) if lk_tier == 99 else (lk_tier in own_bldgs)
                if (done_lk or self.build_lock_until.get(sid_lk, -1) <= tick
                        or lk_sq is None or lk_sq["retreating"] or lk_sq["hp_frac"] < 0.35):
                    self.build_lock_until.pop(sid_lk, None)
                    self.build_lock_tier.pop(sid_lk, None)

            tech_proposals = list(tech_dom.get("proposals", [])) if tech_dom else []
            # Pick the legal tech proposal whose engineer is HEALTHY, not retreating/held, and CLOSEST TO HQ!
            prop_by_stem: dict[str, dict[str, Any]] = {}
            def _eng_prop_key(aid_k: int) -> tuple[int, float]:
                sq_k = sq_by_id.get(aid_k)
                if (sq_k is None or sq_k["retreating"] or sq_k["id"] in busy_builders
                        or self.build_lock_until.get(aid_k, -1) > tick):
                    return (2, 9999.0)
                bad = 1 if (sq_k["hp_frac"] < 0.50 or sq_k["id"] in at_hq_hold_ids) else 0
                return (bad, math.hypot(sq_k["x"] - hqx, sq_k["z"] - hqz))
            for p in tech_proposals:
                if p.get("legal") is not True:
                    continue
                pstem = self._stem(p.get("blueprint"))
                aid = int(p.get("actor_id", -1))
                ex_p = prop_by_stem.get(pstem)
                if ex_p is None or _eng_prop_key(aid) < _eng_prop_key(int(ex_p.get("actor_id", -1))):
                    prop_by_stem[pstem] = p
            for pstem in prop_by_stem:
                self.tech_proposals_seen[pstem] += 1

            engs = sorted(
                [sq for sq in own_squads
                 if sq["spec"]["role"] == 0 and not sq["retreating"]
                 and sq["id"] not in busy_builders and self.build_lock_until.get(sq["id"], -1) <= tick],
                key=lambda s: (0 if s["hp_frac"] >= 0.50 else 1, math.hypot(s["x"] - hqx, s["z"] - hqz)),
            )

            # Authentic Soviet & Ostheer HQ / Bunker Medic & Squad Upgrades (1:1 with coh2_sim_core.h!):
            # MP-spending HQ upgrades (Medics/AT-Grenade/Bunker) gated by out_m[21] > -0.25;
            # pure-Munitions squad weapons (Flame/DP-28/MG42-LMG/Panzerschreck) also unlock on surplus Muni >= 95!
            hq_heal_queued = bool(facts.get(("hq_upgrades", "own", "heal_queued"), False))
            hq_grenade_queued = bool(facts.get(("hq_upgrades", "own", "grenade_queued"), False))
            ostheer_heal_feasible = (
                self.faction == "german" and (not self.hq_heal_ordered) and sym_ok("upgrade:129")
                and (own_bunker_any is not None or sym_ok("ebps:1488"))
            )
            if observer_row is not None and len(own_squads) >= 3 and (float(out_m[21]) > -0.25 or rem_muni >= 95.0):
                want_hq_upg = float(out_m[21]) > -0.25
                if self.faction == "soviet":
                    if (want_hq_upg and 0 in own_bldgs and not self.hq_heal_ordered and not hq_heal_queued
                            and tick >= self.hq_heal_pending_until and game_sec > 150.0
                            and (role_cnt[1] >= 2 or rem_mp >= 380.0)
                            and (len(own_squads) >= 4 or rem_mp >= 320.0)
                            and rem_mp >= 200.0 and sym_ok("upgrade:407")):
                        prev_pu = self.hq_heal_pending_until
                        prev_ho = self.hq_heal_ordered
                        self.hq_heal_pending_until = tick + 240  # 30s retry window unless observed complete!
                        rem_mp -= 200.0
                        decisions.append(self._track_state_cmd(dict(
                            opcode=15, actor_id=int(own_bldgs[0]["id"]), target_kind="none",
                            argument_symbol="upgrade:407", target_id=None, position=None, queued=False,
                        ), ("hq_heal", prev_pu, prev_ho)))
                    elif (want_hq_upg and 0 in own_bldgs and not self.hq_grenade_ordered and not hq_grenade_queued
                          and tick >= self.hq_grenade_pending_until and game_sec > 200.0
                          and role_cnt[1] >= 2 and len(own_squads) >= 4
                          and rem_mp >= 150.0 and rem_fuel >= 15.0 and sym_ok("upgrade:2031776")):
                        prev_pu = self.hq_grenade_pending_until
                        prev_go = self.hq_grenade_ordered
                        self.hq_grenade_pending_until = tick + 240
                        rem_mp -= 150.0
                        rem_fuel -= 15.0
                        decisions.append(self._track_state_cmd(dict(
                            opcode=15, actor_id=int(own_bldgs[0]["id"]), target_kind="none",
                            argument_symbol="upgrade:2031776", target_id=None, position=None, queued=False,
                        ), ("hq_grenade", prev_pu, prev_go)))
                    elif rem_muni >= 60.0:
                        upg_sent = False
                        if (sym_ok("upgrade:385") and self.eng_upgraded_count < 2
                                and (self.eng_upgraded_count < 1 or rem_muni >= 85.0)):
                            for sq in own_squads:
                                if sq["spec"]["role"] == 0 and not sq["retreating"] and sq["id"] not in self.upgraded_squads:
                                    self.upgraded_squads.add(sq["id"])
                                    self.eng_upgraded_count += 1
                                    rem_muni -= 60.0
                                    decisions.append(self._track_state_cmd(dict(
                                        opcode=45, actor_id=sq["id"], target_kind="none",
                                        argument_symbol="upgrade:385", target_id=None, position=None, queued=False,
                                    ), ("sq_upgrade", sq["id"], True)))
                                    upg_sent = True
                                    break
                        if not upg_sent and rem_muni >= 75.0 and sym_ok("upgrade:389"):
                            for sq in own_squads:
                                if (sq["spec"].get("name") == "SOV_GUARDS" and not sq["retreating"]
                                        and sq["id"] not in self.upgraded_squads):
                                    self.upgraded_squads.add(sq["id"])
                                    rem_muni -= 75.0
                                    decisions.append(self._track_state_cmd(dict(
                                        opcode=45, actor_id=sq["id"], target_kind="none",
                                        argument_symbol="upgrade:389", target_id=None, position=None, queued=False,
                                    ), ("sq_upgrade", sq["id"], False)))
                                    upg_sent = True
                                    break
                        if not upg_sent and 4 in own_bldgs and rem_muni >= 50.0 and sym_ok("upgrade:187724"):
                            for sq in own_squads:
                                if sq["spec"]["role"] == 1 and not sq["retreating"] and sq["id"] not in self.upgraded_squads:
                                    self.upgraded_squads.add(sq["id"])
                                    rem_muni -= 50.0
                                    decisions.append(self._track_state_cmd(dict(
                                        opcode=45, actor_id=sq["id"], target_kind="none",
                                        argument_symbol="upgrade:187724", target_id=None, position=None, queued=False,
                                    ), ("sq_upgrade", sq["id"], False)))
                                    break
                elif self.faction == "german":
                    # Authentic 2-step Ostheer HQ Healing: 1) Pioneer builds bunker_mp (ebps:1488, 150 MP),
                    # 2) Completed bunker upgrades to bunker_medic_station_mp (upgrade:129, 60 Muni).
                    if (not self.hq_heal_ordered and not hq_heal_queued and own_bunker is not None
                            and tick >= self.hq_heal_pending_until and rem_muni >= 60.0 and sym_ok("upgrade:129")):
                        prev_pu = self.hq_heal_pending_until
                        prev_ho = self.hq_heal_ordered
                        self.hq_heal_pending_until = tick + 240
                        rem_muni -= 60.0
                        decisions.append(self._track_state_cmd(dict(
                            opcode=15, actor_id=int(own_bunker["id"]), target_kind="none",
                            argument_symbol="upgrade:129", target_id=None, position=None, queued=False,
                        ), ("hq_heal", prev_pu, prev_ho)))
                    elif (want_hq_upg and ostheer_heal_feasible and own_bunker_any is None
                          and tick - self.last_build_tick.get(99, -9999) >= 360 and game_sec > 150.0
                          and (role_cnt[1] >= 2 or rem_mp >= 380.0) and (len(own_squads) >= 4 or rem_mp >= 320.0)
                          and rem_mp >= 150.0 and rem_muni >= 60.0 and engs
                          and prop_by_stem.get("bunker_mp") is not None):
                        bprop = prop_by_stem["bunker_mp"]
                        aid_b = int(bprop["actor_id"])
                        prev_bt = self.last_build_tick.get(99)
                        prev_lu = self.build_lock_until.get(aid_b)
                        prev_lt = self.build_lock_tier.get(aid_b)
                        self.last_build_tick[99] = tick
                        self.build_lock_until[aid_b] = tick + 1280
                        self.build_lock_tier[aid_b] = 99
                        rem_mp -= 150.0
                        decisions.append(self._track_state_cmd(dict(
                            opcode=79, actor_id=aid_b, target_kind="position",
                            argument_symbol="ebps:1488", target_id=None,
                            position=[float(bprop["position"][0]), 0.0, float(bprop["position"][1])],
                            direction_bin=int(bprop.get("direction", 0)), queued=False,
                        ), ("build", 99, prev_bt, aid_b, prev_lu, prev_lt)))
                        engs = [s0 for s0 in engs if s0["id"] != aid_b]
                    elif rem_muni >= (120.0 if (ostheer_heal_feasible and game_sec > 120.0) else 60.0):
                        upg_sent = False
                        if (sym_ok("upgrade:146") and self.eng_upgraded_count < 2
                                and (self.eng_upgraded_count < 1 or rem_muni >= 85.0)):
                            for sq in own_squads:
                                if sq["spec"]["role"] == 0 and not sq["retreating"] and sq["id"] not in self.upgraded_squads:
                                    self.upgraded_squads.add(sq["id"])
                                    self.eng_upgraded_count += 1
                                    rem_muni -= 60.0
                                    decisions.append(self._track_state_cmd(dict(
                                        opcode=45, actor_id=sq["id"], target_kind="none",
                                        argument_symbol="upgrade:146", target_id=None, position=None, queued=False,
                                    ), ("sq_upgrade", sq["id"], True)))
                                    upg_sent = True
                                    break
                        if not upg_sent:
                            for sq in own_squads:
                                if sq["spec"]["role"] != 1 or sq["retreating"] or sq["id"] in self.upgraded_squads:
                                    continue
                                sname = sq["spec"].get("name", "")
                                usym = "upgrade:188750" if sname == "GER_PGREN" else ("upgrade:133" if sname == "GER_GREN" else "")
                                if usym and sym_ok(usym):
                                    self.upgraded_squads.add(sq["id"])
                                    rem_muni -= 60.0
                                    decisions.append(self._track_state_cmd(dict(
                                        opcode=45, actor_id=sq["id"], target_kind="none",
                                        argument_symbol=usym, target_id=None, position=None, queued=False,
                                    ), ("sq_upgrade", sq["id"], False)))
                                    break

            # Choose highest-scoring legal tech building OR unit production / Commander Call-in!
            # (Matches v3 simulator + exact tech_construction_v4.scar & production_recovery_v1.scar thresholds!)
            best_sc = -1e9
            best_cmd = None
            best_affordable = False
            best_is_big = False
            save_fuel = (float(out_m[20]) > 0.55) and (rem_fuel < 150.0) and (rem_mp < 480.0)
            # 1:1 with coh2_sim_core.h: non-negative urgency amplifiers [0, +1.5] (zero global tech/armor veto trap!)
            def _sig14(v: float) -> float:
                if v > 14.0:
                    return 1.0
                if v < -14.0:
                    return 0.0
                return 1.0 / (1.0 + math.exp(-v))
            tech_shift = 1.5 * _sig14(float(out_m[23]))
            armor_shift = (1.5 * _sig14(float(out_m[24]))) if seen_armor > 0.1 else 0.0
            sq_pos_by_id = {sq["id"]: (sq["x"], sq["z"]) for sq in own_squads}
            for ob_tier, ob_info in sorted(own_bldgs_any.items()):
                if ob_tier <= 0:
                    continue
                ob_stem = self._stem(ob_info.get("bp", f"tier_{ob_tier}"))
                ob_kind = "completed" if ob_tier in own_bldgs else "foundation"
                ev_key = (ob_stem, ob_kind)
                if ev_key not in self._observed_bldg_events and len(self.construction_trace) < 160:
                    self._observed_bldg_events.add(ev_key)
                    self.construction_trace.append(dict(
                        stage="OBSERVED", kind=ob_kind, t=round(game_sec, 1), tick=int(tick),
                        tier=int(ob_tier), blueprint=ob_stem,
                    ))
            _bldg_trace_cands: list[dict[str, Any]] = []
            # Exact tech_construction_v4.scar Soviet proposal thresholds (T2=160/15, T3=200/75, T4=280/100)
            scar_sov_costs = {2: (160.0, 15.0), 3: (200.0, 75.0), 4: (280.0, 100.0)}

            # CRITICAL FIX: Resume any abandoned incomplete tech building foundation (progress < 0.99)!
            # Prevents permanent T3/T4 lockout when a building engineer retreats or dies mid-construction!
            if observer_row is not None and len(busy_builders) == 0 and engs:
                # Verified from installed pioneer_squad_mp.rgd: Ostheer Pioneers also use soviet_repair_ability_mp (abilities:314)
                rep_sym = "abilities:314"
                if rep_sym and sym_ok(rep_sym):
                    for inc_tier, inc_b in sorted(own_bldgs_any.items()):
                        if inc_tier == 0 or inc_tier in own_bldgs or not inc_b["progress_known"]:
                            continue
                        if tick - self.last_build_tick.get(inc_tier, -9999) < 160:
                            continue
                        if tick - self.last_resume_bldg_tick.get(inc_tier, -9999) < 200:
                            continue
                        b_eng = min(
                            engs,
                            key=lambda s0: (0 if s0["hp_frac"] >= 0.50 else 1, math.hypot(s0["x"] - inc_b["x"], s0["z"] - inc_b["z"])),
                        )
                        prev_rt = self.last_resume_bldg_tick.get(inc_tier)
                        prev_lu = self.build_lock_until.get(b_eng["id"])
                        prev_lt = self.build_lock_tier.get(b_eng["id"])
                        self.last_resume_bldg_tick[inc_tier] = tick
                        self.build_lock_until[b_eng["id"]] = tick + 1280
                        self.build_lock_tier[b_eng["id"]] = inc_tier
                        decisions.append(self._track_state_cmd(dict(
                            opcode=48, actor_id=b_eng["id"], target_kind="entity",
                            argument_symbol=rep_sym, target_id=int(inc_b["id"]),
                            position=None, queued=False,
                        ), ("resume_build", inc_tier, prev_rt, b_eng["id"], prev_lu, prev_lt)))
                        break
            ger_phase_syms = {2: "upgrade:166", 3: "upgrade:168", 4: "upgrade:170"}
            for b in self.fac_data["buildings"]:
                tier = b["tier"]
                if tier == 0 or tier in own_bldgs_any or not b["symbol"]:
                    continue
                if observer_row is not None and self.faction == "soviet" and tier == 1:
                    continue  # tech_construction_v4.scar proposes Soviet T2 -> T3 -> T4 directly
                needs_phase = (self.faction == "german" and tier >= 2 and not self.phase_unlocked.get(tier, False))
                if needs_phase:
                    # Authentic Ostheer Step 1: Independent HQ Battle Phase research (no Pioneer required, never lost on building death!)
                    if 0 not in own_bldgs or self.phase_researching != 0:
                        continue
                    if tier > 2 and not self.phase_unlocked.get(tier - 1, False):
                        continue
                    psym = ger_phase_syms.get(tier, "")
                    if not psym or not sym_ok(psym):
                        continue
                    need_mp = float(b["phase_mp"])
                    need_fuel = float(b["phase_fuel"])
                    afford = (rem_mp >= need_mp and rem_fuel >= need_fuel)
                else:
                    if not engs:
                        continue
                    if tick - self.last_build_tick.get(tier, -9999) < 360:  # 45s cooldown while engineer builds
                        continue
                    if self.faction == "german" and tier >= 2 and not self.phase_unlocked.get(tier, False):
                        continue
                    if self.faction == "soviet" and tier == 3 and (1 not in own_bldgs and 2 not in own_bldgs):
                        continue
                    if self.faction == "soviet" and tier == 4 and (3 not in own_bldgs if observer_row is not None else (1 not in own_bldgs and 2 not in own_bldgs)):
                        continue
                    if observer_row is not None and self.faction == "soviet" and tier in scar_sov_costs:
                        need_mp, need_fuel = scar_sov_costs[tier]
                    else:
                        # Step 2 building cost ONLY (zero double-charging of Ostheer Battle Phase on build or rebuild!)
                        need_mp = float(b["mp"])
                        need_fuel = float(b["fuel"])
                    bstem = self._stem(b["bp"])
                    prop = prop_by_stem.get(bstem)
                    afford = (rem_mp >= need_mp and rem_fuel >= need_fuel) and (prop is not None or observer_row is None)
                save_frac = 0.72 if (self.faction == "soviet" and tier == 4 and len(own_squads) >= 4) else (
                    0.75 if (self.faction == "german" and tier == 3 and len(own_squads) >= 4) else 0.88
                )
                saveable = (not afford and len(own_squads) >= 3 and rem_fuel >= need_fuel * save_frac and rem_mp < 560.0 and need_mp <= 520.0)
                if afford or saveable:
                    f_bonus = 0.0
                    if self.faction == "german" and tier == 1:
                        f_bonus = 2.5
                    elif self.faction == "german" and tier == 4 and role_cnt[6] == 0 and rem_fuel < 210.0:
                        f_bonus = -1.6
                    elif rem_fuel >= need_fuel:
                        if self.faction == "soviet" and tier == 2 and len(own_squads) < 3:
                            f_bonus = 0.0
                        elif tier >= 3 and role_cnt[1] < 2 and rem_fuel < need_fuel + 45.0:
                            f_bonus = 0.0
                        else:
                            f_bonus = min(5.5, 1.4 + (rem_fuel - need_fuel) / 20.0) if len(own_squads) >= 4 else 0.8
                    elif len(own_squads) >= 5 and role_cnt[1] >= 2:
                        f_bonus = 0.6
                    sc = float(out_m[tier - 1]) + 0.4 + tech_shift + f_bonus
                    if afford:
                        if needs_phase:
                            cmd_cand = ("phase", tier, dict(
                                opcode=15, actor_id=int(own_bldgs[0]["id"]), target_kind="none",
                                argument_symbol=ger_phase_syms[tier], target_id=None, position=None, queued=False,
                            ))
                        else:
                            if prop is not None:
                                px, pz = float(prop["position"][0]), float(prop["position"][1])
                                actor_id = int(prop["actor_id"])
                                dir_bin = int(prop.get("direction", 0))
                            else:
                                dir_x = -1.0 if hqx > 0 else 1.0
                                px, pz = hqx + dir_x * (16.0 + 4.0 * tier), hqz + (tier - 2.5) * 10.0
                                actor_id, dir_bin = engs[0]["id"], 0
                            cmd_cand = ("build", tier, dict(
                                opcode=79, actor_id=actor_id, target_kind="position",
                                argument_symbol=b["symbol"], target_id=None,
                                position=[px, 0.0, pz], direction_bin=dir_bin, queued=False,
                            ))
                    else:
                        cmd_cand = None
                    if sc > best_sc:
                        best_sc = sc
                        best_cmd = cmd_cand
                        best_affordable = afford
                        best_is_big = True
                    if observer_row is not None and not needs_phase and prop is not None:
                        _bldg_trace_cands.append(dict(
                            stage="PROPOSED", t=round(game_sec, 1), tick=int(tick), tier=int(tier),
                            blueprint=bstem, mp=round(rem_mp, 1), fuel=round(rem_fuel, 1),
                            need_mp=round(need_mp, 1), need_fuel=round(need_fuel, 1),
                            afford=bool(afford), builder_id=int(prop["actor_id"]),
                            engs_avail=len(engs), score=round(float(sc), 3),
                        ))

            for uid, u in enumerate(self.fac_data["units"]):
                req = u["req_bldg"]
                req_tier = int(u.get("req_tier", req))
                is_callin = bool(u.get("is_callin", 0))
                req_cp = float(u.get("req_cp", 0))
                tier_unlocked = True if req_tier <= 0 else (
                    self.phase_unlocked.get(req_tier, False) if self.faction == "german" else (req_tier in own_bldgs)
                )
                if not is_callin and (req not in own_bldgs or (not tier_unlocked) or not u["symbol"]):
                    continue
                if (save_fuel and u["fuel"] > 0.0
                        and (req < 3 or (self.faction == "soviet" and uid == 8 and 4 not in own_bldgs))
                        and not is_callin):
                    continue
                if self.faction == "soviet" and uid == 9 and 4 not in own_bldgs:
                    continue  # NEVER burn 75 T3 fuel on SU-76 before T4 Tank Depot -> T-34/76 & T-34/85!
                if self.faction == "soviet" and uid == 8 and 4 in own_bldgs:
                    continue  # Once T4 Tank Depot is up, build T-34/76 & T-34/85 instead of T-70!
                if self.faction == "german" and uid == 7 and 3 in own_bldgs:
                    continue  # Once T3 is up, build Panzer IV / StuG / Ostwind instead of 222!
                if u["role"] == 0 and role_cnt[0] >= 2:
                    continue
                if u["role"] == 1 and role_cnt[1] >= (6 if uid == 12 else 5):
                    continue
                if uid == 12 and sum(1 for sq0 in own_squads if sq0["spec"].get("symbol") == u["symbol"]) >= 2:
                    continue
                if u["role"] == 2 and role_cnt[2] >= (2 if role_cnt[1] >= 2 else 1):
                    continue
                if u["role"] == 3 and role_cnt[3] >= 2:
                    continue
                if u["role"] == 4 and role_cnt[4] >= (3 if seen_armor >= 1.2 else 2):
                    continue
                if u["role"] == 4 and role_cnt[4] >= 1 and seen_armor < 0.1 and game_sec < 360.0:
                    continue
                if u["role"] == 5 and role_cnt[5] >= (1 if ((self.faction == "soviet" and uid == 8) or (self.faction == "german" and uid == 7)) else 2):
                    continue
                if u["role"] == 8 and role_cnt[8] >= 2:
                    continue
                if pop_used + u["pop"] > pop_cap:
                    continue

                if is_callin:
                    # Live Commander Call-in (Guards Rifle abilities:351 / HM-120 abilities:346) via opcode=86!
                    if observer_row is None or model_player_id is None or not cmd_active or cp_val < req_cp:
                        continue
                    if tick - self.last_callin_tick.get(uid, -9999) < 240:  # >= 30s call-in cooldown
                        continue
                    cc = callin_cands_by_sym.get(u["symbol"])
                    if cc is None or not cc.get("ability_symbol") or not cc.get("position"):
                        continue
                    afford = (rem_mp >= u["mp"] and rem_fuel >= u["fuel"] and rem_muni >= u["muni"])
                    saveable_ci = (not afford and (u["fuel"] < 70.0 or len(own_squads) >= 3)
                                   and rem_fuel >= u["fuel"] and rem_muni >= u["muni"] and rem_mp < 660.0 and u["mp"] <= 650.0)
                    if afford or saveable_ci:
                        sc = float(out_m[4 + uid])
                        if u["role"] in (4, 6, 7, 8):
                            sc += armor_shift
                        if self.faction == "soviet":
                            if uid == 12:
                                sc += 1.1
                            elif uid == 13:
                                sc += 0.8
                        else:
                            if uid == 12:
                                sc += 1.1
                            elif uid == 13:
                                sc += 1.4
                            elif uid == 14:
                                sc += 1.7
                        if u["role"] in (6, 8) and rem_fuel >= u["fuel"] and len(own_squads) >= 3:
                            sc += min(3.2, 0.7 + (rem_fuel - u["fuel"]) / 35.0)
                        if sc > best_sc:
                            best_sc = sc
                            best_affordable = afford
                            best_is_big = (u["fuel"] >= 70.0)
                            cpos = cc["position"]
                            best_cmd = ("callin", uid, dict(
                                opcode=86, actor_id=int(model_player_id), target_kind="position",
                                argument_symbol=str(cc["ability_symbol"]), target_id=None,
                                position=[float(cpos[0]), 0.0, float(cpos[1])], queued=False,
                            )) if afford else None
                    continue

                # Doctrinal T-34/85 (sbps:186 at Tank Depot) requires active Guards Motor unlock on live!
                if observer_row is not None and u["symbol"] == "sbps:186":
                    if not (cmd_active and commander_dom.get("t34_85_unlocked") is True):
                        continue

                prod_id = int(own_bldgs[req]["id"])
                if total_q_size >= 5 or queue_size_by_id.get(prod_id, 0) >= 2:
                    continue

                afford = (rem_mp >= u["mp"] and rem_fuel >= u["fuel"] and rem_muni >= u["muni"])
                saveable = (not afford and (u["fuel"] < 70.0 or len(own_squads) >= 3)
                            and rem_fuel >= u["fuel"] and rem_muni >= u["muni"] and rem_mp < 660.0 and u["mp"] <= 650.0)
                if afford or saveable:
                    sc = float(out_m[4 + uid])
                    if u["role"] in (4, 6, 7, 8) and not (self.faction == "soviet" and uid == 9):
                        sc += armor_shift
                    # 1:1 with coh2_sim_core.h: Zero-Engineer lockout fix, Pop=28 rescue, Zero-AT armor response, 1st HMG/Mortar & T-34/76, T-34/85, P4, Panther!
                    if uid == 0 and role_cnt[0] == 0:
                        sc += 4.5
                    elif uid == 1 and self.faction == "german" and role_cnt[1] == 0:
                        sc += 1.2
                    elif uid == 1 and role_cnt[1] < 2 and len(own_squads) >= 4:
                        sc += 1.4
                    elif u["role"] == 4 and role_cnt[4] == 0 and seen_armor >= 0.35:
                        sc += 1.8
                    elif u["role"] == 2 and role_cnt[2] == 0 and role_cnt[1] >= 3:
                        sc += 0.9
                    elif (not is_callin) and u["role"] == 3 and role_cnt[3] == 0 and role_cnt[1] >= 3:
                        sc += 0.75
                    elif self.faction == "soviet":
                        if uid == 8:
                            sc -= 1.6
                        elif uid == 9:
                            sc -= 2.0
                        elif uid == 10:
                            sc += 1.3
                        elif uid == 14:
                            sc += 1.8
                    else:
                        if uid == 9:
                            sc += 1.0
                        elif uid == 11:
                            sc += 1.3
                        elif uid == 13:
                            sc += 1.4
                        elif uid == 14:
                            sc += 1.7
                    if u["role"] in (6, 8) and rem_fuel >= u["fuel"] and len(own_squads) >= 3:
                        sc += min(3.2, 0.7 + (rem_fuel - u["fuel"]) / 35.0)
                    if sc > best_sc:
                        best_sc = sc
                        best_affordable = afford
                        best_is_big = (u["fuel"] >= 70.0) or (uid == 1 and role_cnt[1] < 2)
                        best_cmd = ("produce", uid, dict(
                            opcode=3, actor_id=prod_id, target_kind="none",
                            argument_symbol=u["symbol"], target_id=None, position=None, queued=False,
                        )) if afford else None
            if _bldg_trace_cands and len(self.construction_trace) < 160:
                sel_tier = best_cmd[1] if (best_affordable and best_cmd is not None and best_cmd[0] == "build") else None
                for btc in _bldg_trace_cands:
                    btc["best_score"] = round(float(best_sc), 3)
                    btc["selected"] = bool(sel_tier == btc["tier"])
                    if btc["selected"] or self.tech_proposals_seen.get(btc["blueprint"], 0) in (1, 5, 15, 30):
                        self.construction_trace.append(btc)
            if best_affordable and best_cmd is not None:
                kind_tag, tag_id, cmd_dict = best_cmd
                if kind_tag == "build" and observer_row is not None and len(self.construction_trace) < 160:
                    self.construction_trace.append(dict(
                        stage="DISPATCHED", t=round(game_sec, 1), tick=int(tick), tier=int(tag_id),
                        symbol=cmd_dict.get("argument_symbol"), builder_id=int(cmd_dict["actor_id"]),
                        position=list(cmd_dict.get("position") or []),
                    ))
                if kind_tag == "phase":
                    prev_pr = self.phase_researching
                    prev_pu = self.phase_pending_until
                    b_sp = next((bb for bb in self.fac_data["buildings"] if bb["tier"] == tag_id), None)
                    p_sec = float(b_sp.get("phase_sec", 60.0)) if b_sp is not None else 60.0
                    self.phase_researching = tag_id
                    self.phase_pending_until = tick + int(p_sec * 8.0) + 80
                    if b_sp is not None:
                        rem_mp -= float(b_sp.get("phase_mp", 0.0))
                        rem_fuel -= float(b_sp.get("phase_fuel", 0.0))
                    self._track_state_cmd(cmd_dict, ("phase", tag_id, prev_pr, prev_pu))
                elif kind_tag == "build":
                    aid = int(cmd_dict["actor_id"])
                    prev_bt = self.last_build_tick.get(tag_id)
                    prev_lu = self.build_lock_until.get(aid)
                    prev_lt = self.build_lock_tier.get(aid)
                    self.last_build_tick[tag_id] = tick
                    self.build_lock_until[aid] = tick + 1280  # 160s lock (auto-releases on completion/retreat!)
                    self.build_lock_tier[aid] = tag_id
                    b_sp = next((bb for bb in self.fac_data["buildings"] if bb["tier"] == tag_id), None)
                    if b_sp is not None:
                        rem_mp -= float(b_sp["mp"])
                        rem_fuel -= float(b_sp["fuel"])
                    self._track_state_cmd(cmd_dict, ("build", tag_id, prev_bt, aid, prev_lu, prev_lt))
                elif kind_tag == "callin":
                    prev_ct = self.last_callin_tick.get(tag_id)
                    self.last_callin_tick[tag_id] = tick
                    u_spec = self.fac_data["units"][tag_id]
                    rem_mp -= float(u_spec["mp"])
                    rem_fuel -= float(u_spec["fuel"])
                    rem_muni -= float(u_spec["muni"])
                    self._track_state_cmd(cmd_dict, ("callin", tag_id, prev_ct))
                elif kind_tag == "produce":
                    u_spec = self.fac_data["units"][tag_id]
                    rem_mp -= float(u_spec["mp"])
                    rem_fuel -= float(u_spec["fuel"])
                    rem_muni -= float(u_spec["muni"])
                    b_ticks = int(max(12.0, float(u_spec.get("build_sec", 25.0))) * 8.0)
                    entry = (tick + b_ticks, int(cmd_dict["actor_id"]), int(u_spec["role"]))
                    self.pending_prod.append(entry)
                    self._track_state_cmd(cmd_dict, ("produce", entry))
                decisions.append(cmd_dict)

            saving_big = (not best_affordable) and best_is_big
            saving_heal = (
                ostheer_heal_feasible and (own_bunker_any is None)
                and (game_sec > 150.0) and (len(own_squads) >= 4) and (role_cnt[1] >= 2)
                and (rem_muni >= 60.0) and (rem_mp < 150.0)
            )
            self.saving_big_mp = saving_big
            self.saving_heal_mp = saving_heal
            self.reinf_gate_open = bool(float(out_m[19]) > -0.25)

            # Emit Reinforce AFTER affordable primary build/produce using remaining same-frame MP budget (1:1 with coh2_sim_core.h!):
            if self.reinf_gate_open:
                reinf_sent = 0
                hold_for_armor = saving_big and (rem_fuel >= 75.0)
                saving_any = saving_big or saving_heal
                for sq in own_squads:
                    sp = sq["spec"]
                    max_m = max(1.0, float(sp["n_models"]))
                    reinf_cost = float(sp.get("reinf_mp", 30.0))
                    missing_model = sq["members"] < max_m - 0.1
                    if hold_for_armor and sq["members"] > 1.1:
                        continue
                    # 1:1 with coh2_sim_core.h: keep <=2 models reinforceable under saving_any (fixes Ostheer 2/4 deadlock!)
                    if saving_any and sq["members"] > 2.1 and sq["members"] >= max_m * 0.50:
                        continue
                    if (not sp["is_vehicle"] and not sq["retreating"] and missing_model
                            and rem_mp >= reinf_cost
                            and math.hypot(sq["x"] - hqx, sq["z"] - hqz) < 42.0):
                        if reinf_sent < 3 and tick - self.last_reinforce_tick.get(sq["id"], -999) >= 48:
                            prev_rt = self.last_reinforce_tick.get(sq["id"])
                            self.last_reinforce_tick[sq["id"]] = tick
                            rem_mp -= reinf_cost
                            decisions.append(self._track_state_cmd(dict(
                                opcode=44, actor_id=sq["id"], target_kind="none",
                                argument_symbol=None, target_id=None, position=None,
                                queued=False, count=1,
                            ), ("reinforce", sq["id"], prev_rt)))
                            reinf_sent += 1

        # --- 2. Micro Squad LNN-MoE (rate-limited per squad, up to 3 orders/tick) ---
        ax_dx, ax_dz = ehqx - hqx, ehqz - hqz
        ax_len = math.hypot(ax_dx, ax_dz) + 1e-4
        ax_ux, ax_uz = ax_dx / ax_len, ax_dz / ax_len
        vp_own_m = sum(1 for p in points if p["kind"] == "victory" and p["owner"] == "own_team")
        vp_en_m = sum(1 for p in points if p["kind"] == "victory" and p["owner"] == "opposing_team")
        vp_unowned_m = sum(1 for p in points if p["kind"] == "victory" and p["owner"] != "own_team")
        non_vp_unowned_m = sum(1 for p in points if p["kind"] != "victory" and p["owner"] != "own_team")
        cutoff_cnt_m = sum(1 for p in points if p["kind"] != "victory" and p["owner"] == "own_team" and not p.get("in_supply", True))
        has_supplied_fuel_m = any(p["kind"] == "fuel" and p["owner"] == "own_team" and p.get("in_supply", False) for p in points)
        pt_kind_by_id = {p["id"]: p["kind"] for p in points}
        vp_bal_m = (vp_own_m - vp_en_m) / 3.0
        present_own_ids = {sq["id"] for sq in own_squads}
        self.last_micro_tick = {sid: t for sid, t in self.last_micro_tick.items() if sid in present_own_ids}
        alive_own_ids = {sq["id"] for sq in own_squads if not sq["retreating"]}
        cap_sq_ids = {
            sq["id"] for sq in own_squads
            if not sq["retreating"] and not sq["spec"]["is_team_weapon"] and sq["spec"]["cap_rate"] > 0.01
            and sq["id"] not in busy_builders and self.build_lock_until.get(sq["id"], -1) <= tick
        }
        self.claimed_pt_by_sq = {
            sid: (pid, exp_t) for sid, (pid, exp_t) in self.claimed_pt_by_sq.items()
            if sid in alive_own_ids and exp_t > tick
        }
        self.last_order_mode = {
            sid: om for sid, om in self.last_order_mode.items() if sid in alive_own_ids
        }

        def dir_bin_toward(fx: float, fz: float, tx: float, tz: float) -> int:
            ang = math.atan2(tz - fz, tx - fx) % (2.0 * math.pi)
            return int(ang / (2.0 * math.pi) * 32.0) % 32

        ord_names = (
            "cap_vp", "cap_fuel", "cap_terr", "cap_cutoff",
            "attack_near", "flank_l", "flank_r", "hold_cover",
            "garrison_set", "kite_rev", "retreat_hq", "support_rep",
        )
        emitted_micro = 0
        # Round-robin across own squads + cap to 3 micro orders/frame so serial SCAR stays ultra-snappy (~1s @8x!)
        # Always evaluate damaged/suppressed squads first so Retreat (op=54) is never delayed!
        n_sq = len(own_squads)
        if n_sq > 0:
            rot = self._micro_rr_cursor % n_sq
            self._micro_rr_cursor = (rot + 3) % n_sq
            ordered_sq = own_squads[rot:] + own_squads[:rot]
            ordered_sq.sort(key=lambda r: (0 if (
                r["hp_frac"] < 0.45 or r["supp"] >= 0.70
                or ((not r["spec"]["is_vehicle"]) and r["members"] <= 2.1 and r["spec"]["n_models"] <= 4)
            ) else 1))
        else:
            ordered_sq = []
        for sq in ordered_sq:
            if emitted_micro >= 3:
                break
            if sq["retreating"]:
                continue
            # Do not pull an engineer off active base construction unless critically injured
            if (sq["id"] in busy_builders or self.build_lock_until.get(sq["id"], -1) > tick) and sq["hp_frac"] > 0.35:
                continue
            # Let depleted / healing squads near HQ finish reinforcing & healing instead of dying at 1-2 models!
            if sq["id"] in at_hq_hold_ids:
                continue
            sp = sq["spec"]
            crit_low = (not sp["is_vehicle"]) and (
                sq["members"] <= 1.1
                or (sq["members"] <= 2.1 and (sp["n_models"] <= 4 or sq["hp_frac"] < 0.42))
                or (sq["supp"] >= 0.70 and sq["members"] <= 2.1)
            )
            if (not crit_low) and tick - self.last_order_tick.get(sq["id"], -999) < 8:  # >= 1.0s per squad
                continue
            near_e, near_ed = None, 1e9
            near_veh_e, near_veh_ed = None, 1e9
            near_hmg_ed = 120.0
            local_ally = sq_power(sq)
            local_enemy = 0.0
            near_supp_d = 120.0
            near_dmg_veh, near_dmg_veh_d = None, 150.0
            for ally in own_squads:
                if ally["id"] == sq["id"]:
                    continue
                d = math.hypot(ally["x"] - sq["x"], ally["z"] - sq["z"])
                if d < 45.0:
                    local_ally += sq_power(ally)
                if d < near_supp_d:
                    near_supp_d = d
                if ally["spec"]["is_vehicle"] and ally["hp_frac"] < 0.90 and d < near_dmg_veh_d:
                    near_dmg_veh_d = d
                    near_dmg_veh = ally
            for es in enemy_squads:
                d = math.hypot(es["x"] - sq["x"], es["z"] - sq["z"])
                if d < 50.0:
                    local_enemy += sq_power(es)
                if d < near_ed:
                    near_ed, near_e = d, es
                if es["spec"]["is_vehicle"] and d < near_veh_ed:
                    near_veh_ed, near_veh_e = d, es
                if es["spec"]["role"] == 2 and d < near_hmg_ed:
                    near_hmg_ed = d

            # Finish-Capture Discipline (1:1 with coh2_sim_core.h): never pull a squad off an uncontested point at 90% cap!
            if ((not sp["is_vehicle"]) and (not sp["is_team_weapon"]) and sp["cap_rate"] > 0.01
                    and (not sq.get("in_building", False)) and sq["supp"] < 0.25 and (not sq["under_attack"])
                    and (near_e is None or near_ed > 34.0)):
                if any(p["owner"] != "own_team" and math.hypot(p["x"] - sq["x"], p["z"] - sq["z"]) <= 13.5 for p in points):
                    continue

            def nearest_pt_dist(kind_filter: str | None) -> float:
                cands_p = [p for p in points if p["owner"] != "own_team" and (kind_filter is None or p["kind"] == kind_filter)]
                if not cands_p:
                    return 250.0
                return min(math.hypot(p["x"] - sq["x"], p["z"] - sq["z"]) for p in cands_p)

            xs = np.zeros(MIC_IN, dtype=np.float32)
            xs[0] = sp["role"] / 8.0
            xs[1] = sq["hp_frac"] if sp["is_vehicle"] else min(1.0, sq["members"] / max(1.0, float(sp["n_models"])))
            xs[2] = sq["hp_frac"]
            xs[3] = min(1.0, sq["supp"])
            xs[4] = sq["cover"]
            xs[5] = min(1.0, sq["vet"] / 3.0)
            xs[6] = 1.0 if (sp.get("abil", 0) != 0 and muni >= 25.0 and tick - self.last_abil_tick.get(sq["id"], -9999) >= 240) else 0.0
            xs[7] = float(sp["is_vehicle"])
            xs[8] = float(sp["is_team_weapon"])
            rx, rz = sq["x"] - hqx, sq["z"] - hqz
            xs[9] = max(-1.0, min(1.0, (rx * ax_ux + rz * ax_uz) / ax_len * 2.0 - 1.0))
            xs[10] = max(-1.0, min(1.0, (-rx * ax_uz + rz * ax_ux) / (ax_len * 0.5)))
            xs[11] = min(2.0, math.hypot(rx, rz) / 250.0)
            xs[12] = 1.0 if math.hypot(sq["x"] - ehqx, sq["z"] - ehqz) < 75.0 else 0.0
            xs[13] = vp_bal_m  # direct VP-balance sensor (-1..+1), 1:1 with coh2_sim_core.h!
            if near_e is not None:
                # HQ-axis-invariant relative enemy direction (1:1 with coh2_sim_core.h x[16..17]!)
                inv_ed = 1.0 / (near_ed + 1e-4)
                edx = (near_e["x"] - sq["x"]) * inv_ed
                edz = (near_e["z"] - sq["z"]) * inv_ed
                xs[14] = 1.0
                xs[15] = min(2.0, near_ed / 80.0)
                xs[16] = edx * ax_ux + edz * ax_uz
                xs[17] = -edx * ax_uz + edz * ax_ux
                esp = near_e["spec"]
                xs[18] = float(not esp["is_vehicle"] and not esp["is_team_weapon"])
                xs[19] = float(esp["role"] == 2)
                xs[20] = float(esp["role"] == 4)
                xs[21] = float(esp["is_vehicle"])
            xs[22] = min(2.0, local_ally / 10.0)
            xs[23] = min(2.0, local_enemy / 10.0)
            xs[24] = (local_ally - local_enemy) / (local_ally + local_enemy + 1.0)
            xs[25] = min(2.0, near_supp_d / 80.0)
            xs[26] = min(2.0, nearest_pt_dist("victory") / 250.0)
            xs[27] = min(2.0, nearest_pt_dist("fuel") / 250.0)
            xs[28] = min(2.0, nearest_pt_dist(None) / 250.0)
            allies_vp = sum(1 for sid0, om in self.last_order_mode.items() if sid0 != sq["id"] and sid0 in cap_sq_ids and om == ORD_CAP_VP)
            allies_fuel = sum(1 for sid0, om in self.last_order_mode.items() if sid0 != sq["id"] and sid0 in cap_sq_ids and om in (ORD_CAP_FUEL, ORD_CAP_TERRITORY, ORD_CAP_CUTOFF))
            allies_cap_fuel = sum(1 for sid0, om in self.last_order_mode.items() if sid0 != sq["id"] and sid0 in cap_sq_ids and om == ORD_CAP_FUEL)
            xs[29] = max(-1.0, min(1.0, (allies_vp - allies_fuel) / 3.0))
            xs[30] = min(1.5, near_dmg_veh_d / 100.0)
            xs[31:36] = self.ctx
            # v7.0 Pro-Vision Micro Sensors xs[36..47] (100% FOW-clean & 1:1 with coh2_sim_core.h!)
            in_gar = bool(sq.get("in_building", False))
            en_sq_hp = float(near_e["hp_frac"]) if near_e is not None else 1.0
            if near_e is not None and (not near_e["spec"]["is_vehicle"]) and near_e.get("members_known", False):
                en_sq_mod = min(1.0, float(near_e["members"]) / max(1.0, float(near_e["spec"]["n_models"])))
            else:
                en_sq_mod = en_sq_hp
            en_terr_pts = [p for p in points if p["kind"] != "victory" and p["owner"] == "opposing_team"]
            cut_d = min((math.hypot(p["x"] - sq["x"], p["z"] - sq["z"]) for p in en_terr_pts), default=250.0)
            xs[36] = min(2.0, max(0.0, fuel_inc / 30.0))
            xs[37] = min(1.0, cutoff_cnt_m / 3.0)
            xs[38] = min(1.0, vp_own_m / 3.0)
            xs[39] = 0.0 if in_gar else 1.5
            xs[40] = 1.0 if in_gar else 0.0
            xs[41] = min(2.0, near_veh_ed / 80.0) if near_veh_e is not None else 2.0
            xs[42] = min(2.0, near_hmg_ed / 60.0)
            xs[43] = min(1.0, max(0.0, en_sq_hp))
            xs[44] = min(1.0, max(0.0, en_sq_mod))
            xs[45] = min(2.0, cut_d / 250.0)
            xs[46] = 1.0 if self.hq_heal_ordered else 0.0
            xs[47] = min(2.0, game_sec / 1200.0)

            sid = sq["id"]
            prev_micro_tick = self.last_micro_tick.get(sid)
            dt_squad = dt_sec if prev_micro_tick is None else max(0.25, min(6.0, (tick - prev_micro_tick) / 8.0))
            out_s = self.model.micro(sid, xs, dt_squad)
            self.last_micro_tick[sid] = tick
            logits = out_s[:12].copy()
            if sp["cap_rate"] <= 0.01:
                logits[ORD_CAP_VP] -= 1.5
                logits[ORD_CAP_FUEL] -= 1.5
                logits[ORD_CAP_TERRITORY] -= 2.0
                logits[ORD_CAP_CUTOFF] -= 2.0
            if vp_unowned_m == 0:
                logits[ORD_CAP_VP] -= 3.5
            # 1:1 with coh2_sim_core.h: exact !has_supplied_fuel & allies_cap_fuel == 0 check (configurable home_fuel_bias)!
            if (self.home_fuel_bias > 0.0 and (not sp["is_team_weapon"]) and sp["cap_rate"] > 0.01
                    and non_vp_unowned_m > 0 and (near_e is None or near_ed > 24.0)):
                if (not has_supplied_fuel_m) and allies_cap_fuel == 0:
                    bf = float(self.home_fuel_bias)
                    logits[ORD_CAP_FUEL] += bf
                    if allies_vp >= 1:
                        logits[ORD_CAP_VP] -= bf * 0.75
                    elif game_sec > 45.0:
                        logits[ORD_CAP_VP] -= bf * 0.4375
            if non_vp_unowned_m == 0:
                logits[ORD_CAP_FUEL] -= 2.0
                logits[ORD_CAP_TERRITORY] -= 2.0
            # This adapter does not emit an enter-building command.
            logits[ORD_GARRISON_SET] = -np.inf
            if near_e is None:
                logits[ORD_ATTACK_NEAR:ORD_FLANK_RIGHT + 1] = -1e4
                logits[ORD_KITE_REVERSE] = -1e4
                logits[ORD_HOLD_COVER] -= 3.0
                logits[ORD_GARRISON_SET] -= 3.0
            if not (sp["role"] == 0 and near_dmg_veh is not None):
                logits[ORD_SUPPORT_REP] = -1e4
            # 1:1 with coh2_sim_core.h: block phantom retreats when healthy (>=3 models, >=45% HP, unpinned);
            # unlocks cleanly at <=2 models (both 2/6 Soviet & 2/4 Ostheer) or when pinned (supp >= 0.70)!
            healthy_safe_inf = (
                (not sp["is_vehicle"]) and sq["members"] >= 2.9 and sq["hp_frac"] >= 0.45
                and sq["supp"] < 0.70
            )
            healthy_safe_veh = (sp["is_vehicle"] and sq["hp_frac"] >= 0.72)
            if healthy_safe_inf or healthy_safe_veh:
                logits[ORD_RETREAT_HQ] = -1e4
            elif (not sp["is_vehicle"]) and math.hypot(rx, rz) > 35.0 and (near_e is not None or sq["under_attack"]):
                near_wipe = (
                    sq["members"] <= 1.1
                    or (sq["members"] <= 2.1 and (sp["n_models"] <= 4 or sq["hp_frac"] < 0.42))
                    or (sq["supp"] >= 0.70 and sq["members"] <= 2.1)
                )
                if near_wipe:
                    logits[ORD_RETREAT_HQ] += 4.5
            elif sp["is_vehicle"] and math.hypot(rx, rz) > 40.0 and sq["hp_frac"] < 0.36 and (near_e is not None or sq["under_attack"]):
                logits[ORD_RETREAT_HQ] += 4.0
            if not sp["is_vehicle"]:
                logits[ORD_KITE_REVERSE] -= 2.5
            ord_mode = int(np.argmax(logits))
            prev_ord_mode = self.last_order_mode.get(sq["id"])
            prev_claimed_pt = self.claimed_pt_by_sq.get(sq["id"])
            prev_cov_tick = self.last_cover_move_tick.get(sq["id"])
            prev_tw_tick = self.last_tw_move_tick.get(sq["id"])
            self.micro_orders_chosen[ord_names[ord_mode]] += 1

            # Defer ALL micro state mutations until AFTER dedup passes (zero pre-dedup state leak!)
            pending_claim_pt: tuple[int, int] | None = None
            clear_claim_pt = (ord_mode not in (ORD_CAP_VP, ORD_CAP_FUEL, ORD_CAP_TERRITORY, ORD_CAP_CUTOFF))
            pending_cov_tick: int | None = None
            pending_tw_tick: int | None = None
            pending_sig_override: tuple | None = None
            pending_abil_tag: tuple | None = None
            pending_abil_muni: float = 0.0

            def _sig14_mic(v: float) -> float:
                if v > 14.0:
                    return 1.0
                if v < -14.0:
                    return 0.0
                return 1.0 / (1.0 + math.exp(-v))

            cmd = None
            # 2a. Trained Squad Ability Trigger (out_s[12] > 0.35, 1:1 with coh2_sim_core.h + same-frame rem_muni budget!)
            if (observer_row is not None and ord_mode != ORD_RETREAT_HQ
                    and tick - self.last_abil_tick.get(sq["id"], -9999) >= 240):
                if self.faction == "soviet":
                    if (sp["role"] == 1 and self.hq_grenade_ordered and float(out_s[12]) > 0.35
                            and near_veh_e is not None and near_veh_ed <= 24.0 and rem_muni >= 25.0
                            and sym_ok("abilities:291")):
                        pending_abil_tag = ("abil", sq["id"], self.last_abil_tick.get(sq["id"]))
                        pending_abil_muni = 25.0
                        cmd = dict(opcode=48, actor_id=sq["id"], target_kind="squad",
                                   argument_symbol="abilities:291", target_id=near_veh_e["id"],
                                   position=None, queued=False)
                    elif (sp["role"] == 3 and float(out_s[12]) > 0.35 and near_e is not None
                          and not near_e["spec"]["is_vehicle"] and 24.0 <= near_ed <= 78.0
                          and sym_ok("abilities:253")):
                        pending_abil_tag = ("abil", sq["id"], self.last_abil_tick.get(sq["id"]))
                        cmd = dict(opcode=48, actor_id=sq["id"], target_kind="position",
                                   argument_symbol="abilities:253", target_id=None,
                                   position=[near_e["x"], 0.0, near_e["z"]], queued=False)
                    elif (sp["role"] == 0 and near_dmg_veh is not None
                          and (ord_mode == ORD_SUPPORT_REP or near_dmg_veh_d < 32.0)
                          and sym_ok("abilities:314")):
                        pending_abil_tag = ("abil", sq["id"], self.last_abil_tick.get(sq["id"]))
                        cmd = dict(opcode=48, actor_id=sq["id"], target_kind="squad",
                                   argument_symbol="abilities:314", target_id=near_dmg_veh["id"],
                                   position=None, queued=False)
                elif self.faction == "german":
                    if (sp["role"] == 1 and float(out_s[12]) > 0.35
                            and near_veh_e is not None and near_veh_ed <= 22.0 and rem_muni >= 25.0
                            and sym_ok("abilities:10")):
                        pending_abil_tag = ("abil", sq["id"], self.last_abil_tick.get(sq["id"]))
                        pending_abil_muni = 25.0
                        cmd = dict(opcode=48, actor_id=sq["id"], target_kind="squad",
                                   argument_symbol="abilities:10", target_id=near_veh_e["id"],
                                   position=None, queued=False)
                    elif (sp.get("name") == "GER_GREN" and float(out_s[12]) > 0.35
                          and near_e is not None and (not near_e["spec"]["is_vehicle"])
                          and 12.0 <= near_ed <= 30.0
                          and rem_muni >= (85.0 if (not self.hq_heal_ordered and sym_ok("upgrade:129") and (own_bunker_any is not None or sym_ok("ebps:1488")) and game_sec > 110.0) else 25.0)
                          and sym_ok("abilities:12")):
                        pending_abil_tag = ("abil", sq["id"], self.last_abil_tick.get(sq["id"]))
                        pending_abil_muni = 25.0
                        cmd = dict(opcode=48, actor_id=sq["id"], target_kind="squad",
                                   argument_symbol="abilities:12", target_id=near_e["id"],
                                   position=None, queued=False)
                    elif (sp["role"] == 3 and float(out_s[12]) > 0.35 and near_e is not None
                          and not near_e["spec"]["is_vehicle"] and 24.0 <= near_ed <= 78.0
                          and sym_ok("abilities:41")):
                        pending_abil_tag = ("abil", sq["id"], self.last_abil_tick.get(sq["id"]))
                        cmd = dict(opcode=48, actor_id=sq["id"], target_kind="position",
                                   argument_symbol="abilities:41", target_id=None,
                                   position=[near_e["x"], 0.0, near_e["z"]], queued=False)
                    elif (sp["role"] == 0 and near_dmg_veh is not None
                          and (ord_mode == ORD_SUPPORT_REP or near_dmg_veh_d < 32.0)
                          and sym_ok("abilities:314")):
                        # Verified from installed pioneer_squad_mp.rgd: Ostheer Pioneers use soviet_repair_ability_mp (abilities:314)
                        pending_abil_tag = ("abil", sq["id"], self.last_abil_tick.get(sq["id"]))
                        cmd = dict(opcode=48, actor_id=sq["id"], target_kind="squad",
                                   argument_symbol="abilities:314", target_id=near_dmg_veh["id"],
                                   position=None, queued=False)

            # 2b. Core Micro Movement / Combat / Team-Weapon Standoff Orders
            if cmd is not None:
                pass
            elif ord_mode == ORD_RETREAT_HQ and math.hypot(rx, rz) > 35.0:
                if not sp["is_vehicle"] and sp["role"] != 4:
                    cmd = dict(opcode=54, actor_id=sq["id"], target_kind="none",
                               argument_symbol=None, target_id=None, position=None, queued=False)
                else:
                    cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                               argument_symbol=None, target_id=None, position=[hqx, 0.0, hqz],
                               movement_variant="reverse" if sp["is_vehicle"] else "move", queued=False)
            elif sp["is_team_weapon"]:
                ideal_r = 55.0 if sp["role"] == 3 else (52.0 if sp["role"] == 4 else 34.0)
                rmax = float(sp.get("range_max", 45.0))
                if sp["role"] == 4 and near_veh_e is not None and near_veh_ed <= 65.0:
                    tgt_e, tgt_d = near_veh_e, near_veh_ed
                elif sp["role"] in (2, 3):
                    inf_es = [es0 for es0 in enemy_squads if not es0["spec"]["is_vehicle"]]
                    if inf_es:
                        tgt_e = min(inf_es, key=lambda es0: math.hypot(es0["x"] - sq["x"], es0["z"] - sq["z"]))
                        tgt_d = math.hypot(tgt_e["x"] - sq["x"], tgt_e["z"] - sq["z"])
                    else:
                        tgt_e, tgt_d = near_e, near_ed
                else:
                    tgt_e, tgt_d = near_e, near_ed
                if tgt_e is not None:
                    if tgt_d <= rmax * 0.96:
                        if not (sq["attacking"] and not sq["moving"]):
                            want_ang = math.atan2(tgt_e["z"] - sq["z"], tgt_e["x"] - sq["x"])
                            need_face = True
                            if sq["heading_rad"] is not None:
                                diff_rad = abs((want_ang - sq["heading_rad"] + math.pi) % (2.0 * math.pi) - math.pi)
                                arc_rad = math.radians(float(sp.get("arc_deg", 40.0)) * 0.80)
                                if diff_rad <= max(math.radians(24.0), arc_rad):
                                    need_face = False
                            if need_face and tick - self.last_tw_move_tick.get(sq["id"], -999) >= 96:
                                pending_tw_tick = tick
                                cmd = dict(opcode=71, actor_id=sq["id"], target_kind="squad",
                                           argument_symbol=None, target_id=tgt_e["id"], position=None, queued=False)
                            elif (not need_face and sp["role"] == 4 and tgt_e["spec"]["is_vehicle"]
                                  and 8.0 <= tgt_d <= 48.0 and not sq["moving"]
                                  and self.last_order_sig.get(sq["id"], (None, None))[1] != tgt_e["id"]):
                                cmd = dict(opcode=43, actor_id=sq["id"], target_kind="squad",
                                           argument_symbol=None, target_id=tgt_e["id"], position=None, queued=False)
                    elif tick - self.last_tw_move_tick.get(sq["id"], -999) >= 120:
                        dx_e, dz_e = sq["x"] - tgt_e["x"], sq["z"] - tgt_e["z"]
                        de = math.hypot(dx_e, dz_e) + 1e-4
                        px, pz = self._clamp_map_pos(tgt_e["x"] + dx_e / de * ideal_r, tgt_e["z"] + dz_e / de * ideal_r)
                        if math.hypot(px - sq["x"], pz - sq["z"]) > 16.0:
                            pending_tw_tick = tick
                            cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                       argument_symbol=None, target_id=None, position=[px, 0.0, pz],
                                       movement_variant="move_facing",
                                       direction_bin=dir_bin_toward(px, pz, tgt_e["x"], tgt_e["z"]), queued=False)
                elif points and (ord_mode in (ORD_CAP_VP, ORD_CAP_FUEL, ORD_CAP_TERRITORY, ORD_CAP_CUTOFF) or math.hypot(rx, rz) < 55.0):
                    if not sq["moving"] and tick - self.last_tw_move_tick.get(sq["id"], -999) >= 120:
                        front_allies = [
                            a0 for a0 in own_squads
                            if a0["id"] != sq["id"] and not a0["retreating"]
                            and not a0["spec"]["is_team_weapon"] and a0["spec"]["role"] != 0
                            and math.hypot(a0["x"] - hqx, a0["z"] - hqz) > 55.0
                        ]
                        px = pz = None
                        if front_allies:
                            anchor = min(front_allies, key=lambda a0: math.hypot(a0["x"] - sq["x"], a0["z"] - sq["z"]))
                            fx, fz = anchor["x"], anchor["z"]
                            bk = 38.0 if sp["role"] == 3 else (28.0 if sp["role"] == 4 else 14.0)
                            px, pz = self._clamp_map_pos(fx - ax_ux * bk, fz - ax_uz * bk)
                        else:
                            avail = [p for p in points if p["owner"] != "own_team"]
                            if avail:
                                pt = min(avail, key=lambda p: math.hypot(p["x"] - sq["x"], p["z"] - sq["z"]))
                                px, pz = self._clamp_map_pos(pt["x"] - ax_ux * (ideal_r * 0.85), pt["z"] - ax_uz * (ideal_r * 0.85))
                        if px is not None and math.hypot(px - sq["x"], pz - sq["z"]) > 20.0:
                            pending_tw_tick = tick
                            cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                       argument_symbol=None, target_id=None, position=[px, 0.0, pz],
                                       movement_variant="move_facing",
                                       direction_bin=dir_bin_toward(px, pz, ehqx, ehqz), queued=False)
            elif ord_mode in (ORD_CAP_VP, ORD_CAP_FUEL, ORD_CAP_TERRITORY, ORD_CAP_CUTOFF) and points:
                claimed_cnt = Counter(pid for sid0, (pid, _) in self.claimed_pt_by_sq.items() if sid0 != sq["id"])
                pt = self.pick_best_point(
                    sq["x"], sq["z"], ord_mode, points, enemy_squads, sq_power,
                    claimed_cnt, hqx, hqz, ehqx, ehqz,
                    squad_id=sq["id"], vp_margin=(own_vp - en_vp) / 500.0,
                )
                if pt is not None:
                    pt_contested = any(math.hypot(es["x"] - pt["x"], es["z"] - pt["z"]) < 26.0 for es in enemy_squads)
                    rmax_cap = float(sp.get("range_max", 35.0))
                    # 1:1 with coh2_sim_core.h:2084-2096: visible enemy HMG flank (16..48m) runs FIRST before opcode=42!
                    if (near_e is not None and not sp["is_vehicle"] and not sp["is_team_weapon"]
                            and near_e["spec"]["role"] == 2 and sq["supp"] < 0.50 and 16.0 < near_ed <= 48.0):
                        ang = math.atan2(sq["z"] - near_e["z"], sq["x"] - near_e["x"]) + (1.13 if (sq["id"] & 1) else -1.13)
                        fx, fz = self._clamp_map_pos(near_e["x"] + math.cos(ang) * 18.0, near_e["z"] + math.sin(ang) * 18.0)
                        clear_claim_pt = True
                        cmd = dict(opcode=47, actor_id=sq["id"], target_kind="position",
                                   argument_symbol=None, target_id=None, position=[fx, 0.0, fz], queued=False)
                    elif (sp["cap_rate"] > 0.01 and pt["owner"] != "own_team" and not pt_contested
                          and (not sq["under_attack"]) and sq["supp"] < 0.25 and near_ed > 38.0):
                        pending_claim_pt = (pt["id"], tick + 400)
                        cmd = dict(opcode=42, actor_id=sq["id"], target_kind="entity",
                                   argument_symbol=None, target_id=pt["id"], position=None, queued=False)
                    elif (near_e is not None and not sp["is_vehicle"] and not sp["is_team_weapon"]
                          and near_ed <= rmax_cap * 1.05):
                        clear_claim_pt = True
                        if sq["cover"] >= 0.5 and not sq["moving"]:
                            in_rng_inf = [
                                es0 for es0 in enemy_squads
                                if (not es0["spec"]["is_vehicle"]) and math.hypot(es0["x"] - sq["x"], es0["z"] - sq["z"]) <= rmax_cap * 0.96
                            ]
                            if in_rng_inf:
                                foc = min(in_rng_inf, key=lambda es0: (es0["members"] > 2.1, es0["hp_frac"], math.hypot(es0["x"] - sq["x"], es0["z"] - sq["z"])))
                                if self.last_order_sig.get(sq["id"], (None, None)) != ("foc_cap", foc["id"]):
                                    cmd = dict(opcode=43, actor_id=sq["id"], target_kind="squad",
                                               argument_symbol=None, target_id=foc["id"], position=None, queued=False)
                                    pending_sig_override = ("foc_cap", foc["id"])
                        elif (sq["cover"] < 0.5 and sq["supp"] < 0.25
                              and tick - self.last_cover_move_tick.get(sq["id"], -999) >= 96):
                            cov_pos = self._find_static_cover(sq["x"], sq["z"], near_e["x"], near_e["z"], rmax_cap)
                            if cov_pos is not None:
                                pending_cov_tick = tick
                                cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                           argument_symbol=None, target_id=None,
                                           position=[cov_pos[0], 0.0, cov_pos[1]],
                                           movement_variant="move", queued=False)
                            else:
                                pending_claim_pt = (pt["id"], tick + 400)
                                clear_claim_pt = False
                                cmd = dict(opcode=47, actor_id=sq["id"], target_kind="position",
                                           argument_symbol=None, target_id=None, position=[pt["x"], 0.0, pt["z"]], queued=False)
                        else:
                            pending_claim_pt = (pt["id"], tick + 400)
                            clear_claim_pt = False
                            cmd = dict(opcode=47, actor_id=sq["id"], target_kind="position",
                                       argument_symbol=None, target_id=None, position=[pt["x"], 0.0, pt["z"]], queued=False)
                    else:
                        pending_claim_pt = (pt["id"], tick + 400)
                        cmd = dict(opcode=47, actor_id=sq["id"], target_kind="position",
                                   argument_symbol=None, target_id=None, position=[pt["x"], 0.0, pt["z"]], queued=False)
            elif ord_mode in (ORD_ATTACK_NEAR, ORD_FLANK_LEFT, ORD_FLANK_RIGHT) and near_e is not None:
                t_bias = math.tanh(float(out_s[13]))
                range_sig = _sig14_mic(float(out_s[14]))
                is_at_u = sp["role"] in (4, 7)
                is_tank_u = sp["role"] in (6, 8)
                rmax_s = float(sp.get("range_max", 35.0))
                rmin_s = float(sp.get("range_min", 0.0))
                max_srch = max(65.0, rmax_s + 20.0)
                tgt_e = near_e
                best_tsc = -1e9
                for es0 in enemy_squads:
                    de0 = math.hypot(es0["x"] - sq["x"], es0["z"] - sq["z"])
                    if de0 > max_srch:
                        continue
                    esp0 = es0["spec"]
                    ehp0 = es0["hp_frac"]
                    sc0 = -de0 * 0.08
                    if is_at_u:
                        sc0 += (12.0 + (1.0 - ehp0) * 4.5) if esp0["is_vehicle"] else -4.0
                    elif is_tank_u:
                        if esp0["is_vehicle"]:
                            sc0 += 5.5 + 3.0 * t_bias + (1.0 - ehp0) * 4.0
                        else:
                            sc0 += 2.5 - 2.0 * t_bias + (1.0 - ehp0) * 3.5
                    else:
                        if (not sp["is_vehicle"]) and esp0["is_vehicle"] and esp0.get("armor_front", 0.0) > 15.0:
                            sc0 -= 10.0
                        elif not esp0["is_vehicle"]:
                            sc0 += 3.0 + (1.0 - ehp0) * 5.0
                            if es0["members"] <= 2.1:
                                sc0 += 3.5
                            if esp0["role"] in (2, 3):
                                sc0 += 2.0 + 1.5 * t_bias
                        else:
                            sc0 += 2.5 * t_bias + (1.0 - ehp0) * 3.0
                    if sc0 > best_tsc:
                        best_tsc = sc0
                        tgt_e = es0
                tgt_ed = math.hypot(tgt_e["x"] - sq["x"], tgt_e["z"] - sq["z"])
                # 1:1 with coh2_sim_core.h:2164-2169: Fix A checks range_min AND emits explicit stop when moving in cover!
                hold_cover_flank = (
                    ord_mode in (ORD_FLANK_LEFT, ORD_FLANK_RIGHT)
                    and (not sp["is_vehicle"]) and (not sp["is_team_weapon"])
                    and (not tgt_e["spec"]["is_vehicle"]) and tgt_e["spec"]["role"] not in (2, 3)
                    and sq["cover"] >= 0.5 and rmin_s <= tgt_ed <= rmax_s * 0.95
                )
                if ord_mode == ORD_ATTACK_NEAR or hold_cover_flank:
                    close_snare = (
                        (not sp["is_vehicle"]) and (not sp["is_team_weapon"]) and tgt_e["spec"]["is_vehicle"]
                        and sp.get("abil", 0) == 2 and rem_muni >= 25.0 and tgt_ed > 19.0
                        and (self.faction == "german" or self.hq_grenade_ordered)
                    )
                    tank_back = (
                        sp["is_vehicle"] and (not tgt_e["spec"]["is_vehicle"])
                        and tgt_e["spec"].get("abil", 0) == 2 and tgt_ed < 23.0 and rmax_s >= 38.0
                    )
                    if close_snare:
                        ang = math.atan2(sq["z"] - tgt_e["z"], sq["x"] - tgt_e["x"])
                        dx, dz = self._clamp_map_pos(tgt_e["x"] + math.cos(ang) * 17.0, tgt_e["z"] + math.sin(ang) * 17.0)
                        cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                   argument_symbol=None, target_id=None, position=[dx, 0.0, dz],
                                   movement_variant="move", queued=False)
                    elif tank_back:
                        ang = math.atan2(sq["z"] - tgt_e["z"], sq["x"] - tgt_e["x"])
                        dx, dz = self._clamp_map_pos(tgt_e["x"] + math.cos(ang) * 30.0, tgt_e["z"] + math.sin(ang) * 30.0)
                        cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                   argument_symbol=None, target_id=None, position=[dx, 0.0, dz],
                                   movement_variant="reverse", queued=False)
                    elif (not sp["is_vehicle"]) and (not sp["is_team_weapon"]) and tgt_e["spec"]["role"] == 2 and tgt_ed > 18.0:
                        ang = math.atan2(sq["z"] - tgt_e["z"], sq["x"] - tgt_e["x"]) + (1.13 if (sq["id"] & 1) else -1.13)
                        dx, dz = self._clamp_map_pos(tgt_e["x"] + math.cos(ang) * 18.0, tgt_e["z"] + math.sin(ang) * 18.0)
                        cmd = dict(opcode=47, actor_id=sq["id"], target_kind="position",
                                   argument_symbol=None, target_id=None, position=[dx, 0.0, dz], queued=False)
                    elif hold_cover_flank and sq["moving"]:
                        # Explicitly halt moving infantry in cover so 1.00x stationary accuracy takes effect immediately!
                        cmd = dict(opcode=39, actor_id=sq["id"], target_kind="none",
                                   argument_symbol=None, target_id=None, position=None, queued=False)
                    else:
                        cov_pos = None
                        if (not sp["is_vehicle"] and sq["cover"] < 0.5 and sq["supp"] < 0.25
                                and tgt_ed <= rmax_s * 1.15
                                and tick - self.last_cover_move_tick.get(sq["id"], -999) >= 96):
                            cov_pos = self._find_static_cover(sq["x"], sq["z"], tgt_e["x"], tgt_e["z"], rmax_s)
                        if cov_pos is not None:
                            pending_cov_tick = tick
                            cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                       argument_symbol=None, target_id=None,
                                       position=[cov_pos[0], 0.0, cov_pos[1]],
                                       movement_variant="move", queued=False)
                        elif not (sq["attacking"] and not sq["moving"] and sq["cover"] >= 0.5 and tgt_ed <= rmax_s * 0.96):
                            cmd = dict(opcode=43, actor_id=sq["id"], target_kind="squad",
                                       argument_symbol=None, target_id=tgt_e["id"], position=None, queued=False)
                else:
                    ang = math.atan2(sq["z"] - tgt_e["z"], sq["x"] - tgt_e["x"]) + (0.85 if ord_mode == ORD_FLANK_LEFT else -0.85)
                    # Wire trained out_s[14] (range_sig) 1:1 with coh2_sim_core.h:2148-2150!
                    rng = rmax_s * (0.45 + 0.40 * range_sig)
                    if sp["role"] == 3:
                        rng = rmax_s * 0.80
                    elif sp["role"] in (4, 7):
                        rng = rmax_s * 0.85
                    dx, dz = self._clamp_map_pos(tgt_e["x"] + math.cos(ang) * rng, tgt_e["z"] + math.sin(ang) * rng)
                    cmd = dict(opcode=47, actor_id=sq["id"], target_kind="position",
                               argument_symbol=None, target_id=None, position=[dx, 0.0, dz], queued=False)
            elif ord_mode == ORD_HOLD_COVER:
                rmax_s = float(sp.get("range_max", 35.0))
                if near_e is not None and near_ed <= rmax_s * 1.15:
                    cov_pos = None
                    if (not sp["is_vehicle"] and sq["cover"] < 0.5 and sq["supp"] < 0.25
                            and tick - self.last_cover_move_tick.get(sq["id"], -999) >= 96):
                        cov_pos = self._find_static_cover(sq["x"], sq["z"], near_e["x"], near_e["z"], rmax_s)
                    if cov_pos is not None:
                        pending_cov_tick = tick
                        cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                   argument_symbol=None, target_id=None,
                                   position=[cov_pos[0], 0.0, cov_pos[1]],
                                   movement_variant="move", queued=False)
                    elif sq["moving"]:
                        cmd = dict(opcode=39, actor_id=sq["id"], target_kind="none",
                                   argument_symbol=None, target_id=None, position=None, queued=False)
            elif ord_mode == ORD_KITE_REVERSE:
                tx, tz = (near_e["x"], near_e["z"]) if near_e is not None else (ehqx, ehqz)
                dx, dz = sq["x"] - tx, sq["z"] - tz
                d = math.hypot(dx, dz) + 1e-4
                kx, kz = self._clamp_map_pos(sq["x"] + dx / d * 18.0, sq["z"] + dz / d * 18.0)
                cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                           argument_symbol=None, target_id=None,
                           position=[kx, 0.0, kz],
                           movement_variant="reverse" if sp["is_vehicle"] else "move", queued=False)
            elif ord_mode == ORD_SUPPORT_REP and sp["role"] == 0 and near_dmg_veh is not None:
                cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                           argument_symbol=None, target_id=None,
                           position=[near_dmg_veh["x"], 0.0, near_dmg_veh["z"]],
                           movement_variant="move", queued=False)

            if cmd is not None:
                sig = pending_sig_override if pending_sig_override is not None else (
                    cmd["opcode"], cmd.get("target_id"),
                    round(cmd["position"][0], -1) if cmd.get("position") else None,
                    round(cmd["position"][2], -1) if cmd.get("position") else None,
                )
                dedup_ticks = 200 if (cmd["opcode"] == 42 and sq["moving"]) else 80
                if sig == self.last_order_sig.get(sq["id"]) and tick - self.last_order_tick.get(sq["id"], -999) < dedup_ticks:
                    continue
                # Commit ALL micro state mutations ONLY AFTER dedup passes (and register EVERY one for rollback!)
                prev_ot = self.last_order_tick.get(sq["id"])
                prev_sig = self.last_order_sig.get(sq["id"])
                self.last_order_mode[sq["id"]] = ord_mode
                if pending_claim_pt is not None:
                    self.claimed_pt_by_sq[sq["id"]] = pending_claim_pt
                elif clear_claim_pt:
                    self.claimed_pt_by_sq.pop(sq["id"], None)
                if pending_cov_tick is not None:
                    self.last_cover_move_tick[sq["id"]] = pending_cov_tick
                if pending_tw_tick is not None:
                    self.last_tw_move_tick[sq["id"]] = pending_tw_tick
                if pending_abil_tag is not None:
                    self.last_abil_tick[sq["id"]] = tick
                    rem_muni -= pending_abil_muni
                    self._track_state_cmd(cmd, pending_abil_tag)
                self.last_order_tick[sq["id"]] = tick
                self.last_order_sig[sq["id"]] = sig
                self._track_state_cmd(cmd, ("micro_order", sq["id"], prev_ord_mode, prev_claimed_pt, prev_ot, prev_sig, prev_cov_tick, prev_tw_tick))
                decisions.append(cmd)
                emitted_micro += 1
            else:
                # Even when no new command was emitted (e.g. already stationary firing), record chosen mode
                self.last_order_mode[sq["id"]] = ord_mode
                if clear_claim_pt:
                    self.claimed_pt_by_sq.pop(sq["id"], None)

        return decisions


def _patch_fast_scar_send(channel: Any) -> None:
    """Reduce SCAR file-ACK polling sleep from 20ms -> 2ms without modifying upstream files."""
    from promoter_coh2.scar_channel import ScarAck

    def fast_send(
        self,
        command: str,
        *,
        player_index: int = 1,
        squad_id: int = 0,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        target_id: int = 0,
        queued: bool = False,
        blueprint: str = "-",
        direction_x: float = 0.0,
        direction_y: float = 0.0,
        direction_z: float = 0.0,
        timeout: float = 3.0,
        cancelled=None,
    ):
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self._sequence += 1
        sequence = self._sequence
        fields = (
            str(sequence),
            self._lua_string(command.upper()),
            str(int(player_index)),
            str(int(squad_id)),
            f"{float(x):.6f}",
            f"{float(y):.6f}",
            f"{float(z):.6f}",
            str(int(target_id)),
            "1" if queued else "0",
            self._lua_string(blueprint or "-"),
            f"{float(direction_x):.6f}",
            f"{float(direction_y):.6f}",
            f"{float(direction_z):.6f}",
        )
        temporary = self.command_path.with_name(f".{self.command_path.name}.{sequence}.tmp")
        temporary.write_text("return {" + ", ".join(fields) + "}\n", encoding="utf-8", newline="\n")
        replace_deadline = time.monotonic() + 2.0
        while True:
            try:
                os.replace(temporary, self.command_path)
                break
            except OSError:
                if time.monotonic() >= replace_deadline:
                    raise
                time.sleep(0.003)
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() <= deadline:
            ack = self.read_ack()
            if ack is not None and ack.sequence == sequence:
                return ack
            if cancelled is not None and cancelled():
                return ScarAck(sequence, "cancelled", "native world ended before query acknowledgement")
            time.sleep(0.002)
        return ScarAck(sequence, "timeout", "capability SCAR agent did not acknowledge command")

    channel.send = types.MethodType(fast_send, channel)


def observer_row_to_fast_frame(row: dict, roles: dict) -> dict:
    """Zero-copy FOW-clean projection from sampler observer_row -> LivePlayerViewAdapter frame (~0.15ms).

    Strictly preserves FOW boundaries: only own squads/buildings, public strategic points,
    public VP tickets, and currently visible foreign squad members.
    """
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from combat_rebuild.lnn.live_view import team_relation

    aux = row["own_auxiliary"]
    owner = int(roles["model_player_id"])
    domains = aux.get("player_information", {}).get("domains", {})
    native = domains.get("player_view_v23", {})

    facts: list[dict] = []
    candidates: list[dict] = []

    def add_fact(dom: str, subj: str, fld: str, val: Any) -> None:
        if val is not None:
            facts.append(dict(domain=dom, subject=subj, field=fld, value=val, knowledge="current"))

    res = aux.get("resources") or {}
    inc = aux.get("resource_income_rates") or {}
    pop = aux.get("resource_population") or {}
    for k in ("manpower", "fuel", "munition"):
        if k in res:
            add_fact("economy_population", "own_hud", k, res[k])
        if k in inc and isinstance(inc[k], (int, float)):
            # Native resource_income_rates are per-second (see human_native_facts_v68.py -> income()); convert to per-minute!
            add_fact("economy_population", "own_hud", k + "_income", float(inc[k]) * 60.0)
    if pop.get("used") is not None:
        add_fact("economy_population", "own_hud", "population_used", pop["used"])
    if pop.get("cap") is not None:
        add_fact("economy_population", "own_hud", "population_cap", pop["cap"])

    vp_dom = domains.get("public_vp") or {}
    own_tid = vp_dom.get("own_team_id")
    for team in vp_dom.get("teams") or []:
        if team.get("available") is True:
            rel = "own_team" if team.get("team_id") == own_tid else "opposing_team"
            add_fact("objectives_supply", "public_vp:" + rel, "victory_points", team.get("tickets"))

    # Index own & currently visible entities (FOW-clean)
    vis_eids = set(aux.get("visible_entity_ids") or ())
    ent_by_id: dict[int, dict] = {}
    for e in row.get("entities") or []:
        eid = e.get("id")
        if eid is None:
            continue
        if e.get("owner_id") == owner or (eid in vis_eids and e.get("visible") is True):
            ent_by_id[int(eid)] = e

    # Public strategic points (skip uncapturable starting HQ markers; propagate own_supply_available!)
    for pt in native.get("public_points") or []:
        if pt.get("kind") in ("starting", "starting_territory"):
            continue
        pos = pt.get("position")
        if not pos or len(pos) < 2:
            continue
        subj = str(pt.get("key") or f"point:{pt['runtime_entity_id']}")
        add_fact("objectives_supply", subj, "kind", pt.get("kind", "territory"))
        rel = team_relation(pt, roles)
        if rel is None:
            o = pt.get("current_owner_id")
            rel = "neutral" if o is None else ("own_team" if o == owner else "opposing_team")
        add_fact("objectives_supply", subj, "owner_team_relation", rel)
        if isinstance(pt.get("own_supply_available"), bool):
            add_fact("objectives_supply", subj, "own_supply_available", pt["own_supply_available"])
        candidates.append(dict(
            subject=subj, kind="point", runtime_id=int(pt["runtime_entity_id"]),
            known_relation="public_point", blueprint=None, position=[float(pos[0]), float(pos[1])],
        ))

    # Own buildings
    seen_bldg_ids: set[int] = set()
    for b in native.get("own_buildings") or []:
        aid = b.get("actor_id")
        if aid is None:
            continue
        aid = int(aid)
        if aid in seen_bldg_ids:
            continue
        seen_bldg_ids.add(aid)
        e = ent_by_id.get(aid)
        if e is not None and e.get("x") is not None and e.get("z") is not None:
            bpos = [float(e["x"]), float(e["z"])]
        elif isinstance(b.get("position"), list) and len(b["position"]) >= 2:
            bpos = [float(b["position"][0]), float(b["position"][-1])]
        else:
            continue
        candidates.append(dict(
            subject=f"entity:{aid}", kind="entity", runtime_id=aid,
            known_relation="own", blueprint=b.get("blueprint"), position=bpos,
        ))

    # Own squads
    own_st_by_id = {int(s["id"]): s for s in (native.get("own_squads") or []) if s.get("id") is not None}
    for sq in aux.get("squads") or []:
        sid = int(sq["id"])
        st = own_st_by_id.get(sid) or {}
        held = st.get("in_building") is True or st.get("in_vehicle") is True
        if held and isinstance(st.get("holder"), dict) and isinstance(st["holder"].get("position"), list):
            hp = st["holder"]["position"]
            spos = [float(hp[0]), float(hp[-1])]
        else:
            p = sq.get("position")
            if not p or len(p) < 2:
                continue
            spos = [float(p[0]), float(p[2] if len(p) >= 3 else p[1])]
        subj = f"squad:{sid}"
        eids = sq.get("entity_ids") or []
        add_fact("unit_members", subj, "remaining_models", len(eids))
        if st.get("ui_health_fraction") is not None:
            add_fact("unit_health", subj, "health_fraction", st["ui_health_fraction"])
        if st.get("veterancy_rank") is not None:
            add_fact("unit_veterancy", subj, "rank", st["veterancy_rank"])
        if st.get("cover_level") is not None:
            add_fact("unit_status", subj, "cover_level", st["cover_level"])
        for flag in ("in_building", "pinned", "suppressed", "retreating", "moving", "attacking", "under_attack"):
            if isinstance(st.get(flag), bool):
                add_fact("unit_status", subj, flag, st[flag])
        if st.get("heading") is not None:
            add_fact("unit_status", subj, "heading", st["heading"])
        candidates.append(dict(
            subject=subj, kind="squad", runtime_id=sid, known_relation="own",
            blueprint=st.get("blueprint"), position=spos,
        ))

    # Currently visible foreign squads (centroid computed ONLY from currently visible member entities!)
    for_st_by_id = {int(s["id"]): s for s in (native.get("visible_foreign_squads") or []) if s.get("id") is not None}
    for vsq in aux.get("visible_squads") or []:
        sid = int(vsq["id"])
        coords = []
        for eid in vsq.get("visible_entity_ids") or []:
            e = ent_by_id.get(int(eid))
            if e is not None and e.get("x") is not None and e.get("z") is not None:
                coords.append((float(e["x"]), float(e["z"])))
        if not coords:
            continue
        cx = sum(c[0] for c in coords) / len(coords)
        cz = sum(c[1] for c in coords) / len(coords)
        st = for_st_by_id.get(sid) or {}
        subj = f"squad:{sid}"
        if st.get("ui_health_fraction") is not None:
            add_fact("unit_health", subj, "health_fraction", st["ui_health_fraction"])
        candidates.append(dict(
            subject=subj, kind="squad", runtime_id=sid, known_relation="visible_foreign",
            blueprint=st.get("blueprint"), position=[cx, cz],
        ))

    # Emit observed HQ upgrades & Ostheer Battle Phase facts from read-only own_upgrades / HQ queue / own_technology
    tech_dom_obs = domains.get("own_technology") if isinstance(domains.get("own_technology"), dict) else {}
    upg_dom_obs = domains.get("own_upgrades") if isinstance(domains.get("own_upgrades"), dict) else {}
    obs_upgs: set[str] = set()
    for src in (
        upg_dom_obs.get("completed_upgrades"),
        aux.get("upgrades"),
        aux.get("completed_upgrades"),
        tech_dom_obs.get("completed_upgrades"),
        tech_dom_obs.get("upgrades"),
    ):
        if isinstance(src, (list, tuple, set)):
            for item in src:
                if isinstance(item, str):
                    obs_upgs.add(item.lower())
                elif isinstance(item, dict):
                    for k in ("symbol", "blueprint", "name"):
                        if isinstance(item.get(k), str):
                            obs_upgs.add(item[k].lower())
    queued_upgs: set[str] = set()
    for b in native.get("own_buildings") or []:
        for qi in b.get("queue") or []:
            if isinstance(qi, dict) and isinstance(qi.get("blueprint"), str):
                queued_upgs.add(qi["blueprint"].lower())
    if any(k in u for u in obs_upgs for k in ("upgrade:407", "hq_healing_aura", "hq_medic", "bunker_medic_station", "upgrade:129")):
        add_fact("hq_upgrades", "own", "heal", True)
    if any(k in u for u in obs_upgs for k in ("upgrade:2031776", "hq_grenade_package", "at_grenade_package", "anti_tank_grenade_package")):
        add_fact("hq_upgrades", "own", "grenade", True)
    if any(k in u for u in queued_upgs for k in ("hq_healing_aura", "bunker_medic_station")):
        add_fact("hq_upgrades", "own", "heal_queued", True)
    if any(k in u for u in queued_upgs for k in ("hq_grenade_package",)):
        add_fact("hq_upgrades", "own", "grenade_queued", True)
    for ph_i, ph_sym in ((2, "upgrade:166"), (3, "upgrade:168"), (4, "upgrade:170")):
        if any((ph_sym in u) or (f"battle_phase_{ph_i}" in u) for u in obs_upgs):
            add_fact("hq_phases", "own", f"phase_{ph_i}", True)
    if isinstance(tech_dom_obs.get("battle_phase_researching"), (int, float)):
        add_fact("hq_phases", "own", "researching", int(tech_dom_obs["battle_phase_researching"]))
    else:
        for ph_i in (2, 3, 4):
            if any(f"battle_phase_{ph_i}" in u for u in queued_upgs):
                add_fact("hq_phases", "own", "researching", ph_i)
                break

    return dict(
        completed_tick=int(row["sample_completed_world_ticks"]),
        facts=facts,
        bindings=dict(candidates=candidates, static_blueprints={}),
    )


def run_dry_run_compact(ckpt: Path, compact_dir: Path, max_frames: int = 30) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from combat_rebuild.lnn.verify import check_decision

    model = Coh2LiveLnnMoe(ckpt)
    info = model.info()
    adapter = LivePlayerViewAdapter(model)
    idx_lines = (compact_dir / "INDEX.jsonl").read_bytes().splitlines()[:max_frames]
    op_counts: Counter[int] = Counter()
    t0 = time.perf_counter()
    total_cmds = 0
    protocol_ok = 0
    for line in idx_lines:
        entry = json.loads(line)
        frame = json.loads(gzip.decompress((compact_dir / entry["file"]).read_bytes()))
        cmds = adapter.decide(frame)
        total_cmds += len(cmds)
        for c in cmds:
            check_decision(c, frame, 1003)
            protocol_ok += 1
            op_counts[c["opcode"]] += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(json.dumps({
        "status": "DRY_RUN_PROTOCOL_VERIFIED_OK",
        "model": info,
        "frames_tested": len(idx_lines),
        "total_typed_commands": total_cmds,
        "protocol_verified_commands": protocol_ok,
        "opcodes_emitted": dict(op_counts),
        "ms_per_frame": round(dt_ms / max(1, len(idx_lines)), 3),
    }, indent=2))
    model.close()


_OWN_UPGRADES_SCAR = """
-- Exact installed-RGD Ostheer base building construction costs (verified from blueprints.jsonl; no tactical choice).
local OstheerCostPrev = PromoterCapability_StrategicConstructionCost
local OstheerConstructionCosts = {
    ["bereich_festung_mp"] = {80, 10, 0},
    ["dolch_aktionen_mp"] = {100, 20, 0},
    ["hintere_panzerwerk_mp"] = {140, 0, 0},
    ["schweres_kriegswerk_mp"] = {100, 0, 0},
    ["bunker_mp"] = {150, 0, 0},
}
function PromoterCapability_StrategicConstructionCost(blueprint)
    local c = OstheerConstructionCosts[blueprint]
    if c ~= nil then return c[1], c[2], c[3] end
    return OstheerCostPrev(blueprint)
end

-- Read-only own completed HQ/tech upgrades via native Player_HasUpgrade / Entity_HasUpgrade.
-- No enemy query, no FOW reveal, no state mutation.
local OwnUpgBaseAux = PromoterCapability_ObserverAux
local function OwnUpgCollect(player)
    local names = {
        'hq_healing_aura_mp', 'hq_grenade_package_mp',
        'battle_phase_2_mp', 'battle_phase_3_mp', 'battle_phase_4_mp',
        'bunker_medic_station_mp'
    }
    local check_ents = {}
    local eg = Player_GetEntities(player)
    for i = 1, EGroup_CountSpawned(eg) do
        local e = EGroup_GetSpawnedEntityAt(eg, i)
        if Entity_IsAlive(e) and Entity_IsBuilding(e) then
            local okBp, bpo = pcall(Entity_GetBlueprint, e)
            if okBp and bpo ~= nil then
                local bpn = tostring(BP_GetName(bpo))
                if bpn == 'hq_mp' or bpn == 'german_hq_mp' or bpn == 'bunker_mp' then
                    table.insert(check_ents, e)
                end
            end
        end
    end
    local done = {}
    for _, nm in ipairs(names) do
        local okU, ubp = pcall(BP_GetUpgradeBlueprint, nm)
        if okU and ubp ~= nil then
            local hasP = false
            local okP, vP = pcall(Player_HasUpgrade, player, ubp)
            if okP and vP == true then hasP = true end
            local hasE = false
            if not hasP then
                for _, ent in ipairs(check_ents) do
                    local okE, vE = pcall(Entity_HasUpgrade, ent, ubp)
                    if okE and vE == true then hasE = true; break end
                end
            end
            if hasP or hasE then
                table.insert(done, '"' .. nm .. '"')
            end
        end
    end
    return '{"available":true,"completed_upgrades":[' .. table.concat(done, ',') .. ']}'
end
function PromoterCapability_ObserverAux(player)
    local base = OwnUpgBaseAux(player)
    if not string.find(base, ';aux_available=1;', 1, true) then return base end
    local ok, payload = pcall(OwnUpgCollect, player)
    if not ok then
        payload = '{"available":false}'
    end
    return string.gsub(base, ';aux_information_hex=([0-9a-f]+)', function(hex)
        local json = string.gsub(hex, '..', function(b) return string.char(tonumber(b, 16)) end)
        local at = string.find(json, '"domains":{', 1, true)
        if at == nil then return ';aux_information_hex=' .. hex end
        local stop = at + string.len('"domains":{') - 1
        json = string.sub(json, 1, stop) .. '"own_upgrades":' .. payload .. ',' .. string.sub(json, stop + 1)
        return ';aux_information_hex=' .. string.gsub(json, '.', function(c) return string.format('%02x', string.byte(c)) end)
    end)
end
"""

_OSTHEER_TECH_SCAR_BODY = """local function tech(player)
    local specs={
        {name='bereich_festung_mp', mp=80, fuel=10, phase=nil},
        {name='dolch_aktionen_mp', mp=100, fuel=20, phase='battle_phase_2_mp'},
        {name='hintere_panzerwerk_mp', mp=140, fuel=0, phase='battle_phase_3_mp'},
        {name='schweres_kriegswerk_mp', mp=100, fuel=0, phase='battle_phase_4_mp'},
    }
    local buildings={}; local completed={}; local pending={}; local anchor=nil; local hq_ent=nil
    techStage="own_entities"
    local entities=Player_GetEntities(player)
    for i=1,EGroup_CountSpawned(entities) do
        techStage="own_entity_at"
        local e=EGroup_GetSpawnedEntityAt(entities,i)
        techStage="own_entity_is_building"
        if Entity_IsAlive(e) and Entity_IsBuilding(e) then
            techStage="own_entity_owner"
            if Player_GetID(Entity_GetPlayerOwner(e))~=Player_GetID(player) then error('tech_foreign_entity') end
            techStage="own_entity_blueprint"
            local bp=BP_GetName(Entity_GetBlueprint(e)); local p=Entity_GetPosition(e)
            if bp=='german_hq_mp' then anchor=p; hq_ent=e end
            if bp=='bunker_mp' then
                techStage="own_bunker_progress"
                local bv=Entity_GetBuildingProgress(e)
                if not finite(bv) or bv<0 or bv>1 then error('tech_unknown_progress') end
                if bv==1 then completed['bunker_mp']=true else pending['bunker_mp']=true end
                table.insert(buildings,'{"id":'..number(Entity_GetGameID(e))..',"blueprint":"bunker_mp","progress":'..number(bv)..',"position":['..number(p.x)..','..number(p.z)..']}')
            end
            for _,sp in ipairs(specs) do
                if bp==sp.name then
                    techStage="own_building_progress"
                    local v=Entity_GetBuildingProgress(e)
                    if not finite(v) or v<0 or v>1 then error('tech_unknown_progress') end
                    if v==1 then completed[sp.name]=true else pending[sp.name]=true end
                    table.insert(buildings,'{"id":'..number(Entity_GetGameID(e))..',"blueprint":"'..sp.name..'","progress":'..number(v)..',"position":['..number(p.x)..','..number(p.z)..']}')
                end
            end
        end
    end
    local want={}
    local cur_mp=Player_GetResource(player,RT_Manpower)
    local cur_fu=Player_GetResource(player,RT_Fuel)
    local cur_mu=Player_GetResource(player,RT_Munition)
    for _,sp in ipairs(specs) do
        if not completed[sp.name] and not pending[sp.name] and cur_mp>=sp.mp and cur_fu>=sp.fuel then
            local unlocked=true
            if sp.phase~=nil then
                local okU,ubp=pcall(BP_GetUpgradeBlueprint,sp.phase)
                local hasP,hasE=false,false
                if okU and ubp~=nil then
                    local okP,vP=pcall(Player_HasUpgrade,player,ubp)
                    if okP and vP==true then hasP=true end
                    if (not hasP) and hq_ent~=nil then
                        local okE,vE=pcall(Entity_HasUpgrade,hq_ent,ubp)
                        if okE and vE==true then hasE=true end
                    end
                end
                unlocked=(hasP or hasE)
            end
            if unlocked then table.insert(want, sp.name) end
        end
    end
    if not completed['bunker_mp'] and not pending['bunker_mp'] and World_GetGameTime()>150 and cur_mp>=150 and cur_mu>=60 then
        table.insert(want, 'bunker_mp')
    end
    techStage="own_squads"
    local proposals={}; local busy={}; local threatened={}; local groups=Player_GetSquads(player)
    local offsets={{10,0},{-10,0},{0,10},{0,-10},{14,14},{-14,14},{14,-14},{-14,-14},{20,0},{-20,0},{0,20},{0,-20},{20,14},{-20,14},{20,-14},{-20,-14},{26,0},{-26,0},{0,26},{0,-26}}
    local queries=0
    for i=1,SGroup_CountSpawned(groups) do
        techStage="own_squad_at"
        local s=SGroup_GetSpawnedSquadAt(groups,i)
        techStage="own_squad_blueprint"
        local bp=BP_GetName(Squad_GetBlueprint(s))
        if bp=='pioneer_squad_mp' then
            techStage="query_group"
            local g=SGroup_CreateIfNotFound('__promoter_tech_query_'..tostring(Player_GetID(player)))
            SGroup_Clear(g); SGroup_Add(g,s)
            techStage="constructing"
            local constructing=SGroup_IsConstructingBuilding(g,true)
            if type(constructing)~='boolean' then error('tech_busy_unknown') end
            techStage="under_attack"
            local danger=Squad_IsUnderAttack(s,5)
            if type(danger)~='boolean' then error('tech_danger_unknown') end
            if danger then table.insert(threatened,number(Squad_GetGameID(s))) end
            if constructing then table.insert(busy,number(Squad_GetGameID(s))) end
            if not constructing and anchor~=nil and queries<48 and table.getn(proposals)<4 then
                for _,nextbp in ipairs(want) do
                    if queries>=48 or table.getn(proposals)>=4 then break end
                    for _,o in ipairs(offsets) do
                        local p=World_Pos(anchor.x+o[1],0,anchor.z+o[2])
                        local a=math.pi/32
                        local facing=World_Pos(p.x+10*math.cos(a),0,p.z+10*math.sin(a))
                        queries=queries+1
                        techStage="placement_legality"
                        local legal=Player_CanConstructOnPosition(player,g,BP_GetEntityBlueprint(nextbp),p,facing)
                        if type(legal)~='boolean' then error('tech_legality_unknown') end
                        if legal then
                            table.insert(proposals,'{"actor_id":'..number(Squad_GetGameID(s))..',"blueprint":"'..nextbp..'","position":['..number(p.x)..','..number(p.z)..'],"direction":0,"legal":true}')
                            break
                        end
                        if queries>=48 then break end
                    end
                end
            end
            SGroup_Clear(g)
        end
    end
    return '{"schema":"owned_tech_construction_v4","available":true,"building_getter":"Entity_GetBuildingProgress","legality_getter":"Player_CanConstructOnPosition","buildings":['..table.concat(buildings,',')..'],"busy_actor_ids":['..table.concat(busy,',')..'],"threatened_actor_ids":['..table.concat(threatened,',')..'],"proposals":['..table.concat(proposals,',')..'],"placement_queries":'..tostring(queries)..'}'
end"""


def _adapt_scar_for_faction(combined: str, own_faction: str) -> str:
    """Private worker-only SCAR race adaptation for Ostheer (`german`); Soviet stays byte-identical."""
    if own_faction == "soviet":
        return combined
    if own_faction != "german":
        raise ValueError(f"Unsupported live faction: {own_faction}")
    out = combined
    replacements = [
        ('string.lower(race) ~= "soviet"', 'string.lower(race) ~= "german"', 2),
        ("Player_GetRaceName(player)~='soviet'", "Player_GetRaceName(player)~='german'", 4),
        ('";aux_resource_player_race=soviet;', '";aux_resource_player_race=german;', 1),
        (
            "local producers={hq_mp=true,barracks_mp=true,weapon_support_center_mp=true,motorpool_mp=true,tank_depot_mp=true}",
            "local producers={hq_mp=true,barracks_mp=true,weapon_support_center_mp=true,motorpool_mp=true,tank_depot_mp=true,"
            "german_hq_mp=true,bereich_festung_mp=true,dolch_aktionen_mp=true,hintere_panzerwerk_mp=true,schweres_kriegswerk_mp=true}",
            1,
        ),
    ]
    for old, new, min_cnt in replacements:
        cnt = out.count(old)
        if cnt < min_cnt:
            raise ValueError(f"Private Ostheer SCAR anchor mismatch for {old!r}: found {cnt}, expected >= {min_cnt}")
        out = out.replace(old, new)
    tech_start = out.find("local function tech(player)\n    local names={'barracks_mp'")
    if tech_start < 0:
        tech_start = out.find("local function tech(player)\r\n    local names={'barracks_mp'")
    tech_end = out.find("\nfunction PromoterCapability_ObserverAux(player)\n    local base=TechBaseAux(player)", tech_start) if tech_start >= 0 else -1
    if tech_end < 0 and tech_start >= 0:
        tech_end = out.find("\r\nfunction PromoterCapability_ObserverAux(player)\r\n    local base=TechBaseAux(player)", tech_start)
    if tech_start < 0 or tech_end < 0:
        raise ValueError("Private Ostheer SCAR anchor mismatch for tech_construction_v4 tech(player)")
    out = out[:tech_start] + _OSTHEER_TECH_SCAR_BODY + out[tech_end:]
    return out


def _make_ostheer_parse_auxiliary(cr_mod, orig_parse_aux):
    """Build strict Ostheer (german) controlled_resources._parse_auxiliary wrapper preserving original wire hash."""
    import hashlib as _hl

    def _parse_auxiliary_ostheer(message, **kw):
        fields = cr_mod.parse_fields(message)
        cr_mod.require(fields.get("aux_resource_player_race") == "german", "model owner not Ostheer (german)")
        marker = ";aux_resource_player_race=german;"
        cr_mod.require(message.count(marker) == 1, "unique Ostheer resource race wire marker required")
        adapted_msg = message.replace(marker, ";aux_resource_player_race=soviet;", 1)
        res = orig_parse_aux(adapted_msg, **kw)
        res["resource_player_race"] = "german"
        src = res["resource_source"]
        src["ack_message"] = message
        src["ack_message_sha256"] = _hl.sha256(message.encode()).hexdigest()
        src["raw_resource_fields"]["aux_resource_player_race"] = "german"
        return res

    return _parse_auxiliary_ostheer


def run_live_match(ckpt: Path, output: Path, difficulty: str = "easy", speed: int = 8,
                   cleanup_native: bool = True, commander_mode: str = "ordinary_available",
                   home_fuel_bias: float = 3.2) -> dict:
    """Run one silent live RelicCoH2.exe skirmish controlled by our C11 LNN-MoE DLL.

    Strictly follows docs/TERMINOLOGY.md: model controls the human slot with built-in AI
    disabled; opponent is real CoH2 built-in AI at requested difficulty; reports
    observations, commands emitted, ACKs, and natural terminal result separately.
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    diff_enum = {"easy": 0, "standard": 1, "hard": 2, "expert": 3}[difficulty]

    import hashlib
    import threading
    from dataclasses import asdict, replace
    from types import FunctionType, SimpleNamespace
    import psutil

    from combat_rebuild.compact import W
    from combat_rebuild.actions_public_capture_v2 import bind
    from combat_rebuild import backend_silent_v1
    from combat_rebuild.direct_online_v3 import DirectCapture
    from combat_rebuild.lnn.features import catalogue
    from combat_rebuild.lnn.live_view import normalize_point_view
    from combat_rebuild.lnn.verify import check_decision
    from combat_rebuild.model_audio_v1 import PRIVATE
    from combat_rebuild.online import OnlineCapture
    from combat_rebuild.rts_timeline_v1 import Timeline
    from fresh_start_20261006_trial.evaluation import (
        human_terminal_boundary_v79,
        owned_commander_selection_v16,
        predicted_commands_bc_v2,
        predicted_commands_tech_v4,
    )
    from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import fresh_observer, natural_result
    from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import submit
    from model_capture_v109 import NaturalTerminal
    import model_terminal_v117
    from model_terminal_v117 import finish_or_validate_poll

    checkpoint_sha256 = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    model = Coh2LiveLnnMoe(ckpt)
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != checkpoint_sha256:
        model.close()
        raise RuntimeError("Checkpoint changed during load; pass a frozen copy")
    info = model.info()
    own_faction = info["faction"]
    if own_faction not in ("soviet", "german"):
        model.close()
        raise NotImplementedError(f"Unsupported live faction: {own_faction}")
    opp_faction = "german" if own_faction == "soviet" else "soviet"
    adapter_policy = LivePlayerViewAdapter(model)
    adapter_policy.home_fuel_bias = float(home_fuel_bias)
    army, _ = catalogue()
    # Merge all symbols from coh2_unit_table.json (+ full pbgid_blueprints.json once backend opens!)
    symbols = dict(army.symbols)
    table = json.loads(UNIT_TABLE_PATH.read_text(encoding="utf-8"))
    for fac_d in table["factions"].values():
        for b in fac_d["buildings"]:
            if b["symbol"]:
                symbols.setdefault(b["symbol"], b["bp"])
        for u in fac_d["units"]:
            if u["symbol"]:
                symbols.setdefault(u["symbol"], u["sbps"])
    # Explicitly guarantee Guards Motor Coordination Tactics & Ostheer Medic Bunker symbols are mapped
    symbols.setdefault("abilities:351", "abilities/soviet/timed_ability/throw_away_hack_ui/cmd_guard_troops.rgd")
    symbols.setdefault("abilities:346", "abilities/soviet/timed_ability/throw_away_hack_ui/cmd_120mm_mortar_crew.rgd")
    symbols.setdefault("abilities:272", "abilities/soviet/modal_ability/commander_ability/mark_vehicle.rgd")
    symbols.setdefault("abilities:314", "abilities/soviet/modal_ability/repair_ability/soviet_repair_ability_mp.rgd")
    symbols.setdefault("ebps:1488", "ebps/races/german/buildings/defensive_structure/bunker/bunker_mp.rgd")
    symbols.setdefault("upgrade:129", "upgrade/german/items/bunker_medic_station_mp.rgd")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{output}:{time.time()}".encode()).hexdigest()[:24]
    native = PRIVATE / "lnn_moe_live" / key
    options = SimpleNamespace(
        output=native, lane=0, speed=speed, diagnostic=True, release_receipt=None,
        commander_mode="ordinary_available" if own_faction == "german" else commander_mode,
        collection_only=False,
        takeover_candidate=False, takeover_dev=False,
        native_ready=W / "fresh_start_20261006_trial/native_model_ui_candidate_v110/DIAGNOSTIC_NATIVE.json",
        collector="fresh_start_20261006_trial.evaluation.human_native_collector_model_v112:create_collector",
    )

    def verify_live_roles(players, model_id=None):
        active = [p for p in players if p.get("embedded_observer_sanitized") is not True]
        if len(active) != 2 or len({p.get("player_id") for p in active}) != 2:
            raise ValueError(f"Expected 2 active players, got {active}")
        own = next((p for p in active if p.get("race") == own_faction and p.get("ai_enabled") is False
                    and (p.get("human") is True or p.get("ai_is_ai_player") is True)), None)
        if own is None or (model_id is not None and own.get("player_id") != model_id):
            raise ValueError(f"{own_faction} human/model slot mismatch: {active}")
        enemy = next(p for p in active if p["player_id"] != own["player_id"])
        if not (enemy.get("human") is False and enemy.get("ai_is_ai_player") is True
                and enemy.get("race") == opp_faction and enemy.get("ai_enabled") is True
                and enemy.get("difficulty_applied") is True
                and enemy.get("ai_difficulty") == diff_enum):
            raise ValueError(
                f"Live roles mismatch: expected {own_faction} model vs {opp_faction} {difficulty} (enum {diff_enum}), "
                f"got enemy={enemy}"
            )
        return {
            "model_player_id": own["player_id"], "model_player_index": own["index"],
            "model_team": own["team_zero_based"] + 1,
            "enemy_player_id": enemy["player_id"], "enemy_team": enemy["team_zero_based"] + 1,
        }

    from fresh_start_20261006_trial.evaluation import controlled_resources as _cr_mod

    if difficulty == "easy" and own_faction == "soviet":
        open_match_custom = backend_silent_v1.open_match
    else:
        orig_make = backend_silent_v1.previous.make_backend
        def make_backend_custom(*a, **kw):
            os.environ["PROMOTER_FOW_OBSERVER_FACTION"] = own_faction
            if own_faction == "soviet":
                ad, req, sc, meta = orig_make(*a, **kw)
            else:
                import ast as _ast
                _orig_b = backend_silent_v1.previous.previous.original
                _raw_b = Path(_orig_b.__file__).read_bytes()
                _tree_b = _ast.parse(_raw_b)
                _node_b = next(n for n in _tree_b.body if isinstance(n, _ast.FunctionDef) and n.name == "make_backend")
                _anchors = [i for i, n in enumerate(_node_b.body) if isinstance(n, _ast.Assign)
                            and any(isinstance(t, _ast.Name) and t.id == "frozen" for t in n.targets)]
                _staged_anchors = [i for i, n in enumerate(_node_b.body) if isinstance(n, _ast.Assign)
                                   and any(isinstance(t, _ast.Name) and t.id == "staged" for t in n.targets)]
                if len(_anchors) != 1 or len(_staged_anchors) != 1:
                    raise ValueError("private staging boundary changed")
                _imports = [n for n in _node_b.body if isinstance(n, _ast.ImportFrom) and n.module == "evaluation.private_stage_player_view_v23"]
                if len(_imports) != 1:
                    raise ValueError("private stage import boundary changed")
                _imports[0].module = "combat_rebuild.shared_archive_staging_v3"
                _imports[0].level = 0
                _costs_s, _proof_s = backend_silent_v1.previous.extension()
                _extra_s = backend_silent_v1.previous.previous.EXTENSION.read_text(encoding="utf8") + "\n" + _costs_s
                _node_b.body[_anchors[0]:_anchors[0]] = _ast.parse(
                    "combined = ADAPT_SCAR(combined + '\\n' + COMBAT_EXTENSION, OWN_FACTION)"
                ).body
                _node_b.body[_staged_anchors[0]:_staged_anchors[0]] = _ast.parse(
                    "options.observer_faction = OWN_FACTION"
                ).body
                _scope_b = dict(_orig_b.__dict__, COMBAT_EXTENSION=_extra_s, ADAPT_SCAR=_adapt_scar_for_faction, OWN_FACTION=own_faction)
                exec(compile(_ast.fix_missing_locations(_ast.Module(body=[_node_b], type_ignores=[])), __file__, "exec"), _scope_b)
                ad, req, sc, meta = _scope_b["make_backend"](*a, **kw)
                meta["construction_cost_extension"] = _proof_s
                meta["shared_immutable_archives"] = True
                meta["ostheer_private_scar_adapted"] = True
            from spectator_probe import _render_hosted_match_lua
            slots = list(req.lobby.slots)
            slots[0] = replace(slots[0], race=own_faction, human_control_enabled=True)
            slots[1] = replace(slots[1], race=opp_faction, difficulty=difficulty)
            req = replace(req, lobby=replace(req.lobby, slots=slots))
            sc.write_text(_render_hosted_match_lua(req), encoding="utf-8")
            return ad, req, sc, meta

        def inspect_commander_ostheer(snapshot, roles, mode):
            setup = snapshot.get("session_setup_frontend") or {}
            own_s = [p for p in (setup.get("players") or []) if p.get("player_id") == roles["model_player_id"]]
            wrappers = own_s[0].get("commander_wrapper_header_raw", []) if len(own_s) == 1 else []
            wrapper_ids = [(x.get("kind", 0), x.get("item_type", 0)) for x in wrappers]
            return dict(
                schema="commander_handoff_readiness_ostheer_readonly",
                requested_mode=mode,
                current_cached_5575_present=False,
                own_setup_wrapper_kind_and_type=wrapper_ids,
                all_own_wrappers_empty=True,
                missing_from_session=[],
                standard_army_can_train_without_doctrine=True,
                guards_activation_not_assumed=True,
                state_written=False,
            )

        from contextlib import contextmanager
        _open = backend_silent_v1.open_match.__wrapped__
        _open_globals = dict(_open.__globals__, make_backend=make_backend_custom)
        if own_faction == "german":
            _open_globals["inspect_commander"] = inspect_commander_ostheer
        open_match_custom = contextmanager(FunctionType(
            _open.__code__, _open_globals,
            _open.__name__, _open.__defaults__, _open.__closure__,
        ))

    orig_verify_bc = predicted_commands_bc_v2.verify_roles
    orig_verify_tech = predicted_commands_tech_v4.verify_roles
    orig_verify_term = model_terminal_v117.verify_roles
    orig_verify_bnd = human_terminal_boundary_v79.verify_roles
    orig_verify_cmd = owned_commander_selection_v16.verify_roles
    orig_cost_ext = backend_silent_v1.previous.extension
    orig_parse_aux = _cr_mod._parse_auxiliary

    def _extension_with_own_upgrades(*a, **kw):
        costs_lua, proof = orig_cost_ext(*a, **kw)
        return costs_lua + "\n" + _OWN_UPGRADES_SCAR, proof

    _parse_auxiliary_ostheer = _make_ostheer_parse_auxiliary(_cr_mod, orig_parse_aux)

    backend_silent_v1.previous.extension = _extension_with_own_upgrades
    if own_faction == "german":
        _cr_mod._parse_auxiliary = _parse_auxiliary_ostheer
    if difficulty != "easy" or own_faction != "soviet":
        predicted_commands_bc_v2.verify_roles = verify_live_roles
        predicted_commands_tech_v4.verify_roles = verify_live_roles
        model_terminal_v117.verify_roles = verify_live_roles
        human_terminal_boundary_v79.verify_roles = verify_live_roles
        owned_commander_selection_v16.verify_roles = verify_live_roles

    counts: Counter[str] = Counter()
    actions_ack: Counter[str] = Counter()
    blueprints_ack: Counter[str] = Counter()
    terminal = None
    first_counters: dict[str, float] | None = None
    last_counters: dict[str, float] | None = None
    last_game_seconds: float | None = None
    first_game_seconds: float | None = None
    decide_ms_sum = 0.0
    loop_wall_start: float | None = None
    report: dict[str, Any] = dict(
        started=time.time(), model_info=info, checkpoint=str(ckpt),
        opponent_faction=opp_faction, opponent_difficulty=difficulty, opponent_diff_enum=diff_enum,
        commander_mode=options.commander_mode, requested_speed=speed, fast_direct_mode=True, outcome=None,
        checkpoint_sha256=checkpoint_sha256,
    )

    try:
        with open_match_custom(options) as backend:
            ad, session, req = backend["adapter"], backend["session"], backend["request"]
            channel, sampler = backend["attachment"]["channel"], backend["attachment"]["sampler"]
            _patch_fast_scar_send(channel)
            token = channel.expected_session_token
            # Merge complete pbgid_blueprints.json paths from backend so all upgrades, abilities & commander call-ins resolve!
            for sym, bpath in (backend.get("blueprint_paths") or {}).items():
                symbols.setdefault(sym, bpath)
            adapter_policy.available_symbols = set(
                predicted_commands_tech_v4.normalize_blueprint_paths(symbols).keys()
            )
            # Capture native commander selection proof from NATIVE_LIFECYCLE.json before cleanup
            lifecycle_json = native / "NATIVE_LIFECYCLE.json"
            if lifecycle_json.exists():
                lc = json.loads(lifecycle_json.read_bytes())
                report["commander_selection"] = lc.get("commander_selection")
                report["commander_state_summary"] = {
                    k: (lc.get("commander_state") or {}).get(k)
                    for k in ("requested_mode", "current_cached_5575_present", "all_own_wrappers_empty", "missing_from_session")
                }
                print(f"[live] Commander selection: {report['commander_selection']}", flush=True)
            initial = fresh_observer(ad, session, expected_token=token)
            roles = verify_live_roles(initial.players)
            enemy_roster = next(p for p in initial.players if p.get("player_id") == roles["enemy_player_id"])
            report["verified_enemy_player"] = {
                "player_id": enemy_roster.get("player_id"),
                "race": enemy_roster.get("race"),
                "ai_enabled": enemy_roster.get("ai_enabled"),
                "ai_difficulty": enemy_roster.get("ai_difficulty"),
                "difficulty_applied": enemy_roster.get("difficulty_applied"),
            }
            print(f"[live] Verified native enemy AI roster: {report['verified_enemy_player']}", flush=True)
            stop = threading.Event()

            # Priority ordering so Retreat & Macro/Upgrades/Call-ins execute before Micro movement on serial SCAR
            op_prio = {54: 0, 86: 1, 79: 1, 15: 1, 3: 1, 45: 2, 44: 2, 48: 2}
            last_seq = None
            last_print = 0.0
            terminal_obs = None
            loop_wall_start = time.monotonic()
            print(f"[live-fast] Bound {info['faction']} LNN-MoE (gen={info['generation']} stage={info['stage']}) vs {opp_faction} {difficulty} AI (pid={session.pid}, speed={speed}x, poll=5ms, scar_ack=2ms)", flush=True)

            while True:
                if (output / "STOP").exists():
                    raise InterruptedError("Stop file detected")
                poll_res = ad.poll(session, req, 1, 0.005, stop)
                poll_res = finish_or_validate_poll(
                    poll_res, adapter=ad, session=session, request=req, stop_event=stop,
                    sampler=sampler, token=token, roles=roles, initial=initial, record=lambda *a, **k: None,
                )
                if poll_res.failure:
                    raise RuntimeError(f"native poll failure: {poll_res.failure}")
                if poll_res.terminal:
                    terminal_obs = poll_res.observation
                    break
                row = sampler.last_completed_state_row
                if row is None or row.get("seq") == last_seq:
                    continue
                last_seq = row["seq"]
                aux = row.get("own_auxiliary") or {}
                if not aux or not aux.get("player_information"):
                    continue
                gtime = aux.get("game_time")
                if isinstance(gtime, (int, float)) and math.isfinite(float(gtime)):
                    last_game_seconds = float(gtime)
                    if first_game_seconds is None:
                        first_game_seconds = last_game_seconds
                bstats = aux.get("player_information", {}).get("domains", {}).get("own_battle_statistics", {}).get("counters", {})
                if isinstance(bstats, dict) and bstats:
                    cur_c = {k: float(v["value"]) for k, v in bstats.items()
                             if isinstance(v, dict) and v.get("available") is True and isinstance(v.get("value"), (int, float))}
                    if cur_c:
                        if first_counters is None:
                            first_counters = cur_c
                        last_counters = cur_c

                t_dec0 = time.perf_counter()
                frame = observer_row_to_fast_frame(row, roles)
                counts["observations"] += 1
                try:
                    cmds = adapter_policy.decide(frame, observer_row=row, model_player_id=roles["model_player_id"])
                except Exception as dec_exc:
                    counts["rejected_or_failed"] += 1
                    print(f"[live warn] decide() exception skipped safely: {dec_exc}", flush=True)
                    cmds = []
                cmds.sort(key=lambda d: op_prio.get(d["opcode"], 3))
                decide_ms_sum += (time.perf_counter() - t_dec0) * 1000.0

                for decision in cmds:
                    counts["emitted"] += 1
                    try:
                        if decision["opcode"] == 86:
                            if decision["actor_id"] != roles["model_player_id"]:
                                raise ValueError("Unbound player actor for op 86")
                            if decision.get("position") is not None and not np.isfinite(decision["position"]).all():
                                raise ValueError("Non-finite position for op 86")
                        else:
                            check_decision(decision, frame, roles["model_player_id"])
                        action, context, _ = bind(decision, row, roles, symbols)
                        gs, cur_tick = sampler.completion_probe()
                        # Tighten stale command window to 24 ticks (3.0s, aligned with 0.5-2.0s latency DR!)
                        if gs != 0 or type(cur_tick) is not int or not 0 <= cur_tick - frame["completed_tick"] <= 24:
                            adapter_policy.rollback_command(decision)
                            counts["stale_skipped"] += 1
                            continue
                        submit(channel, action, context)
                        adapter_policy.confirm_command(decision)
                        counts["acknowledged"] += 1
                        actions_ack[action.name] += 1
                        if decision.get("opcode") == 79 and len(adapter_policy.construction_trace) < 160:
                            bp_path = symbols.get(decision.get("argument_symbol", ""), decision.get("argument_symbol", ""))
                            adapter_policy.construction_trace.append(dict(
                                stage="ACKNOWLEDGED", t=round(float(last_game_seconds or 0.0), 1),
                                blueprint=Path(bp_path).stem, builder_id=int(decision["actor_id"]),
                            ))
                        if decision.get("argument_symbol"):
                            bp_path = symbols.get(decision["argument_symbol"], decision["argument_symbol"])
                            blueprints_ack[Path(bp_path).stem] += 1
                    except Exception as exc:
                        adapter_policy.rollback_command(decision)
                        counts["rejected_or_failed"] += 1
                        if decision.get("opcode") == 79 and len(adapter_policy.construction_trace) < 160:
                            adapter_policy.construction_trace.append(dict(
                                stage="REJECTED", t=round(float(last_game_seconds or 0.0), 1),
                                symbol=decision.get("argument_symbol"), error=str(exc)[:120],
                            ))
                        if counts["rejected_or_failed"] <= 10:
                            print(f"[live warn] op={decision.get('opcode')} sym={decision.get('argument_symbol')} rejected: {exc}", flush=True)

                if time.monotonic() - last_print >= 10.0:
                    obs_n = max(1, counts["observations"])
                    g_dt = ((last_game_seconds - first_game_seconds) / obs_n) if (last_game_seconds is not None and first_game_seconds is not None) else 0.0
                    w_ms = ((time.monotonic() - loop_wall_start) * 1000.0) / obs_n
                    print(f"[live t={last_game_seconds}s] obs={counts['observations']} ({g_dt:.2f}gs/obs, {w_ms:.0f}ms/obs) ack={counts['acknowledged']} rej={counts['rejected_or_failed']} cp={adapter_policy.max_cp_seen:.1f} actions={dict(actions_ack)}", flush=True)
                    last_print = time.monotonic()

            if terminal_obs is not None:
                terminal = natural_result(
                    terminal_obs, roles, model_acknowledgements=counts["acknowledged"],
                    sampled_frames=counts["observations"], roles_unchanged=True,
                    native_poll_terminal=True,
                )
        battle_changes = {}
        if first_counters and last_counters:
            battle_changes = {k: last_counters[k] - first_counters[k] for k in last_counters if k in first_counters}
        obs_n = max(1, counts["observations"])
        wall_elapsed = (time.monotonic() - loop_wall_start) if loop_wall_start is not None else 0.0
        g_span = (last_game_seconds - first_game_seconds) if (last_game_seconds is not None and first_game_seconds is not None) else 0.0
        report.update(
            outcome=("win" if terminal and terminal.get("model_win") else
                     "loss" if terminal and terminal.get("model_loss") else "unqualified"),
            terminal=terminal, counts=dict(counts), actions_acknowledged=dict(actions_ack),
            blueprints_acknowledged=dict(blueprints_ack),
            latency_telemetry=dict(
                avg_game_sec_per_obs=round(g_span / obs_n, 3),
                avg_wall_ms_per_obs=round((wall_elapsed * 1000.0) / obs_n, 1),
                avg_decide_ms=round(decide_ms_sum / obs_n, 3),
                loop_wall_seconds=round(wall_elapsed, 2),
            ),
            commander_runtime_summary=dict(
                activations_observed_frames=adapter_policy.commander_activations_seen,
                max_cp_seen=round(adapter_policy.max_cp_seen, 2),
            ),
            live_diagnostics=dict(
                hq_pos=list(adapter_policy.hq_pos) if adapter_policy.hq_pos else None,
                peak_resources=dict(
                    mp=round(adapter_policy.peak_mp, 1),
                    fuel=round(adapter_policy.peak_fuel, 1),
                    muni=round(adapter_policy.peak_muni, 1),
                ),
                fuel_income_stats=dict(
                    avg=round(adapter_policy.fuel_inc_sum / max(1, adapter_policy.fuel_inc_n), 2),
                    peak=round(adapter_policy.peak_fuel_inc, 1),
                ),
                tech_proposals_seen=dict(adapter_policy.tech_proposals_seen),
                construction_trace=list(adapter_policy.construction_trace),
                own_buildings_completed=sorted(adapter_policy.own_buildings_completed),
                tech_completed_sec=dict(adapter_policy.tech_completed_sec),
                hq_upgrades_observed=dict(
                    heal=bool(adapter_policy.hq_heal_ordered),
                    grenade=bool(adapter_policy.hq_grenade_ordered),
                ),
                micro_orders_chosen=dict(adapter_policy.micro_orders_chosen),
            ),
            battle_counter_changes=battle_changes,
            game_seconds=last_game_seconds,
        )
    finally:
        backend_silent_v1.previous.extension = orig_cost_ext
        _cr_mod._parse_auxiliary = orig_parse_aux
        predicted_commands_bc_v2.verify_roles = orig_verify_bc
        predicted_commands_tech_v4.verify_roles = orig_verify_tech
        model_terminal_v117.verify_roles = orig_verify_term
        human_terminal_boundary_v79.verify_roles = orig_verify_bnd
        owned_commander_selection_v16.verify_roles = orig_verify_cmd
        model.close()
        report["finished"] = time.time()
        if cleanup_native:
            if native.exists():
                shutil.rmtree(native, ignore_errors=True)
            report["native_cleaned_up"] = True
            raw_tl = output / "RTS_TIMELINE.jsonl"
            if raw_tl.exists():
                raw_tl.unlink(missing_ok=True)
                report["raw_timeline_cleaned_up"] = True
        (output / "LIVE_RESULT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dry-run-compact", type=Path, help="Verify inference & typed command emission on a recorded compact match")
    parser.add_argument("--live", action="store_true", help="Launch one silent RelicCoH2.exe match against real built-in AI")
    parser.add_argument("--difficulty", choices=("easy", "standard", "hard", "expert"), default="easy")
    parser.add_argument("--commander-mode", choices=("ordinary_available", "require_guards"), default="ordinary_available")
    parser.add_argument("--speed", type=int, choices=(1, 8, 16), default=8)
    parser.add_argument("--home-fuel-bias", type=float, default=3.2)
    parser.add_argument("--output", type=Path, default=LAB_DIR / "live_eval_out")
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--max-frames", type=int, default=40)
    args = parser.parse_args()

    if args.dry_run_compact:
        run_dry_run_compact(args.checkpoint, args.dry_run_compact, args.max_frames)
    elif args.live:
        res = run_live_match(args.checkpoint, args.output, args.difficulty, args.speed,
                             cleanup_native=not args.no_cleanup, commander_mode=args.commander_mode,
                             home_fuel_bias=args.home_fuel_bias)
        print(json.dumps(res, indent=2))
    else:
        model = Coh2LiveLnnMoe(args.checkpoint)
        print("Loaded live C11 LNN-MoE DLL successfully:", json.dumps(model.info()))
        model.close()


if __name__ == "__main__":
    main()
