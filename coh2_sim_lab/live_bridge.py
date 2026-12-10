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
MIC_IN = 36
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
        self.build_lock_until: dict[int, int] = {}
        self.build_lock_tier: dict[int, int] = {}
        self.last_cover_move_tick: dict[int, int] = {}
        self.last_reinforce_tick: dict[int, int] = {}
        self.last_callin_tick: dict[int, int] = {}
        self.last_abil_tick: dict[int, int] = {}
        self.pending_prod: list[tuple[int, int, int]] = []  # (expire_tick, producer_id, role)
        self.saving_big_mp = False
        self.hq_heal_ordered = False
        self.hq_grenade_ordered = False
        self.upgraded_squads: set[int] = set()
        self.eng_upgraded_count = 0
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
        self.own_buildings_completed: set[str] = set()
        self.tech_completed_sec: dict[str, float] = {}
        self.micro_orders_chosen: Counter[str] = Counter()
        self._micro_rr_cursor = 0
        self._static_map = self._load_static_map(LAB_DIR / "maps" / "across_the_rhine_2v2.coh2map")

    @staticmethod
    def _load_static_map(map_path: Path) -> dict[str, Any] | None:
        """Load public static terrain cover grid & supply graph (100% FOW-clean authored map knowledge)."""
        if not map_path.exists():
            return None
        try:
            lines = map_path.read_text(encoding="utf-8").splitlines()
            min_x = min_z = -256.0
            gw = gh = 0
            cx = cz = 4.0
            pts: list[tuple[float, float]] = []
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
                if parts[0] == "BOUNDS":
                    min_x, min_z = float(parts[3]), float(parts[4])
                elif parts[0] == "GRID":
                    gw, gh, cx, cz = int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4])
                elif parts[0] == "HQ":
                    hqs.append((float(parts[2]), float(parts[3]), int(parts[4])))
                elif parts[0] == "PT":
                    pts.append((float(parts[3]), float(parts[4])))
                elif parts[0] == "EDGE":
                    edges.append((int(parts[1]), int(parts[2])))
                elif parts[0] == "TERRAIN":
                    in_ter = True
            if gw > 0 and gh > 0 and len(grid) >= gh:
                return dict(min_x=min_x, min_z=min_z, gw=gw, gh=gh, cx=cx, cz=cz, hqs=hqs, pts=pts, edges=edges, grid=grid)
        except Exception:
            pass
        return None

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

    @staticmethod
    def _stem(bp: str | None) -> str:
        if not bp:
            return ""
        s = bp.replace("\\", "/").split("/")[-1].lower()
        return s[:-4] if s.endswith(".rgd") else s

    def _classify_unit(self, bp: str | None, own: bool) -> dict | None:
        stem = self._stem(bp)
        if not stem:
            return None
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
        """Consume one admitted CoH2 player-view frame -> emit list of typed CoH2 decisions."""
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
        bldg_prog_by_stem: dict[str, float] = {}
        for tb in (tech_dom.get("buildings") or []):
            p = float(tb.get("progress") or 0.0)
            if tb.get("id") is not None:
                bldg_prog_by_id[int(tb["id"])] = p
            st = self._stem(tb.get("blueprint"))
            if st:
                bldg_prog_by_stem[st] = max(bldg_prog_by_stem.get(st, 0.0), p)
        queue_size_by_id: dict[int, int] = {}
        total_q_size = 0
        for pq in (prod_dom.get("queues") or []):
            p = float(pq.get("building_progress") or 0.0)
            qs = int(pq.get("queue_size") or 0)
            total_q_size += max(0, qs)
            if pq.get("actor_id") is not None:
                aid = int(pq["actor_id"])
                bldg_prog_by_id[aid] = max(bldg_prog_by_id.get(aid, 0.0), p)
                queue_size_by_id[aid] = max(queue_size_by_id.get(aid, 0), qs)
            st = self._stem(pq.get("producer_blueprint"))
            if st:
                bldg_prog_by_stem[st] = max(bldg_prog_by_stem.get(st, 0.0), p)

        own_squads, own_bldgs_any, own_bldgs, enemy_squads, points = [], {}, {}, [], []
        for c in cands:
            subj = c["subject"]
            kind = c["kind"]
            rel = c["known_relation"]
            pos = c.get("position")
            bp = (static_bp.get(subj, {}) or {}).get("canonical_blueprint") or c.get("blueprint")
            stem = self._stem(bp)
            if kind == "point" and pos is not None:
                pt_kind = facts.get(("objectives_supply", subj, "kind"), "territory")
                if pt_kind == "starting_territory":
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
                tier = self.own_bldg_by_stem.get(stem)
                if tier is not None:
                    prog = 1.0 if tier == 0 else bldg_prog_by_id.get(int(c["runtime_id"]), bldg_prog_by_stem.get(stem, 1.0))
                    rec_b = dict(id=c["runtime_id"], x=float(pos[0]), z=float(pos[1]), bp=bp, progress=prog)
                    own_bldgs_any[tier] = rec_b
                    if prog >= 0.99:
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
                hp_frac = gnum("unit_health", subj, "health_fraction", 1.0)
                sp = self._classify_unit(bp, rel == "own")
                members = gnum("unit_members", subj, "remaining_models", float(sp["n_models"]))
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
                    bp=bp, stem=stem, hp_frac=hp_frac, members=members, vet=vet,
                    supp=supp, cover=cover_val, retreating=retreating,
                    moving=moving, attacking=attacking, under_attack=under_attack,
                    heading_rad=heading_rad, spec=sp,
                )
                if rel == "own":
                    own_squads.append(rec)
                elif rel == "visible_foreign":
                    enemy_squads.append(rec)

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

        # Compute HQ reinforce/heal hold EVERY frame so depleted squads never get ordered back out with 1-2 models!
        # Match coh2_sim_core.h: when saving_big_mp is active for fuel-ready T2-T4/Tanks, only hold <50% squads!
        hold_frac = 0.50 if self.saving_big_mp else 0.75
        at_hq_hold_ids: set[int] = set()
        for sq in own_squads:
            sp = sq["spec"]
            if sp["is_vehicle"] or sq["retreating"]:
                continue
            if math.hypot(sq["x"] - hqx, sq["z"] - hqz) < 48.0:
                max_m = max(1.0, float(sp["n_models"]))
                if (mp >= 45.0 and sq["members"] < max_m * hold_frac) or (self.hq_heal_ordered and sq["hp_frac"] < 0.65):
                    at_hq_hold_ids.add(sq["id"])

        def sym_ok(sym: str) -> bool:
            return self.available_symbols is None or sym in self.available_symbols

        def sq_power(rec: dict) -> float:
            if rec["retreating"]:
                return 0.0
            sp0 = rec["spec"]
            frac = rec["hp_frac"] if sp0["is_vehicle"] else (rec["members"] / max(1.0, float(sp0["n_models"])))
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
                xm[16 + tier] = 1.0 if tier in own_bldgs else (0.5 if tier in own_bldgs_any else 0.0)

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
            xm[32] = min(1.5, total_q_size / 5.0)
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
            xm[50] = 1.0 if (cmd_active and cp_val >= 8.0 and muni >= 60.0) else 0.0
            seen_armor = float(self.seen_enemy_roles[5] + self.seen_enemy_roles[6] + self.seen_enemy_roles[7] + self.seen_enemy_roles[8])
            xm[51] = min(2.0, seen_armor / 3.0)

            out_m = self.model.macro(xm, dt_m)
            self.ctx = np.tanh(out_m[25:30])

            # Authentic Soviet HQ & Squad Upgrades driven by trained out_m[21] (matches coh2_sim_core.h!)
            if observer_row is not None and self.faction == "soviet" and float(out_m[21]) > 0.20:
                if (0 in own_bldgs and not self.hq_heal_ordered and game_sec > 90.0
                        and mp >= 200.0 and sym_ok("upgrade:407")):
                    self.hq_heal_ordered = True
                    decisions.append(dict(
                        opcode=15, actor_id=int(own_bldgs[0]["id"]), target_kind="none",
                        argument_symbol="upgrade:407", target_id=None, position=None, queued=False,
                    ))
                elif (0 in own_bldgs and not self.hq_grenade_ordered and game_sec > 150.0
                      and mp >= 150.0 and fuel >= 15.0 and sym_ok("upgrade:2031776")):
                    self.hq_grenade_ordered = True
                    decisions.append(dict(
                        opcode=15, actor_id=int(own_bldgs[0]["id"]), target_kind="none",
                        argument_symbol="upgrade:2031776", target_id=None, position=None, queued=False,
                    ))
                elif (muni >= 60.0 and sym_ok("upgrade:385")
                      and self.eng_upgraded_count < 2
                      and (self.eng_upgraded_count < 1 or muni >= 85.0)):
                    for sq in own_squads:
                        if sq["spec"]["role"] == 0 and not sq["retreating"] and sq["id"] not in self.upgraded_squads:
                            self.upgraded_squads.add(sq["id"])
                            self.eng_upgraded_count += 1
                            decisions.append(dict(
                                opcode=45, actor_id=sq["id"], target_kind="none",
                                argument_symbol="upgrade:385", target_id=None, position=None, queued=False,
                            ))
                            break
                elif 4 in own_bldgs and muni >= 50.0 and sym_ok("upgrade:187724"):
                    for sq in own_squads:
                        if sq["spec"]["role"] == 1 and not sq["retreating"] and sq["id"] not in self.upgraded_squads:
                            self.upgraded_squads.add(sq["id"])
                            decisions.append(dict(
                                opcode=45, actor_id=sq["id"], target_kind="none",
                                argument_symbol="upgrade:187724", target_id=None, position=None, queued=False,
                            ))
                            break

            # Choose highest-scoring legal tech building OR unit production / Commander Call-in!
            # (Matches v3 simulator + exact tech_construction_v4.scar & production_recovery_v1.scar thresholds!)
            best_sc = -1e9
            best_cmd = None
            best_affordable = False
            best_is_big = False
            save_fuel = (float(out_m[20]) > 0.55) and (fuel < 150.0) and (mp < 480.0)
            tech_shift = 3.0 * math.tanh(float(out_m[23]))
            armor_shift = (2.5 * math.tanh(float(out_m[24]))) if seen_armor > 0.1 else 0.0
            # Release engineer build locks early once target tech building completes!
            for sid_lk, lk_tier in list(self.build_lock_tier.items()):
                if lk_tier in own_bldgs or self.build_lock_until.get(sid_lk, -1) <= tick:
                    self.build_lock_until.pop(sid_lk, None)
                    self.build_lock_tier.pop(sid_lk, None)

            sq_pos_by_id = {sq["id"]: (sq["x"], sq["z"]) for sq in own_squads}
            tech_proposals = list(tech_dom.get("proposals", [])) if tech_dom else []
            # Pick the legal tech proposal whose engineer is CLOSEST TO HQ (prevents 400s walk+build stalls!)
            prop_by_stem: dict[str, dict[str, Any]] = {}
            for p in tech_proposals:
                if p.get("legal") is not True:
                    continue
                pstem = self._stem(p.get("blueprint"))
                aid = int(p.get("actor_id", -1))
                ex_p = prop_by_stem.get(pstem)
                if ex_p is None:
                    prop_by_stem[pstem] = p
                else:
                    ex_pos = sq_pos_by_id.get(int(ex_p.get("actor_id", -1)), (hqx + 999.0, hqz + 999.0))
                    nw_pos = sq_pos_by_id.get(aid, (hqx + 999.0, hqz + 999.0))
                    if math.hypot(nw_pos[0] - hqx, nw_pos[1] - hqz) < math.hypot(ex_pos[0] - hqx, ex_pos[1] - hqz):
                        prop_by_stem[pstem] = p
            for pstem in prop_by_stem:
                self.tech_proposals_seen[pstem] += 1
            # Exact tech_construction_v4.scar Soviet proposal thresholds (T2=160/15, T3=200/75, T4=280/100)
            scar_sov_costs = {2: (160.0, 15.0), 3: (200.0, 75.0), 4: (280.0, 100.0)}

            engs = sorted(
                [sq for sq in own_squads
                 if sq["spec"]["role"] == 0 and not sq["retreating"]
                 and sq["id"] not in busy_builders and self.build_lock_until.get(sq["id"], -1) <= tick],
                key=lambda s: math.hypot(s["x"] - hqx, s["z"] - hqz),
            )
            for b in self.fac_data["buildings"]:
                tier = b["tier"]
                if tier == 0 or tier in own_bldgs_any or not b["symbol"] or not engs:
                    continue
                if observer_row is not None and self.faction == "soviet" and tier == 1:
                    continue  # tech_construction_v4.scar proposes Soviet T2 -> T3 -> T4 directly
                if tick - self.last_build_tick.get(tier, -9999) < 360:  # 45s cooldown while engineer builds
                    continue
                if self.faction == "german" and tier > 1 and (tier - 1) not in own_bldgs:
                    continue
                if self.faction == "soviet" and tier == 3 and (1 not in own_bldgs and 2 not in own_bldgs):
                    continue
                if self.faction == "soviet" and tier == 4 and (3 not in own_bldgs if observer_row is not None else (1 not in own_bldgs and 2 not in own_bldgs)):
                    continue
                if observer_row is not None and self.faction == "soviet" and tier in scar_sov_costs:
                    need_mp, need_fuel = scar_sov_costs[tier]
                else:
                    need_mp = b["mp"] + b["phase_mp"]
                    need_fuel = b["fuel"] + b["phase_fuel"]
                bstem = self._stem(b["bp"])
                prop = prop_by_stem.get(bstem)
                afford = (mp >= need_mp and fuel >= need_fuel) and (prop is not None or observer_row is None)
                saveable = (not afford and fuel >= need_fuel * 0.65 and mp < 560.0 and need_mp <= 520.0)
                if afford or saveable:
                    sc = float(out_m[tier - 1]) + 0.4 + tech_shift + (0.8 if fuel >= need_fuel * 1.15 else 0.0)
                    if afford:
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

            for uid, u in enumerate(self.fac_data["units"]):
                req = u["req_bldg"]
                is_callin = bool(u.get("is_callin", 0))
                req_cp = float(u.get("req_cp", 0))
                if not is_callin and (req not in own_bldgs or not u["symbol"]):
                    continue
                if save_fuel and u["fuel"] > 0.0 and req < 3 and not is_callin:
                    continue
                if self.faction == "soviet" and uid == 9 and 4 not in own_bldgs:
                    continue  # NEVER burn 75 T3 fuel on SU-76 before T4 Tank Depot -> T-34/76 & T-34/85!
                if self.faction == "soviet" and uid == 8 and 4 in own_bldgs:
                    continue  # Once T4 Tank Depot is up, build T-34/76 & T-34/85 instead of T-70!
                if self.faction == "german" and uid == 7 and 3 in own_bldgs:
                    continue  # Once T3 is up, build Panzer IV / StuG / Ostwind instead of 222!
                if u["role"] == 0 and role_cnt[0] >= 2:
                    continue
                if u["role"] == 1 and role_cnt[1] >= 5:
                    continue
                if u["role"] == 2 and role_cnt[2] >= 2:
                    continue
                if u["role"] == 3 and role_cnt[3] >= 2:
                    continue
                if u["role"] == 4 and role_cnt[4] >= 2:
                    continue
                if u["role"] == 5 and role_cnt[5] >= 2:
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
                    afford = (mp >= u["mp"] and fuel >= u["fuel"] and muni >= u["muni"])
                    if afford:
                        sc = float(out_m[4 + uid])
                        if sc > best_sc:
                            best_sc = sc
                            best_affordable = True
                            best_is_big = (u["fuel"] >= 70.0)
                            cpos = cc["position"]
                            best_cmd = ("callin", uid, dict(
                                opcode=86, actor_id=int(model_player_id), target_kind="position",
                                argument_symbol=str(cc["ability_symbol"]), target_id=None,
                                position=[float(cpos[0]), 0.0, float(cpos[1])], queued=False,
                            ))
                    continue

                # Doctrinal T-34/85 (sbps:186 at Tank Depot) requires active Guards Motor unlock on live!
                if observer_row is not None and u["symbol"] == "sbps:186":
                    if not (cmd_active and commander_dom.get("t34_85_unlocked") is True):
                        continue

                prod_id = int(own_bldgs[req]["id"])
                if total_q_size >= 5 or queue_size_by_id.get(prod_id, 0) >= 2:
                    continue

                afford = (mp >= u["mp"] and fuel >= u["fuel"] and muni >= u["muni"])
                saveable = (not afford and fuel >= u["fuel"] and muni >= u["muni"] and mp < 660.0 and u["mp"] <= 650.0)
                if afford or saveable:
                    sc = float(out_m[4 + uid])
                    if u["role"] in (4, 6, 7, 8) and not (self.faction == "soviet" and uid == 9):
                        sc += armor_shift
                    # 1:1 with coh2_sim_core.h: favor versatile turreted medium/heavy tanks over micro-heavy SU-76!
                    if self.faction == "soviet":
                        if uid == 9:
                            sc -= 2.0
                        elif uid == 10:
                            sc += 1.2
                        elif uid == 14:
                            sc += 1.5
                    else:
                        if uid == 9:
                            sc += 0.9
                        elif uid == 11:
                            sc += 1.1
                        elif uid == 13:
                            sc += 1.0
                        elif uid == 14:
                            sc += 1.2
                    if sc > best_sc:
                        best_sc = sc
                        best_affordable = afford
                        best_is_big = (u["fuel"] >= 70.0)
                        best_cmd = ("produce", uid, dict(
                            opcode=3, actor_id=prod_id, target_kind="none",
                            argument_symbol=u["symbol"], target_id=None, position=None, queued=False,
                        )) if afford else None
            if best_affordable and best_cmd is not None:
                kind_tag, tag_id, cmd_dict = best_cmd
                if kind_tag == "build":
                    self.last_build_tick[tag_id] = tick
                    self.build_lock_until[int(cmd_dict["actor_id"])] = tick + 960  # 120s lock (auto-releases on completion!)
                    self.build_lock_tier[int(cmd_dict["actor_id"])] = tag_id
                elif kind_tag == "callin":
                    self.last_callin_tick[tag_id] = tick
                elif kind_tag == "produce":
                    u_spec = self.fac_data["units"][tag_id]
                    b_ticks = int(max(12.0, float(u_spec.get("build_sec", 25.0))) * 8.0)
                    self.pending_prod.append((tick + b_ticks, int(cmd_dict["actor_id"]), int(u_spec["role"])))
                decisions.append(cmd_dict)

            self.saving_big_mp = (not best_affordable) and best_is_big

            # Emit Reinforce AFTER affordable primary build/produce (1:1 with coh2_sim_core.h!):
            # When saving_big_mp is active, still reinforce critically depleted squads (<50%) while skipping top-offs!
            if out_m[19] > -0.25 and mp >= 45.0:
                reinf_sent = 0
                for sq in own_squads:
                    sp = sq["spec"]
                    max_m = max(1.0, float(sp["n_models"]))
                    missing_model = sq["members"] < max_m - 0.1
                    if self.saving_big_mp and sq["members"] >= max_m * 0.50:
                        continue
                    if (not sp["is_vehicle"] and not sq["retreating"] and missing_model
                            and math.hypot(sq["x"] - hqx, sq["z"] - hqz) < 48.0):
                        if reinf_sent < 3 and tick - self.last_reinforce_tick.get(sq["id"], -999) >= 48:
                            self.last_reinforce_tick[sq["id"]] = tick
                            decisions.append(dict(
                                opcode=44, actor_id=sq["id"], target_kind="none",
                                argument_symbol=None, target_id=None, position=None,
                                queued=False, count=1,
                            ))
                            reinf_sent += 1

        # --- 2. Micro Squad LNN-MoE (rate-limited per squad, up to 3 orders/tick) ---
        ax_dx, ax_dz = ehqx - hqx, ehqz - hqz
        ax_len = math.hypot(ax_dx, ax_dz) + 1e-4
        ax_ux, ax_uz = ax_dx / ax_len, ax_dz / ax_len
        vp_own_m = sum(1 for p in points if p["kind"] == "victory" and p["owner"] == "own_team")
        vp_en_m = sum(1 for p in points if p["kind"] == "victory" and p["owner"] == "opposing_team")
        vp_unowned_m = sum(1 for p in points if p["kind"] == "victory" and p["owner"] != "own_team")
        non_vp_unowned_m = sum(1 for p in points if p["kind"] != "victory" and p["owner"] != "own_team")
        pt_kind_by_id = {p["id"]: p["kind"] for p in points}
        vp_bal_m = (vp_own_m - vp_en_m) / 3.0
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
            ordered_sq.sort(key=lambda r: (0 if (r["hp_frac"] < 0.45 or r["supp"] >= 0.70) else 1))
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
                sq["members"] <= 1.1 or (sp["n_models"] >= 5 and sq["members"] <= 2.1 and sq["hp_frac"] < 0.38)
                or (sq["supp"] >= 0.70 and sq["members"] <= 2.1)
            )
            if (not crit_low) and tick - self.last_order_tick.get(sq["id"], -999) < 8:  # >= 1.0s per squad
                continue
            near_e, near_ed = None, 1e9
            near_veh_e, near_veh_ed = None, 1e9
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
            xs[6] = 1.0 if (sp.get("abil", 0) != 0 and muni >= 25.0) else 0.0
            xs[7] = float(sp["is_vehicle"])
            xs[8] = float(sp["is_team_weapon"])
            rx, rz = sq["x"] - hqx, sq["z"] - hqz
            xs[9] = max(-1.0, min(1.0, (rx * ax_ux + rz * ax_uz) / ax_len * 2.0 - 1.0))
            xs[10] = max(-1.0, min(1.0, (-rx * ax_uz + rz * ax_ux) / (ax_len * 0.5)))
            xs[11] = min(2.0, math.hypot(rx, rz) / 250.0)
            xs[12] = 1.0 if math.hypot(sq["x"] - ehqx, sq["z"] - ehqz) < 75.0 else 0.0
            xs[13] = vp_bal_m  # direct VP-balance sensor (-1..+1), 1:1 with coh2_sim_core.h!
            if near_e is not None:
                ang = math.atan2(near_e["z"] - sq["z"], near_e["x"] - sq["x"])
                xs[14] = 1.0
                xs[15] = min(2.0, near_ed / 80.0)
                xs[16], xs[17] = math.cos(ang), math.sin(ang)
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
            allies_vp = sum(1 for sid, om in self.last_order_mode.items() if sid != sq["id"] and sid in cap_sq_ids and om == ORD_CAP_VP)
            allies_fuel = sum(1 for sid, om in self.last_order_mode.items() if sid != sq["id"] and sid in cap_sq_ids and om in (ORD_CAP_FUEL, ORD_CAP_TERRITORY, ORD_CAP_CUTOFF))
            xs[29] = max(-1.0, min(1.0, (allies_vp - allies_fuel) / 3.0))
            xs[30] = min(1.5, near_dmg_veh_d / 100.0)
            xs[31:36] = self.ctx

            out_s = self.model.micro(sq["id"], xs, dt_sec)
            logits = out_s[:12].copy()
            if sp["cap_rate"] <= 0.01:
                logits[0:4] -= 2.0
            if vp_unowned_m == 0:
                logits[ORD_CAP_VP] -= 3.5
            # 1:1 with coh2_sim_core.h: prevent 6-squad 0-Fuel VP blobs so 1-2 squads secure the Fuel supply chain!
            if (not sp["is_team_weapon"]) and sp["cap_rate"] > 0.01 and non_vp_unowned_m > 0:
                if allies_vp >= 2 and allies_fuel == 0:
                    logits[ORD_CAP_VP] -= 2.5
                    logits[ORD_CAP_FUEL] += 1.8
                elif allies_vp >= 3:
                    logits[ORD_CAP_VP] -= 1.2 * float(allies_vp - 2)
            if non_vp_unowned_m == 0:
                logits[ORD_CAP_FUEL] -= 2.0
                logits[ORD_CAP_TERRITORY] -= 2.0
            if sp["is_vehicle"]:
                logits[ORD_GARRISON_SET] = -1e4
            if near_e is None:
                logits[ORD_ATTACK_NEAR:ORD_FLANK_RIGHT + 1] = -1e4
                logits[ORD_KITE_REVERSE] = -1e4
                logits[ORD_HOLD_COVER] -= 3.0
                logits[ORD_GARRISON_SET] -= 3.0
            if not (sp["role"] == 0 and near_dmg_veh is not None):
                logits[ORD_SUPPORT_REP] = -1e4
            # 1:1 with coh2_sim_core.h: block phantom retreats when healthy; preserve veteran squads near wipe!
            m_frac_r = sq["hp_frac"] if sp["is_vehicle"] else min(1.0, sq["members"] / max(1.0, float(sp["n_models"])))
            healthy_safe = (
                (not sp["is_vehicle"]) and m_frac_r >= 0.67 and sq["hp_frac"] >= 0.62
                and sq["supp"] < 0.25 and (not sq["under_attack"])
                and (near_e is None or local_enemy <= local_ally * 1.15)
            )
            if healthy_safe:
                logits[ORD_RETREAT_HQ] = -1e4
            elif (not sp["is_vehicle"]) and math.hypot(rx, rz) > 35.0 and (near_e is not None or sq["under_attack"]):
                near_wipe = (
                    sq["members"] <= 1.1
                    or (sp["n_models"] >= 5 and sq["members"] <= 2.1 and sq["hp_frac"] < 0.36)
                    or (sq["supp"] >= 0.70 and sq["members"] <= 2.1)
                )
                if near_wipe:
                    logits[ORD_RETREAT_HQ] += 4.5
            if not sp["is_vehicle"]:
                logits[ORD_KITE_REVERSE] -= 2.5
            ord_mode = int(np.argmax(logits))
            self.last_order_mode[sq["id"]] = ord_mode
            if ord_mode not in (ORD_CAP_VP, ORD_CAP_FUEL, ORD_CAP_TERRITORY, ORD_CAP_CUTOFF):
                self.claimed_pt_by_sq.pop(sq["id"], None)
            self.micro_orders_chosen[ord_names[ord_mode]] += 1

            cmd = None
            # 2a. Trained Squad Ability Trigger (out_s[12] > 0.25 -> AT Grenade / Mortar Barrage / Repair)
            if (observer_row is not None and self.faction == "soviet" and ord_mode != ORD_RETREAT_HQ
                    and tick - self.last_abil_tick.get(sq["id"], -9999) >= 240):
                if (sp["role"] == 1 and self.hq_grenade_ordered and float(out_s[12]) > 0.20
                        and near_veh_e is not None and near_veh_ed <= 24.0 and muni >= 25.0
                        and sym_ok("abilities:291")):
                    self.last_abil_tick[sq["id"]] = tick
                    cmd = dict(opcode=48, actor_id=sq["id"], target_kind="squad",
                               argument_symbol="abilities:291", target_id=near_veh_e["id"],
                               position=None, queued=False)
                elif (sp["role"] == 3 and float(out_s[12]) > 0.20 and near_e is not None
                      and not near_e["spec"]["is_vehicle"] and 24.0 <= near_ed <= 78.0
                      and sym_ok("abilities:253")):
                    self.last_abil_tick[sq["id"]] = tick
                    cmd = dict(opcode=48, actor_id=sq["id"], target_kind="position",
                               argument_symbol="abilities:253", target_id=None,
                               position=[near_e["x"], 0.0, near_e["z"]], queued=False)
                elif (sp["role"] == 0 and near_dmg_veh is not None
                      and (ord_mode == ORD_SUPPORT_REP or near_dmg_veh_d < 32.0)
                      and sym_ok("abilities:314")):
                    self.last_abil_tick[sq["id"]] = tick
                    cmd = dict(opcode=48, actor_id=sq["id"], target_kind="squad",
                               argument_symbol="abilities:314", target_id=near_dmg_veh["id"],
                               position=None, queued=False)

            # 2b. Core Micro Movement / Combat / Team-Weapon Standoff Orders
            if cmd is not None:
                pass
            elif ord_mode == ORD_RETREAT_HQ and not sp["is_vehicle"] and math.hypot(rx, rz) > 35.0:
                cmd = dict(opcode=54, actor_id=sq["id"], target_kind="none",
                           argument_symbol=None, target_id=None, position=None, queued=False)
            elif sp["is_team_weapon"]:
                # Team weapons (Maxim/Mortar/ZiS-3) NEVER suicide-capture front flags AND NEVER constantly pack-up/re-face!
                ideal_r = 55.0 if sp["role"] == 3 else (42.0 if sp["role"] == 4 else 34.0)
                rmax = float(sp.get("range_max", 45.0))
                tgt_e = near_veh_e if (sp["role"] == 4 and near_veh_e is not None and near_veh_ed <= 65.0) else near_e
                tgt_d = near_veh_ed if (tgt_e is near_veh_e and near_veh_e is not None) else near_ed
                if tgt_e is not None:
                    if sp["role"] == 4 and tgt_e["spec"]["is_vehicle"] and 8.0 <= tgt_d <= 58.0:
                        if not (sq["attacking"] and not sq["moving"] and self.last_order_sig.get(sq["id"], (None, None))[1] == tgt_e["id"]):
                            cmd = dict(opcode=43, actor_id=sq["id"], target_kind="squad",
                                       argument_symbol=None, target_id=tgt_e["id"], position=None, queued=False)
                    elif tgt_d <= rmax * 0.96:
                        # Enemy in firing range -> STAY DEPLOYED AND SHOOT! Only rotate if NOT attacking & outside cone!
                        if not (sq["attacking"] and not sq["moving"]):
                            want_ang = math.atan2(tgt_e["z"] - sq["z"], tgt_e["x"] - sq["x"])
                            need_face = True
                            if sq["heading_rad"] is not None:
                                diff_rad = abs((want_ang - sq["heading_rad"] + math.pi) % (2.0 * math.pi) - math.pi)
                                arc_rad = math.radians(float(sp.get("arc_deg", 40.0)) * 0.80)
                                if diff_rad <= max(math.radians(24.0), arc_rad):
                                    need_face = False
                            if need_face and tick - self.last_tw_move_tick.get(sq["id"], -999) >= 96:
                                self.last_tw_move_tick[sq["id"]] = tick
                                cmd = dict(opcode=71, actor_id=sq["id"], target_kind="squad",
                                           argument_symbol=None, target_id=tgt_e["id"], position=None, queued=False)
                    elif tick - self.last_tw_move_tick.get(sq["id"], -999) >= 120:
                        # Enemy out of max range -> advance to standoff facing threat (throttled >= 15s!)
                        dx_e, dz_e = sq["x"] - tgt_e["x"], sq["z"] - tgt_e["z"]
                        de = math.hypot(dx_e, dz_e) + 1e-4
                        px = tgt_e["x"] + dx_e / de * ideal_r
                        pz = tgt_e["z"] + dz_e / de * ideal_r
                        if math.hypot(px - sq["x"], pz - sq["z"]) > 16.0:
                            self.last_tw_move_tick[sq["id"]] = tick
                            cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                       argument_symbol=None, target_id=None, position=[px, 0.0, pz],
                                       movement_variant="move_facing",
                                       direction_bin=dir_bin_toward(px, pz, tgt_e["x"], tgt_e["z"]), queued=False)
                elif points and ord_mode in (ORD_CAP_VP, ORD_CAP_FUEL, ORD_CAP_TERRITORY, ORD_CAP_CUTOFF):
                    # Support nearest unowned VP/Fuel from safe standoff facing enemy HQ (never shuffle if already positioned!)
                    if not sq["moving"] and tick - self.last_tw_move_tick.get(sq["id"], -999) >= 120:
                        avail = [p for p in points if p["owner"] != "own_team"]
                        if avail:
                            pt = min(avail, key=lambda p: math.hypot(p["x"] - sq["x"], p["z"] - sq["z"]))
                            px = pt["x"] - ax_ux * (ideal_r * 0.55)
                            pz = pt["z"] - ax_uz * (ideal_r * 0.55)
                            if math.hypot(px - sq["x"], pz - sq["z"]) > 20.0:
                                self.last_tw_move_tick[sq["id"]] = tick
                                cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                           argument_symbol=None, target_id=None, position=[px, 0.0, pz],
                                           movement_variant="move_facing",
                                           direction_bin=dir_bin_toward(px, pz, ehqx, ehqz), queued=False)
            elif ord_mode in (ORD_CAP_VP, ORD_CAP_FUEL, ORD_CAP_TERRITORY, ORD_CAP_CUTOFF) and points:
                # v5.9 Strict Point-Type Separation + Supply-Chain Fuel Capping (1:1 with coh2_sim_core.h!)
                claimed_cnt = Counter(pid for sid, (pid, _) in self.claimed_pt_by_sq.items() if sid != sq["id"])
                pt = None
                if ord_mode == ORD_CAP_VP:
                    avail = [p for p in points if p["kind"] == "victory" and p["owner"] != "own_team"]
                    if not avail:
                        avail = [p for p in points if p["kind"] == "victory"]
                    if avail:
                        pt = min(avail, key=lambda p: math.hypot(p["x"] - sq["x"], p["z"] - sq["z"]) + 185.0 * claimed_cnt[p["id"]])
                elif ord_mode == ORD_CAP_FUEL:
                    # Chain HQ -> corridor Territory connector -> safest HQ-side Fuel (d_hq - 0.55*d_ehq, 1:1 with sim!)
                    non_vp = [p for p in points if p["kind"] != "victory" and p["owner"] != "own_team"]
                    fuel_need = [p for p in points if p["kind"] == "fuel" and not (p["owner"] == "own_team" and p["in_supply"])]
                    fuel_all = [p for p in points if p["kind"] == "fuel"]
                    tgt_f = min(
                        fuel_need or fuel_all,
                        key=lambda p: math.hypot(p["x"] - hqx, p["z"] - hqz) - 0.55 * math.hypot(p["x"] - ehqx, p["z"] - ehqz),
                        default=None,
                    )
                    if non_vp and tgt_f is not None:
                        d_hf = math.hypot(tgt_f["x"] - hqx, tgt_f["z"] - hqz) + 1e-4
                        def _fuel_cost(p: dict) -> float:
                            d_hi = math.hypot(p["x"] - hqx, p["z"] - hqz)
                            d_if = math.hypot(p["x"] - tgt_f["x"], p["z"] - tgt_f["z"])
                            d_sq = math.hypot(p["x"] - sq["x"], p["z"] - sq["z"])
                            on_corr = (d_hi + d_if <= d_hf * 1.42)
                            if p["id"] == tgt_f["id"]:
                                prio = 220.0 if any(
                                    q["id"] != tgt_f["id"] and math.hypot(q["x"] - hqx, q["z"] - hqz) < d_hf * 0.92
                                    and math.hypot(q["x"] - hqx, q["z"] - hqz) + math.hypot(q["x"] - tgt_f["x"], q["z"] - tgt_f["z"]) <= d_hf * 1.42
                                    for q in non_vp
                                ) else 0.0
                            elif on_corr and d_hi < d_hf * 0.92:
                                prio = 40.0 + 0.35 * d_hi  # closest-to-HQ corridor link first!
                            elif p["kind"] == "fuel":
                                prio = 180.0
                            elif p["kind"] == "territory":
                                prio = 260.0
                            else:
                                prio = 380.0
                            return prio + 0.45 * d_sq + 185.0 * claimed_cnt[p["id"]]
                        pt = min(non_vp, key=_fuel_cost)
                    elif non_vp:
                        pt = min(non_vp, key=lambda p: math.hypot(p["x"] - sq["x"], p["z"] - sq["z"]) + 185.0 * claimed_cnt[p["id"]])
                else:
                    avail = [p for p in points if p["kind"] != "victory" and p["owner"] != "own_team"]
                    if not avail:
                        avail = [p for p in points if p["owner"] != "own_team"]
                    if avail:
                        pt = min(avail, key=lambda p: math.hypot(p["x"] - sq["x"], p["z"] - sq["z"]) + 185.0 * claimed_cnt[p["id"]])
                if pt is not None:
                    self.claimed_pt_by_sq[sq["id"]] = (pt["id"], tick + 400)
                    pt_contested = any(math.hypot(es["x"] - pt["x"], es["z"] - pt["z"]) < 26.0 for es in enemy_squads)
                    if (sp["cap_rate"] > 0.01 and pt["owner"] != "own_team" and not pt_contested
                            and (not sq["under_attack"]) and sq["supp"] < 0.25 and near_ed > 38.0):
                        cmd = dict(opcode=42, actor_id=sq["id"], target_kind="entity",
                                   argument_symbol=None, target_id=pt["id"], position=None, queued=False)
                    else:
                        # Enemy contesting point or nearby / under fire -> Attack-Move so infantry fights instead of suiciding!
                        cmd = dict(opcode=47, actor_id=sq["id"], target_kind="position",
                                   argument_symbol=None, target_id=None, position=[pt["x"], 0.0, pt["z"]], queued=False)
            elif ord_mode in (ORD_ATTACK_NEAR, ORD_FLANK_LEFT, ORD_FLANK_RIGHT) and near_e is not None:
                tgt_e = near_veh_e if (sp["role"] in (4, 7) and near_veh_e is not None and near_veh_ed <= 65.0) else near_e
                rmax_s = float(sp.get("range_max", 35.0))
                if ord_mode == ORD_ATTACK_NEAR:
                    # Open-ground infantry snap to adjacent public static H/L cover before exchanging rifle fire!
                    cov_pos = None
                    if (not sp["is_vehicle"] and sq["cover"] < 0.5 and sq["supp"] < 0.25
                            and near_ed <= rmax_s * 1.15
                            and tick - self.last_cover_move_tick.get(sq["id"], -999) >= 96):
                        cov_pos = self._find_static_cover(sq["x"], sq["z"], tgt_e["x"], tgt_e["z"], rmax_s)
                    if cov_pos is not None:
                        self.last_cover_move_tick[sq["id"]] = tick
                        cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                                   argument_symbol=None, target_id=None,
                                   position=[cov_pos[0], 0.0, cov_pos[1]],
                                   movement_variant="move", queued=False)
                    elif not (sq["attacking"] and not sq["moving"] and sq["cover"] >= 0.5 and near_ed <= rmax_s * 0.96):
                        cmd = dict(opcode=43, actor_id=sq["id"], target_kind="squad",
                                   argument_symbol=None, target_id=tgt_e["id"], position=None, queued=False)
                else:
                    ang = math.atan2(sq["z"] - tgt_e["z"], sq["x"] - tgt_e["x"]) + (0.85 if ord_mode == ORD_FLANK_LEFT else -0.85)
                    rng = rmax_s * 0.65
                    dx = tgt_e["x"] + math.cos(ang) * rng
                    dz = tgt_e["z"] + math.sin(ang) * rng
                    cmd = dict(opcode=47, actor_id=sq["id"], target_kind="position",
                               argument_symbol=None, target_id=None, position=[dx, 0.0, dz], queued=False)
            elif ord_mode in (ORD_HOLD_COVER, ORD_GARRISON_SET):
                rmax_s = float(sp.get("range_max", 35.0))
                if near_e is not None and near_ed <= rmax_s * 1.15:
                    cov_pos = None
                    if (not sp["is_vehicle"] and sq["cover"] < 0.5 and sq["supp"] < 0.25
                            and tick - self.last_cover_move_tick.get(sq["id"], -999) >= 96):
                        cov_pos = self._find_static_cover(sq["x"], sq["z"], near_e["x"], near_e["z"], rmax_s)
                    if cov_pos is not None:
                        self.last_cover_move_tick[sq["id"]] = tick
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
                cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                           argument_symbol=None, target_id=None,
                           position=[sq["x"] + dx / d * 18.0, 0.0, sq["z"] + dz / d * 18.0],
                           movement_variant="reverse" if sp["is_vehicle"] else "move", queued=False)
            elif ord_mode == ORD_SUPPORT_REP and sp["role"] == 0 and near_dmg_veh is not None:
                cmd = dict(opcode=38, actor_id=sq["id"], target_kind="position",
                           argument_symbol=None, target_id=None,
                           position=[near_dmg_veh["x"], 0.0, near_dmg_veh["z"]],
                           movement_variant="move", queued=False)

            if cmd is not None:
                sig = (cmd["opcode"], cmd.get("target_id"),
                       round(cmd["position"][0], -1) if cmd.get("position") else None,
                       round(cmd["position"][2], -1) if cmd.get("position") else None)
                # Avoid spamming identical capture/attack orders while squad is already executing them!
                dedup_ticks = 200 if (cmd["opcode"] == 42 and sq["moving"]) else 80
                if sig == self.last_order_sig.get(sq["id"]) and tick - self.last_order_tick.get(sq["id"], -999) < dedup_ticks:
                    continue
                decisions.append(cmd)
                self.last_order_tick[sq["id"]] = tick
                self.last_order_sig[sq["id"]] = sig
                emitted_micro += 1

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

    # Public strategic points (skip uncapturable starting_territory HQ markers; propagate own_supply_available!)
    for pt in native.get("public_points") or []:
        if pt.get("kind") == "starting_territory":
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


def run_live_match(ckpt: Path, output: Path, difficulty: str = "easy", speed: int = 8,
                   cleanup_native: bool = True, commander_mode: str = "ordinary_available") -> dict:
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

    model = Coh2LiveLnnMoe(ckpt)
    info = model.info()
    if info["faction"] != "soviet":
        raise NotImplementedError(
            "Current live RelicCoH2.exe SCAR telemetry (`controlled_resources.py` / `promoter_trial_combined.scar`) "
            "validates a Soviet human slot. Use `--dry-run-compact` or the C11 simulator for Ostheer, or extend the "
            "SCAR owner race check for live Ostheer matches."
        )
    adapter_policy = LivePlayerViewAdapter(model)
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
    # Explicitly guarantee Guards Motor Coordination Tactics call-in & ability symbols are mapped
    symbols.setdefault("abilities:351", "abilities/soviet/timed_ability/throw_away_hack_ui/cmd_guard_troops.rgd")
    symbols.setdefault("abilities:346", "abilities/soviet/timed_ability/throw_away_hack_ui/cmd_120mm_mortar_crew.rgd")
    symbols.setdefault("abilities:272", "abilities/soviet/modal_ability/commander_ability/mark_vehicle.rgd")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{output}:{time.time()}".encode()).hexdigest()[:24]
    native = PRIVATE / "lnn_moe_live" / key
    options = SimpleNamespace(
        output=native, lane=0, speed=speed, diagnostic=True, release_receipt=None,
        commander_mode=commander_mode, collection_only=False,
        takeover_candidate=False, takeover_dev=False,
        native_ready=W / "fresh_start_20261006_trial/native_model_ui_candidate_v110/DIAGNOSTIC_NATIVE.json",
        collector="fresh_start_20261006_trial.evaluation.human_native_collector_model_v112:create_collector",
    )

    def verify_live_roles(players, model_id=None):
        active = [p for p in players if p.get("embedded_observer_sanitized") is not True]
        if len(active) != 2 or len({p.get("player_id") for p in active}) != 2:
            raise ValueError(f"Expected 2 active players, got {active}")
        own = next((p for p in active if p.get("race") == "soviet" and p.get("ai_enabled") is False
                    and (p.get("human") is True or p.get("ai_is_ai_player") is True)), None)
        if own is None or (model_id is not None and own.get("player_id") != model_id):
            raise ValueError(f"Soviet human/model slot mismatch: {active}")
        enemy = next(p for p in active if p["player_id"] != own["player_id"])
        if not (enemy.get("human") is False and enemy.get("ai_is_ai_player") is True
                and enemy.get("race") == "german" and enemy.get("ai_enabled") is True
                and enemy.get("difficulty_applied") is True
                and enemy.get("ai_difficulty") == diff_enum):
            raise ValueError(
                f"Live roles mismatch: expected soviet model vs german {difficulty} (enum {diff_enum}), "
                f"got enemy={enemy}"
            )
        return {
            "model_player_id": own["player_id"], "model_player_index": own["index"],
            "model_team": own["team_zero_based"] + 1,
            "enemy_player_id": enemy["player_id"], "enemy_team": enemy["team_zero_based"] + 1,
        }

    if difficulty == "easy":
        open_match_custom = backend_silent_v1.open_match
    else:
        orig_make = backend_silent_v1.previous.make_backend
        def make_backend_with_diff(*a, **kw):
            ad, req, sc, meta = orig_make(*a, **kw)
            from spectator_probe import _render_hosted_match_lua
            slots = list(req.lobby.slots)
            slots[1] = replace(slots[1], difficulty=difficulty)
            req = replace(req, lobby=replace(req.lobby, slots=slots))
            sc.write_text(_render_hosted_match_lua(req), encoding="utf-8")
            return ad, req, sc, meta

        from contextlib import contextmanager
        _open = backend_silent_v1.open_match.__wrapped__
        open_match_custom = contextmanager(FunctionType(
            _open.__code__, dict(_open.__globals__, make_backend=make_backend_with_diff),
            _open.__name__, _open.__defaults__, _open.__closure__,
        ))

    orig_verify_bc = predicted_commands_bc_v2.verify_roles
    orig_verify_tech = predicted_commands_tech_v4.verify_roles
    orig_verify_term = model_terminal_v117.verify_roles
    orig_verify_bnd = human_terminal_boundary_v79.verify_roles
    orig_verify_cmd = owned_commander_selection_v16.verify_roles
    if difficulty != "easy":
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
        opponent_faction="german", opponent_difficulty=difficulty, opponent_diff_enum=diff_enum,
        commander_mode=commander_mode, requested_speed=speed, fast_direct_mode=True, outcome=None,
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
            print(f"[live-fast] Bound {info['faction']} LNN-MoE (gen={info['generation']} stage={info['stage']}) vs german {difficulty} AI (pid={session.pid}, speed={speed}x, poll=5ms, scar_ack=2ms)", flush=True)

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
                cmds = adapter_policy.decide(frame, observer_row=row, model_player_id=roles["model_player_id"])
                cmds.sort(key=lambda d: op_prio.get(d["opcode"], 3))
                decide_ms_sum += (time.perf_counter() - t_dec0) * 1000.0

                for decision in cmds:
                    counts["emitted"] += 1
                    try:
                        if decision["opcode"] == 86:
                            if decision["actor_id"] != roles["model_player_id"]:
                                raise ValueError("Unbound player actor for op 86")
                            if not np.isfinite(decision["position"]).all():
                                raise ValueError("Non-finite position for op 86")
                        else:
                            check_decision(decision, frame, roles["model_player_id"])
                        action, context, _ = bind(decision, row, roles, symbols)
                        gs, cur_tick = sampler.completion_probe()
                        if gs != 0 or type(cur_tick) is not int or not 0 <= cur_tick - frame["completed_tick"] <= 128:
                            counts["stale_skipped"] += 1
                            continue
                        submit(channel, action, context)
                        counts["acknowledged"] += 1
                        actions_ack[action.name] += 1
                        if decision.get("argument_symbol"):
                            bp_path = symbols.get(decision["argument_symbol"], decision["argument_symbol"])
                            blueprints_ack[Path(bp_path).stem] += 1
                    except Exception as exc:
                        counts["rejected_or_failed"] += 1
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
            outcome=("win" if terminal and terminal.get("model_win") else "loss"),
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
                own_buildings_completed=sorted(adapter_policy.own_buildings_completed),
                tech_completed_sec=dict(adapter_policy.tech_completed_sec),
                micro_orders_chosen=dict(adapter_policy.micro_orders_chosen),
            ),
            battle_counter_changes=battle_changes,
            game_seconds=last_game_seconds,
        )
    finally:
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
    parser.add_argument("--output", type=Path, default=LAB_DIR / "live_eval_out")
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--max-frames", type=int, default=40)
    args = parser.parse_args()

    if args.dry_run_compact:
        run_dry_run_compact(args.checkpoint, args.dry_run_compact, args.max_frames)
    elif args.live:
        res = run_live_match(args.checkpoint, args.output, args.difficulty, args.speed,
                             cleanup_native=not args.no_cleanup, commander_mode=args.commander_mode)
        print(json.dumps(res, indent=2))
    else:
        model = Coh2LiveLnnMoe(args.checkpoint)
        print("Loaded live C11 LNN-MoE DLL successfully:", json.dumps(model.info()))
        model.close()


if __name__ == "__main__":
    main()
