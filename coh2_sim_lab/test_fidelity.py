"""Deterministic live adapter, 100% (52+48+16) C/Python differential, transactional rollback, and DLL lifecycle contracts."""
import json
import math
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from live_bridge import (
    Coh2LiveLnnMoe,
    LivePlayerViewAdapter,
    MAC_IN,
    MAC_OUT,
    MIC_IN,
    MIC_OUT,
    ORD_CAP_FUEL,
    ORD_CAP_VP,
    ORD_FLANK_LEFT,
    ORD_GARRISON_SET,
    ORD_SUPPORT_REP,
    _OWN_UPGRADES_SCAR,
    _adapt_scar_for_faction,
    _make_ostheer_parse_auxiliary,
    observer_row_to_fast_frame,
)

LAB_DIR = Path(__file__).resolve().parent


class Spy:
    def __init__(self, faction: str = "soviet", mic_out_fn=None, mac_out_fn=None):
        self.faction = faction
        self.mac = []
        self.mic = []
        self.pruned = []
        self._mic_out_fn = mic_out_fn
        self._mac_out_fn = mac_out_fn

    def info(self):
        return {"faction": self.faction}

    def macro(self, obs, dt):
        self.mac.append(obs.copy())
        if self._mac_out_fn is not None:
            return self._mac_out_fn(obs, dt)
        return np.zeros(MAC_OUT, dtype=np.float32)

    def micro(self, sid, obs, dt):
        self.mic.append((sid, obs.copy(), dt))
        if self._mic_out_fn is not None:
            return self._mic_out_fn(sid, obs, dt)
        out = np.zeros(MIC_OUT, dtype=np.float32)
        out[ORD_GARRISON_SET] = 100.0
        return out

    def score_point(self, sid, pf):
        return 0.0

    def prune_squads(self, alive_ids):
        self.pruned.append(list(alive_ids))


def _write_temp_ckpt(path: Path, faction: int = 0, n_params: int = 96472) -> Path:
    rng = np.random.default_rng(20261213)
    w = (rng.standard_normal(n_params) * 0.05).astype(np.float32)
    hdr = struct.pack("<16siiiif3f", b"COH2LNNMOE_V1\x00\x00\x00", faction, 1, 0, n_params, 0.0, 0.0, 0.0, 0.0)
    path.write_bytes(hdr + w.tobytes())
    return path


def _load_map_points(map_filename: str) -> tuple[list[dict], tuple[float, float], tuple[float, float]]:
    kind_map = {"0": "territory", "1": "fuel", "2": "munition", "3": "victory"}
    points = []
    hqs = []
    for ln in (LAB_DIR / "maps" / map_filename).read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if parts and parts[0] == "PT":
            idx = int(parts[1])
            points.append(dict(
                id=100 + idx, raw_idx=idx, kind=kind_map[parts[2]], x=float(parts[3]), z=float(parts[4]),
                owner="neutral", in_supply=False,
            ))
        elif parts and parts[0] == "HQ":
            hqs.append((float(parts[2]), float(parts[3])))
    return points, hqs[0], hqs[1]


def test_unknown_progress_not_ready_and_real_queue_scale():
    model = Spy()
    bridge = LivePlayerViewAdapter(model)
    wsc = bridge.fac_data["buildings"][2]["bp"]
    frame = dict(completed_tick=80, facts=[], bindings=dict(candidates=[
        dict(subject="entity:11", kind="entity", runtime_id=11, known_relation="own", blueprint=wsc, position=[3, 0, 4])
    ], static_blueprints={}))
    row = {"own_auxiliary": {"player_information": {"domains": {
        "own_production": {"available": True, "queues": [
            {"actor_id": 99, "queue_size": 1, "producer_blueprint": wsc, "building_progress": 1.0}
        ]},
        "own_technology": {"available": True, "buildings": []},
    }}}}
    bridge.decide(frame, row)
    assert model.mac[-1][18] == 0.0
    assert model.mac[-1][32] == 0.25
    assert "weapon_support_center_mp" not in bridge.own_buildings_completed
    tech = row["own_auxiliary"]["player_information"]["domains"]["own_technology"]
    tech["buildings"] = [{"id": 11, "blueprint": wsc, "progress": 0.5}]
    frame["completed_tick"] += 16
    bridge.decide(frame, row)
    assert model.mac[-1][18] == 0.5
    tech["buildings"][0]["progress"] = 1.0
    frame["completed_tick"] += 16
    bridge.decide(frame, row)
    assert model.mac[-1][18] == 1.0
    assert "weapon_support_center_mp" in bridge.own_buildings_completed


def test_squad_clock_and_reserved_garrison_order():
    model = Spy()
    bridge = LivePlayerViewAdapter(model)
    unit = bridge.fac_data["units"][1]["sbps"]
    frame = dict(completed_tick=80, facts=[], bindings=dict(candidates=[
        dict(subject="squad:101", kind="squad", runtime_id=101, known_relation="own", blueprint=unit, position=[3, 0, 4])
    ], static_blueprints={}))
    bridge.decide(frame)
    assert model.mic[-1][1][39] == 1.5
    assert bridge.last_order_mode[101] != ORD_GARRISON_SET
    bridge.last_order_tick[101] = 80
    frame["completed_tick"] = 84
    bridge.decide(frame)
    assert len(model.mic) == 1
    frame["completed_tick"] = 92
    bridge.decide(frame)
    assert model.mic[-1][2] == 1.5


def test_missing_enemy_blueprint_and_hp_frac_power_consistency():
    model = Spy()
    bridge = LivePlayerViewAdapter(model)
    hq_bp = bridge.fac_data["buildings"][0]["bp"]
    cons_bp = bridge.fac_data["units"][1]["sbps"]
    frame = dict(
        completed_tick=400,
        facts=[dict(domain="unit_health", subject="squad:901", field="health_fraction", value=0.25, knowledge="current")],
        bindings=dict(
            candidates=[
                dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[0, 0, 0]),
                dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=cons_bp, position=[5, 0, 5]),
                dict(subject="squad:901", kind="squad", runtime_id=901, known_relation="visible_foreign", blueprint=None, position=[20, 0, 5]),
            ],
            static_blueprints={},
        ),
    )
    cmds = bridge.decide(frame)
    assert isinstance(cmds, list)
    assert np.isfinite(model.mac[-1]).all() and np.isfinite(model.mic[-1][1]).all()
    assert abs(float(model.mic[-1][1][44]) - 0.25) < 1e-5
    assert abs(float(model.mic[-1][1][23]) - 0.048) < 1e-3


def test_full_rollback_ack_without_effect_and_same_frame_budget():
    tbl = json.loads((LAB_DIR / "coh2_unit_table.json").read_text(encoding="utf-8"))
    model = Spy()
    bridge = LivePlayerViewAdapter(model)
    bridge.available_symbols = {"upgrade:407", "sbps:168"}
    hq_bp = bridge.fac_data["buildings"][0]["bp"]
    cons_bp = bridge.fac_data["units"][1]["sbps"]
    en_bp = tbl["factions"]["german"]["units"][1]["sbps"]
    frame = dict(
        completed_tick=1600,
        facts=[
            dict(domain="economy_population", subject="own_hud", field="manpower", value=300.0, knowledge="current"),
            dict(domain="unit_health", subject="squad:900", field="health_fraction", value=0.25, knowledge="current"),
            dict(domain="objectives_supply", subject="point:50", field="kind", value="victory", knowledge="current"),
            dict(domain="objectives_supply", subject="point:50", field="owner_team_relation", value="neutral", knowledge="current"),
        ],
        bindings=dict(
            candidates=[
                dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[0.0, 0.0]),
                dict(subject="point:50", kind="point", runtime_id=50, known_relation="neutral", blueprint="victory_point", position=[100.0, 0.0]),
                dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=cons_bp, position=[50.0, 5.0]),
                dict(subject="squad:11", kind="squad", runtime_id=11, known_relation="own", blueprint=cons_bp, position=[55.0, 5.0]),
                dict(subject="squad:12", kind="squad", runtime_id=12, known_relation="own", blueprint=cons_bp, position=[60.0, 5.0]),
                dict(subject="squad:13", kind="squad", runtime_id=13, known_relation="own", blueprint=cons_bp, position=[65.0, 5.0]),
                dict(subject="squad:900", kind="squad", runtime_id=900, known_relation="visible_foreign", blueprint=en_bp, position=[95.0, 5.0]),
            ],
            static_blueprints={},
        ),
    )
    row = {"own_auxiliary": {"player_information": {"domains": {
        "own_technology": {"available": True, "buildings": [{"id": 1, "blueprint": hq_bp, "progress": 1.0}]},
    }}}}
    cmds = bridge.decide(frame, observer_row=row, model_player_id=0)
    heal_cmds = [c for c in cmds if c.get("argument_symbol") == "upgrade:407"]
    prod_cmds = [c for c in cmds if c.get("opcode") == 3]
    assert len(heal_cmds) == 1 and len(prod_cmds) == 0
    bridge.confirm_command(heal_cmds[0])
    assert bridge.hq_heal_ordered is False
    frame["completed_tick"] += 256
    cmds_retry = bridge.decide(frame, observer_row=row, model_player_id=0)
    retry_heal = [c for c in cmds_retry if c.get("argument_symbol") == "upgrade:407"]
    assert len(retry_heal) == 1
    bridge.rollback_command(retry_heal[0])
    frame["completed_tick"] += 16
    cmds_after_rb = bridge.decide(frame, observer_row=row, model_player_id=0)
    assert any(c.get("argument_symbol") == "upgrade:407" for c in cmds_after_rb)

    micro_cmds = [c for c in cmds if c.get("opcode") in (38, 42, 43, 47, 54)]
    assert len(micro_cmds) >= 1
    mc0 = micro_cmds[0]
    sid0 = mc0["actor_id"]
    assert sid0 in bridge.last_order_sig
    bridge.rollback_command(mc0)
    assert sid0 not in bridge.last_order_sig


def test_same_frame_muni_budget_guards_75_and_micro_abil_deduction():
    """Verify cmd_abil (60 muni) blocks 60-muni upgrade, Guards DP-28 requires 75 muni, and micro abilities deduct rem_muni!"""
    tbl = json.loads((LAB_DIR / "coh2_unit_table.json").read_text(encoding="utf-8"))
    guards_bp = tbl["factions"]["soviet"]["units"][12]["sbps"]
    cons_bp = tbl["factions"]["soviet"]["units"][1]["sbps"]
    en_tank_bp = tbl["factions"]["german"]["units"][9]["sbps"]  # Panzer IV
    hq_bp = tbl["factions"]["soviet"]["buildings"][0]["bp"]

    # 1. Guards DP-28 costs 75 Muni -> MUST NOT fire when muni == 65!
    model = Spy(mic_out_fn=lambda sid, obs, dt: np.array([0]*12 + [2.0, 0, 0, 0], dtype=np.float32))
    bridge = LivePlayerViewAdapter(model)
    bridge.available_symbols = {"upgrade:389", "abilities:272", "abilities:291"}
    bridge.hq_grenade_ordered = True
    frame = dict(
        completed_tick=2000,
        facts=[
            dict(domain="economy_population", subject="own_hud", field="manpower", value=100.0, knowledge="current"),
            dict(domain="economy_population", subject="own_hud", field="munition", value=65.0, knowledge="current"),
        ],
        bindings=dict(candidates=[
            dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[0.0, 0.0]),
            dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=guards_bp, position=[50.0, 0.0]),
            dict(subject="squad:11", kind="squad", runtime_id=11, known_relation="own", blueprint=cons_bp, position=[60.0, 0.0]),
            dict(subject="squad:12", kind="squad", runtime_id=12, known_relation="own", blueprint=cons_bp, position=[62.0, 0.0]),
            dict(subject="squad:900", kind="squad", runtime_id=900, known_relation="visible_foreign", blueprint=en_tank_bp, position=[72.0, 0.0]),
        ], static_blueprints={}),
    )
    row = {"own_auxiliary": {"player_information": {"domains": {
        "own_technology": {"available": True, "buildings": [{"id": 1, "blueprint": hq_bp, "progress": 1.0}]},
        "own_production": {"available": True, "commander": {"activation_observed": True, "command_points": 10.0}},
    }}}}
    cmds = bridge.decide(frame, observer_row=row, model_player_id=0)
    # Mark Vehicle (60 muni) fires -> rem_muni = 5 -> NEITHER Guards DP-28 (75) NOR AT Grenade (25) can double-spend!
    assert sum(1 for c in cmds if c.get("argument_symbol") == "abilities:272") == 1
    assert sum(1 for c in cmds if c.get("argument_symbol") == "upgrade:389") == 0
    assert sum(1 for c in cmds if c.get("argument_symbol") == "abilities:291") == 0

    # 2. Without Mark Vehicle and with muni=35: ONLY ONE Conscript can throw 25-muni AT grenade (not both!)
    bridge2 = LivePlayerViewAdapter(model)
    bridge2.available_symbols = {"abilities:291"}
    bridge2.hq_grenade_ordered = True
    frame["facts"][1]["value"] = 35.0
    cmds2 = bridge2.decide(frame, observer_row=row, model_player_id=0)
    assert sum(1 for c in cmds2 if c.get("argument_symbol") == "abilities:291") == 1


def test_fix_b_44m_hmg_flank_priority_and_fix_a_range_sig():
    """Astra Round 3 counterexamples:
    1) Infantry at 44m from visible HMG on ORD_CAP_VP MUST flank (op=47) BEFORE op=42 and NOT claim point!
    2) Moving infantry in cover on ORD_FLANK_LEFT MUST emit explicit stop (op=39)!
    3) Open-ground ORD_FLANK_LEFT radius MUST depend on neural out_s[14] (range_sig)!"""
    tbl = json.loads((LAB_DIR / "coh2_unit_table.json").read_text(encoding="utf-8"))
    cons_bp = tbl["factions"]["soviet"]["units"][1]["sbps"]
    mg42_bp = tbl["factions"]["german"]["units"][2]["sbps"]
    gren_bp = tbl["factions"]["german"]["units"][1]["sbps"]
    hq_bp = tbl["factions"]["soviet"]["buildings"][0]["bp"]

    # Case 1: 44m HMG flank priority (> 38m threshold that previously hijacked op=42!)
    def _cap_vp_out(sid, obs, dt):
        o = np.zeros(MIC_OUT, dtype=np.float32)
        o[ORD_CAP_VP] = 10.0
        return o

    bridge = LivePlayerViewAdapter(Spy(mic_out_fn=_cap_vp_out))
    frame = dict(
        completed_tick=800,
        facts=[
            dict(domain="objectives_supply", subject="point:50", field="kind", value="victory", knowledge="current"),
            dict(domain="objectives_supply", subject="point:50", field="owner_team_relation", value="neutral", knowledge="current"),
        ],
        bindings=dict(candidates=[
            dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[-180.0, 0.0]),
            dict(subject="point:50", kind="point", runtime_id=50, known_relation="neutral", blueprint="victory_point", position=[0.0, 0.0]),
            dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=cons_bp, position=[-100.0, 0.0]),
            dict(subject="squad:900", kind="squad", runtime_id=900, known_relation="visible_foreign", blueprint=mg42_bp, position=[-56.0, 0.0]),  # 44m away!
        ], static_blueprints={}),
    )
    cmds = bridge.decide(frame)
    sq_cmds = [c for c in cmds if c.get("actor_id") == 10]
    assert len(sq_cmds) == 1 and sq_cmds[0]["opcode"] == 47
    assert 10 not in bridge.claimed_pt_by_sq

    # Case 2: Fix A explicit stop (op=39) for moving infantry in cover on ORD_FLANK_LEFT
    def _flank_out(r_logit: float):
        def _fn(sid, obs, dt):
            o = np.zeros(MIC_OUT, dtype=np.float32)
            o[ORD_FLANK_LEFT] = 10.0
            o[14] = r_logit
            return o
        return _fn

    bridge_a = LivePlayerViewAdapter(Spy(mic_out_fn=_flank_out(0.0)))
    frame_a = dict(
        completed_tick=800,
        facts=[
            dict(domain="unit_status", subject="squad:10", field="cover_level", value=2.0, knowledge="current"),
            dict(domain="unit_status", subject="squad:10", field="moving", value=True, knowledge="current"),
        ],
        bindings=dict(candidates=[
            dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[-180.0, 0.0]),
            dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=cons_bp, position=[-50.0, 0.0]),
            dict(subject="squad:900", kind="squad", runtime_id=900, known_relation="visible_foreign", blueprint=gren_bp, position=[-25.0, 0.0]),  # 25m <= 0.95*35
        ], static_blueprints={}),
    )
    cmds_a = [c for c in bridge_a.decide(frame_a) if c.get("actor_id") == 10]
    assert len(cmds_a) == 1 and cmds_a[0]["opcode"] == 39

    # Case 3: Open-ground ORD_FLANK_LEFT distance reflects trained out_s[14] (range_sig)
    frame_open = dict(
        completed_tick=800,
        facts=[dict(domain="unit_status", subject="squad:10", field="cover_level", value=0.0, knowledge="current")],
        bindings=frame_a["bindings"],
    )
    b_lo = LivePlayerViewAdapter(Spy(mic_out_fn=_flank_out(-5.0)))
    b_hi = LivePlayerViewAdapter(Spy(mic_out_fn=_flank_out(+5.0)))
    c_lo = [c for c in b_lo.decide(frame_open) if c.get("actor_id") == 10][0]
    c_hi = [c for c in b_hi.decide(frame_open) if c.get("actor_id") == 10][0]
    d_lo = math.hypot(c_lo["position"][0] - (-25.0), c_lo["position"][2] - 0.0)
    d_hi = math.hypot(c_hi["position"][0] - (-25.0), c_hi["position"][2] - 0.0)
    assert abs(d_lo - 35.0 * 0.45) < 0.6 and abs(d_hi - 35.0 * 0.85) < 0.6


def test_all_5_maps_auto_selection_and_strict_one_to_one_matching():
    """Verify LivePlayerViewAdapter auto-selects ALL 5 authored maps with 100% 1-to-1 point & kind match!"""
    maps = (
        ("across_the_rhine_2v2.coh2map", "across_the_rhine_2v2"),
        ("arnhem_checkpoint.coh2map", "arnhem_checkpoint"),
        ("crossing_in_the_woods.coh2map", "crossing_in_the_woods"),
        ("crossroads.coh2map", "crossroads"),
        ("angoville.coh2map", "angoville"),
    )
    for fname, expected_id in maps:
        pts, hq0, hq1 = _load_map_points(fname)
        bridge = LivePlayerViewAdapter(Spy())
        p2n, hqn, ehqn, _ = bridge._match_static_map_nodes(pts, hq0[0], hq0[1], hq1[0], hq1[1])
        assert bridge._static_map is not None and bridge._static_map["map_id"] == expected_id
        assert p2n is not None and len(p2n) == len(pts) and len(set(p2n.values())) == len(pts)
        assert hqn >= 0 and ehqn >= 0 and hqn != ehqn


def test_ostheer_independent_battle_phase_and_saving_heal_separation():
    """Verify Ostheer Phase 2/3/4 (0.15/0.35 obs, HQ op=15 without Pioneer, HQ PGREN unlock, no double charge) & saving_heal!"""
    tbl = json.loads((LAB_DIR / "coh2_unit_table.json").read_text(encoding="utf-8"))
    ger = tbl["factions"]["german"]
    hq_bp = ger["buildings"][0]["bp"]
    t1_bp = ger["buildings"][1]["bp"]
    gren_bp = ger["units"][1]["sbps"]

    def _prefer_t2(obs, dt):
        o = np.zeros(MAC_OUT, dtype=np.float32)
        o[1] = 10.0  # tier 2 (Phase 2 -> T2)
        o[19] = 1.0  # reinforce gate open
        return o

    pgren_sym = ger["units"][5]["symbol"]
    model = Spy(faction="german", mac_out_fn=_prefer_t2)
    bridge = LivePlayerViewAdapter(model)
    bridge.available_symbols = {"upgrade:166", "upgrade:168", "upgrade:170", ger["buildings"][2]["symbol"], pgren_sym}  # Phase 2/3/4, T2, PGREN
    # ZERO Pioneers alive; HQ built; 120 MP / 45 Fuel -> MUST emit Battle Phase 2 (upgrade:166) at HQ!
    frame = dict(
        completed_tick=1600,
        facts=[
            dict(domain="economy_population", subject="own_hud", field="manpower", value=120.0, knowledge="current"),
            dict(domain="economy_population", subject="own_hud", field="fuel", value=45.0, knowledge="current"),
            dict(domain="economy_population", subject="own_hud", field="munition", value=10.0, knowledge="current"),
        ],
        bindings=dict(candidates=[
            dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[0.0, 0.0]),
            dict(subject="entity:2", kind="entity", runtime_id=2, known_relation="own", blueprint=t1_bp, position=[15.0, 0.0]),
            dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=gren_bp, position=[40.0, 0.0]),
            dict(subject="squad:11", kind="squad", runtime_id=11, known_relation="own", blueprint=gren_bp, position=[45.0, 0.0]),
            dict(subject="squad:12", kind="squad", runtime_id=12, known_relation="own", blueprint=gren_bp, position=[50.0, 0.0]),
            dict(subject="squad:13", kind="squad", runtime_id=13, known_relation="own", blueprint=gren_bp, position=[55.0, 0.0]),
        ], static_blueprints={}),
    )
    row = {"own_auxiliary": {"player_information": {"domains": {
        "own_technology": {"available": True, "buildings": [
            {"id": 1, "blueprint": hq_bp, "progress": 1.0},
            {"id": 2, "blueprint": t1_bp, "progress": 1.0},
        ]},
    }}}}
    cmds = bridge.decide(frame, observer_row=row, model_player_id=0)
    ph_cmds = [c for c in cmds if c.get("argument_symbol") == "upgrade:166"]
    assert len(ph_cmds) == 1 and ph_cmds[0]["opcode"] == 15 and ph_cmds[0]["actor_id"] == 1
    assert bridge.phase_researching == 2
    # Next macro tick while researching -> xm[18] MUST be 0.15!
    frame["completed_tick"] += 16
    bridge.decide(frame, observer_row=row, model_player_id=0)
    assert abs(float(model.mac[-1][18]) - 0.15) < 1e-5
    # Once Phase 2 completion fact arrives -> xm[18] MUST be 0.35 AND HQ GER_PGREN (sbps:26) unlocks without T2!
    frame["facts"].append(dict(domain="hq_phases", subject="own", field="phase_2", value=True, knowledge="current"))
    frame["facts"][0]["value"] = 400.0  # enough for PGREN (340 MP)
    model._mac_out_fn = lambda obs, dt: np.array([0]*4 + [0, 0, 0, 0, 0, 10.0] + [0]*20, dtype=np.float32)  # uid=5 PGREN
    frame["completed_tick"] += 16
    cmds2 = bridge.decide(frame, observer_row=row, model_player_id=0)
    assert abs(float(model.mac[-1][18]) - 0.35) < 1e-5
    assert any(c.get("opcode") == 3 and c.get("argument_symbol") == pgren_sym and c.get("actor_id") == 1 for c in cmds2)

    # Also check observer_row_to_fast_frame emits hq_upgrades & hq_phases cleanly!
    row_obs = dict(
        sample_completed_world_ticks=2000,
        entities=[],
        own_auxiliary=dict(
            resources=dict(manpower=200.0, fuel=50.0, munition=60.0),
            upgrades=["upgrade:407", "upgrade:166"],
            player_information=dict(domains=dict(
                player_view_v23={},
                own_technology={"available": True, "completed_upgrades": ["upgrade:2031776"], "battle_phase_researching": 3},
            )),
        ),
    )
    ff = observer_row_to_fast_frame(row_obs, {"model_player_id": 1, "model_team": 1, "enemy_player_id": 2, "enemy_team": 2})
    fmap = {(f["domain"], f["subject"], f["field"]): f["value"] for f in ff["facts"]}
    assert fmap.get(("hq_upgrades", "own", "heal")) is True
    assert fmap.get(("hq_upgrades", "own", "grenade")) is True
    assert fmap.get(("hq_phases", "own", "phase_2")) is True
    assert fmap.get(("hq_phases", "own", "researching")) == 3


def test_100pct_c_python_differential_and_nonzero_pt_scorer_parity():
    """100% (52/52 Macro + 48/48 Micro + 16/16 PT_SCORER + non-zero residual) C <-> Python differential parity!"""
    exe = LAB_DIR / "test_fidelity.exe"
    assert exe.exists(), "Build test_fidelity.exe before running pytest differential checks"
    with tempfile.TemporaryDirectory(dir=str(LAB_DIR)) as td:
        ckpt_path = Path(td) / "diff_ref.bin"
        out = subprocess.check_output([str(exe), "--dump-diff", str(ckpt_path)], cwd=str(LAB_DIR), text=True)
        line = next(ln for ln in out.splitlines() if ln.startswith("DIFF_JSON "))
        ref = json.loads(line[len("DIFF_JSON "):])

        dll_m = Coh2LiveLnnMoe(ckpt_path)
        try:
            c_x_mac = np.array(ref["x_mac"], dtype=np.float32)
            c_x_mic = np.array(ref["x_mic"], dtype=np.float32)
            c_pt0_pf = np.array(ref["pt0_pf"], dtype=np.float32)
            py_out_mac = dll_m.macro(c_x_mac, 2.0)
            py_out_mic = dll_m.micro(10, c_x_mic, 1.0)
            py_pt0_res = dll_m.score_point(10, c_pt0_pf)
            assert np.max(np.abs(py_out_mac - np.array(ref["out_mac"], dtype=np.float32))) < 1e-5
            assert np.max(np.abs(py_out_mic - np.array(ref["out_mic"], dtype=np.float32))) < 1e-5
            assert abs(py_pt0_res - float(ref["pt0_res"])) < 1e-5
            assert abs(py_pt0_res) > 1e-3  # Non-zero PT_SCORER actually active!

            # Run full LivePlayerViewAdapter with the EXACT SAME DLL checkpoint & frame!
            dll_m.reset()
            bridge = LivePlayerViewAdapter(dll_m)
            points, (hq0x, hq0z), (hq1x, hq1z) = _load_map_points("across_the_rhine_2v2.coh2map")
            for p in points:
                p["id"] = p["raw_idx"]
            hq_bp = bridge.fac_data["buildings"][0]["bp"]
            wsc_bp = bridge.fac_data["buildings"][2]["bp"]
            eng_bp = bridge.fac_data["units"][0]["sbps"]
            ger_pio_bp = bridge.opp_data["units"][0]["sbps"]
            pt9 = points[9]

            # Spy wrapper capturing exact 52+48 inputs while forwarding to real DLL
            cap_mac, cap_mic = [], []
            orig_mac, orig_mic = dll_m.macro, dll_m.micro

            def _wrap_mac(x, dt):
                cap_mac.append(x.copy())
                return orig_mac(x, dt)

            def _wrap_mic(sid, x, dt):
                cap_mic.append(x.copy())
                return orig_mic(sid, x, dt)

            dll_m.macro = _wrap_mac
            dll_m.micro = _wrap_mic

            cands = [
                dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[hq0x, hq0z]),
                dict(subject="entity:2", kind="entity", runtime_id=2, known_relation="own", blueprint=wsc_bp, position=[hq0x + 15.0, hq0z]),
                dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=eng_bp, position=[pt9["x"], pt9["z"]]),
                dict(subject="squad:20", kind="squad", runtime_id=20, known_relation="visible_foreign", blueprint=ger_pio_bp, position=[pt9["x"] + 20.0, pt9["z"]]),
            ]
            facts = [
                dict(domain="economy_population", subject="own_hud", field="manpower", value=310.0, knowledge="current"),
                dict(domain="economy_population", subject="own_hud", field="fuel", value=42.0, knowledge="current"),
                dict(domain="economy_population", subject="own_hud", field="munition", value=65.0, knowledge="current"),
                dict(domain="economy_population", subject="own_hud", field="manpower_income", value=260.0, knowledge="current"),
                dict(domain="economy_population", subject="own_hud", field="fuel_income", value=14.0, knowledge="current"),
                dict(domain="economy_population", subject="own_hud", field="munition_income", value=20.0, knowledge="current"),
                dict(domain="economy_population", subject="own_hud", field="population_used", value=4.0, knowledge="current"),
                dict(domain="objectives_supply", subject="public_vp:own_team", field="victory_points", value=450.0, knowledge="current"),
                dict(domain="objectives_supply", subject="public_vp:opposing_team", field="victory_points", value=400.0, knowledge="current"),
                dict(domain="unit_health", subject="squad:10", field="health_fraction", value=1.0, knowledge="current"),
                dict(domain="unit_members", subject="squad:10", field="remaining_models", value=4.0, knowledge="current"),
                dict(domain="unit_health", subject="squad:20", field="health_fraction", value=0.5, knowledge="current"),
                dict(domain="unit_members", subject="squad:20", field="remaining_models", value=2.0, knowledge="current"),
            ]
            for p in points:
                subj = f"point:{100 + p['raw_idx']}"
                cands.append(dict(subject=subj, kind="point", runtime_id=p["raw_idx"], known_relation="neutral",
                                  blueprint="victory_point" if p["kind"] == "victory" else ("fuel_point" if p["kind"] == "fuel" else ("munition_point" if p["kind"] == "munition" else "territory_point")),
                                  position=[p["x"], p["z"]]))
                facts.append(dict(domain="objectives_supply", subject=subj, field="kind", value=p["kind"], knowledge="current"))
                facts.append(dict(domain="objectives_supply", subject=subj, field="owner_team_relation", value="neutral", knowledge="current"))
                facts.append(dict(domain="objectives_supply", subject=subj, field="own_supply_available", value=False, knowledge="current"))
            row = {"own_auxiliary": {"player_information": {"domains": {
                "own_technology": {"available": True, "buildings": [
                    {"id": 1, "blueprint": hq_bp, "progress": 1.0},
                    {"id": 2, "blueprint": wsc_bp, "progress": 1.0},
                ]},
            }}}}
            bridge.decide(dict(completed_tick=1600, facts=facts, bindings=dict(candidates=cands, static_blueprints={})), observer_row=row)

            # 100% ALL 52/52 Macro dims match!
            py_mac = cap_mac[-1]
            for idx in range(MAC_IN):
                assert abs(float(py_mac[idx]) - float(c_x_mac[idx])) < 1e-3, f"Macro x[{idx}] mismatch: py={py_mac[idx]} c={c_x_mac[idx]}"
            # 100% ALL 48/48 Micro dims match (note x[4]=cover_val is 0.0 when cover_level fact omitted, matching C cell='.')!
            py_mic = cap_mic[-1]
            for idx in range(MIC_IN):
                assert abs(float(py_mic[idx]) - float(c_x_mic[idx])) < 1e-3, f"Micro x[{idx}] mismatch: py={py_mic[idx]} c={c_x_mic[idx]}"

            # Non-zero PT_SCORER point selection parity between C and Python!
            pt_py = bridge.pick_best_point(
                pt9["x"], pt9["z"], ORD_CAP_FUEL, points,
                [dict(x=pt9["x"] + 20.0, z=pt9["z"], retreating=False, hp_frac=0.5, members=2.0, members_known=True, vet=0.0, supp=0.0, spec=bridge.opp_data["units"][0])],
                lambda r: 0.5, Counter(), hq0x, hq0z, hq1x, hq1z, squad_id=10, vp_margin=(450.0 - 400.0) / 500.0,
            )
            assert pt_py is not None and pt_py["id"] == ref["pt_scored"]
        finally:
            dll_m.close()


def test_transactional_decide_rollback_and_empty_own_squads_prune():
    """Verify transactional decide() restores BOTH Python & C DLL state on mid-frame exception, and empty own_squads prunes DLL to 0!"""
    with tempfile.TemporaryDirectory(dir=str(LAB_DIR)) as td:
        ckpt = _write_temp_ckpt(Path(td) / "tx_test.bin", faction=0, n_params=97961)
        m = Coh2LiveLnnMoe(ckpt)
        try:
            bridge = LivePlayerViewAdapter(m)
            cons_bp = bridge.fac_data["units"][1]["sbps"]
            hq_bp = bridge.fac_data["buildings"][0]["bp"]
            # Populate DLL with 2 squads
            frame = dict(
                completed_tick=400,
                facts=[],
                bindings=dict(candidates=[
                    dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[0.0, 0.0]),
                    dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=cons_bp, position=[50.0, 0.0]),
                    dict(subject="squad:11", kind="squad", runtime_id=11, known_relation="own", blueprint=cons_bp, position=[60.0, 0.0]),
                ], static_blueprints={}),
            )
            bridge.decide(frame)
            assert m.squad_count() == 2

            # Snapshot BOTH DLL bytes & Python state, inject exception on 2nd micro call -> MUST rollback atomically!
            dll_before = m.save_state()
            tick_before = bridge.last_tick
            macro_tick_before = bridge.last_macro_tick
            calls = [0]
            orig_micro = m.micro

            def _boom_micro(sid, x, dt):
                calls[0] += 1
                if calls[0] == 2:
                    raise RuntimeError("injected mid-frame failure")
                return orig_micro(sid, x, dt)

            m.micro = _boom_micro
            frame2 = dict(completed_tick=432, facts=[], bindings=frame["bindings"])
            with pytest.raises(RuntimeError, match="injected mid-frame failure"):
                bridge.decide(frame2)
            m.micro = orig_micro
            assert m.save_state() == dll_before
            assert bridge.last_tick == tick_before and bridge.last_macro_tick == macro_tick_before

            # Empty own_squads (full wipe) MUST prune DLL squad_count() to 0!
            empty_frame = dict(completed_tick=464, facts=[], bindings=dict(candidates=[], static_blueprints={}))
            bridge.decide(empty_frame)
            assert m.squad_count() == 0
        finally:
            m.close()


def test_dll_lru_eviction_prune_and_zero_init_point_scorer():
    with tempfile.TemporaryDirectory(dir=str(LAB_DIR)) as td:
        ckpt = _write_temp_ckpt(Path(td) / "legacy_96472.bin", faction=0, n_params=96472)
        m = Coh2LiveLnnMoe(ckpt)
        try:
            x_a = np.ones(48, dtype=np.float32) * 0.5
            x_b = np.zeros(48, dtype=np.float32)
            out1_a = m.micro(1, x_a, 1.0).copy()
            pf = np.array([1, 0, 0, 1, 0.4, 0.3, 0.8, 1, 1, 0, 0.5, 0.2, -0.1, -0.3, 1, 0], dtype=np.float32)
            assert m.score_point(1, pf) == 0.0
            for sid in range(100, 250):
                if sid % 50 == 0:
                    m.micro(1, x_a, 1.0)
                m.micro(sid, x_b, 1.0)
            out1_hot = m.micro(1, x_a, 1.0)
            assert not np.allclose(out1_hot, out1_a, atol=1e-4)
            m.evict_squad(1)
            out1_reset = m.micro(1, x_a, 1.0)
            assert np.allclose(out1_reset, out1_a, atol=1e-6)
            m.micro(2, x_a, 1.0)
            m.prune_squads([2])
            out1_pruned = m.micro(1, x_a, 1.0)
            assert np.allclose(out1_pruned, out1_a, atol=1e-6)
        finally:
            m.close()


def test_ostheer_pioneer_repair_and_abandoned_foundation_resume():
    """Verify Ostheer Pioneers emit abilities:314 for damaged vehicle repair AND incomplete building resumption."""
    tbl = json.loads((LAB_DIR / "coh2_unit_table.json").read_text(encoding="utf-8"))
    ger = tbl["factions"]["german"]
    hq_bp = ger["buildings"][0]["bp"]
    t1_bp = ger["buildings"][1]["bp"]
    pio_bp = ger["units"][0]["sbps"]
    p4_bp = ger["units"][9]["sbps"]

    def _rep_out(sid, obs, dt):
        o = np.zeros(MIC_OUT, dtype=np.float32)
        o[ORD_SUPPORT_REP] = 10.0
        return o

    # 1. Vehicle repair by Ostheer Pioneer -> abilities:314 (soviet_repair_ability_mp per pioneer_squad_mp.rgd)
    bridge = LivePlayerViewAdapter(Spy(faction="german", mic_out_fn=_rep_out))
    bridge.available_symbols = {"abilities:314"}
    frame_veh = dict(
        completed_tick=1600,
        facts=[dict(domain="unit_health", subject="squad:20", field="health_fraction", value=0.50, knowledge="current")],
        bindings=dict(candidates=[
            dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[0.0, 0.0]),
            dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=pio_bp, position=[20.0, 0.0]),
            dict(subject="squad:20", kind="squad", runtime_id=20, known_relation="own", blueprint=p4_bp, position=[30.0, 0.0]),
        ], static_blueprints={}),
    )
    row_veh = {"own_auxiliary": {"player_information": {"domains": {
        "own_technology": {"available": True, "buildings": [{"id": 1, "blueprint": hq_bp, "progress": 1.0}]},
    }}}}
    cmds_veh = bridge.decide(frame_veh, observer_row=row_veh, model_player_id=0)
    rep_cmds = [c for c in cmds_veh if c.get("opcode") == 48 and c.get("argument_symbol") == "abilities:314"]
    assert len(rep_cmds) == 1 and rep_cmds[0]["actor_id"] == 10 and rep_cmds[0]["target_id"] == 20

    # 2. Resume abandoned incomplete Ostheer tech building foundation -> opcode=48 abilities:314 on building entity
    bridge_b = LivePlayerViewAdapter(Spy(faction="german"))
    bridge_b.available_symbols = {"abilities:314"}
    frame_b = dict(
        completed_tick=1600,
        facts=[],
        bindings=dict(candidates=[
            dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[0.0, 0.0]),
            dict(subject="entity:2", kind="entity", runtime_id=2, known_relation="own", blueprint=t1_bp, position=[15.0, 0.0]),
            dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=pio_bp, position=[12.0, 0.0]),
        ], static_blueprints={}),
    )
    row_b = {"own_auxiliary": {"player_information": {"domains": {
        "own_technology": {"available": True, "busy_actor_ids": [], "buildings": [
            {"id": 1, "blueprint": hq_bp, "progress": 1.0},
            {"id": 2, "blueprint": t1_bp, "progress": 0.4},
        ]},
    }}}}
    cmds_b = bridge_b.decide(frame_b, observer_row=row_b, model_player_id=0)
    res_cmds = [c for c in cmds_b if c.get("opcode") == 48 and c.get("target_kind") == "entity" and c.get("argument_symbol") == "abilities:314"]
    assert len(res_cmds) == 1 and res_cmds[0]["actor_id"] == 10 and res_cmds[0]["target_id"] == 2


def test_ostheer_private_scar_adaptation_and_aux_binding_roundtrip():
    """Verify _adapt_scar_for_faction on the REAL concatenated SCAR and Ostheer controlled_resources binding roundtrip."""
    import hashlib
    import sys

    repo_root = str(LAB_DIR.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from combat_rebuild import backend_silent_v1
    from fresh_start_20261006_trial.evaluation import controlled_resources as cr
    from fresh_start_20261006_trial.evaluation.ai_collection_scar_v84 import compose_ai_collection_scar
    from fresh_start_20261006_trial.evaluation.human_normal_selection_api_v75 import normal_selection_scar

    orig_b = backend_silent_v1.previous.previous.original
    code, tc = orig_b.CODE, orig_b.TOOLCHAIN
    combined = (code / "scar/public_vp_probe_v2/promoter_trial_combined.scar").read_text(encoding="utf-8")
    combined += "\n" + (tc / "game_overlay/CoH2/Data/scar/promoter_full_action_extension.scar").read_text(encoding="utf-8")
    for rel in (
        "scar/tech_construction_v4.scar",
        "scar/own_battle_metrics_v2.scar",
        "scar/recovery_commander_v16.scar",
        "scar/production_recovery_v1.scar",
        "scar/player_view_v74.scar",
        "scar/human_ui_selection_v66.scar",
        "scar/human_aux_error_v71.scar",
    ):
        combined += "\n" + (code / rel).read_text(encoding="utf-8")
    combined += "\n" + Path(orig_b.__file__).with_name("runtime_observation.scar").read_text(encoding="utf-8")
    combined += "\n" + normal_selection_scar()
    combined, _ = compose_ai_collection_scar(combined, collection_only=False)
    costs_s, _ = backend_silent_v1.previous.extension()
    full_scar = combined + "\n" + backend_silent_v1.previous.previous.EXTENSION.read_text(encoding="utf-8") + "\n" + costs_s + "\n" + _OWN_UPGRADES_SCAR

    # Soviet path MUST stay byte-identical
    assert _adapt_scar_for_faction(full_scar, "soviet") == full_scar

    # Ostheer path MUST adapt all 7 race checks, producers, and tech(player) cleanly
    ger_scar = _adapt_scar_for_faction(full_scar, "german")
    assert 'string.lower(race) ~= "soviet"' not in ger_scar
    assert "Player_GetRaceName(player)~='soviet'" not in ger_scar
    assert '";aux_resource_player_race=soviet;' not in ger_scar
    assert ger_scar.count('string.lower(race) ~= "german"') == 2
    assert ger_scar.count("Player_GetRaceName(player)~='german'") == 4
    assert ger_scar.count('";aux_resource_player_race=german;') == 1
    assert "german_hq_mp=true,bereich_festung_mp=true,dolch_aktionen_mp=true,hintere_panzerwerk_mp=true,schweres_kriegswerk_mp=true" in ger_scar
    assert "bp=='pioneer_squad_mp'" in ger_scar
    assert "Entity_HasUpgrade,hq_ent,ubp" in ger_scar

    # Ostheer controlled_resources._parse_auxiliary + validate_binding integrity roundtrip
    info_json = json.dumps({"schema": cr.INFORMATION_SCHEMA, "player_id": 1000, "game_time": 12.5, "domains": {}}).encode("utf-8")
    wire_fields = {
        "observer_id": "1000", "aux_observer_id": "1000", "aux_resource_player_id": "1000",
        "aux_resource_request_observer_id": "1000", "aux_available": "1", "aux_resource_available": "1",
        "aux_resource_producer_version": cr.PRODUCER, "aux_resource_owner_mode": cr.MODE,
        "aux_resource_player_race": "german", "aux_resource_player_is_ai": "0",
        "aux_resource_player_is_human": "1", "aux_resource_player_ai_enabled": "0",
        "aux_resource_callback_token": "tok_test_ger", "aux_resource_callback_sequence": "7",
        "aux_game_time": "12.5", "aux_resource_callback_game_time": "12.5",
        "aux_resource_balance_getter": "Player_GetResource",
        "aux_resource_income_getter": "Player_GetResourceRate",
        "aux_resource_clock_getter": "World_GetGameTime",
        "aux_resource_clock_units": "game_seconds",
        "aux_resource_income_units": "resource_per_game_second",
        "aux_resource_income_semantics": "engine_Player_GetResourceRate_not_independently_upkeep_adjusted",
        "aux_resource_income_units_source": "local_official_BIA_ScarFunctions_API_Player_GetResourceRate_per_second",
        "aux_manpower": "300", "aux_munition": "40", "aux_fuel": "25",
        "aux_manpower_rate": "4.5", "aux_munition_rate": "0.5", "aux_fuel_rate": "0.3",
        "aux_squads": "", "aux_squad_count": "0", "aux_entity_visibility_verified": "1",
        "aux_visible_entities": "", "aux_visible_squads": "",
        "aux_resource_population_available": "1", "aux_resource_population_used": "4", "aux_resource_population_cap": "100",
        "aux_information_schema": cr.INFORMATION_SCHEMA, "aux_information_hex": info_json.hex(),
    }
    ger_msg = ";".join(f"{k}={v}" for k, v in wire_fields.items()) + ";"
    orig_parse = cr._parse_auxiliary
    cr._parse_auxiliary = _make_ostheer_parse_auxiliary(cr, orig_parse)
    try:
        aux = cr.parse_auxiliary(
            ger_msg, owner=1000, expected_token="tok_test_ger", ack_sequence=7, ack_status="ok",
            request_points_payload="0.0,0.0,0.0", command_path="cmd.txt", ack_path="ack.txt",
        )
        assert aux["resource_player_race"] == "german"
        assert aux["resource_source"]["ack_message"] == ger_msg
        assert aux["resource_source"]["ack_message_sha256"] == hashlib.sha256(ger_msg.encode()).hexdigest()
        cr.validate_binding(aux, 1000)
        # Reject Soviet wire ACK when in Ostheer mode
        with pytest.raises(ValueError, match="Ostheer"):
            cr.parse_auxiliary(
                ger_msg.replace(";aux_resource_player_race=german;", ";aux_resource_player_race=soviet;"),
                owner=1000, expected_token="tok_test_ger", ack_sequence=7, ack_status="ok",
                request_points_payload="0.0,0.0,0.0", command_path="cmd.txt", ack_path="ack.txt",
            )
        # Reject wrong player owner even when faction matches
        with pytest.raises(ValueError, match="owner"):
            cr.parse_auxiliary(
                ger_msg, owner=2000, expected_token="tok_test_ger", ack_sequence=7, ack_status="ok",
                request_points_payload="0.0,0.0,0.0", command_path="cmd.txt", ack_path="ack.txt",
            )
    finally:
        cr._parse_auxiliary = orig_parse
    # Restored Soviet parser MUST accept Soviet and reject German
    sov_msg = ger_msg.replace(";aux_resource_player_race=german;", ";aux_resource_player_race=soviet;")
    aux_s = cr.parse_auxiliary(
        sov_msg, owner=1000, expected_token="tok_test_ger", ack_sequence=7, ack_status="ok",
        request_points_payload="0.0,0.0,0.0", command_path="cmd.txt", ack_path="ack.txt",
    )
    assert aux_s["resource_player_race"] == "soviet"
    with pytest.raises(ValueError, match="Soviet"):
        cr.parse_auxiliary(
            ger_msg, owner=1000, expected_token="tok_test_ger", ack_sequence=7, ack_status="ok",
            request_points_payload="0.0,0.0,0.0", command_path="cmd.txt", ack_path="ack.txt",
        )


def test_ostheer_medic_bunker_full_state_machine_and_no_saving_heal_trap():
    """Verify full Ostheer healing flow: ebps:1488 build -> bunker_mp complete -> upgrade:129 -> hq_heal observed -> saving_heal clears."""
    tbl = json.loads((LAB_DIR / "coh2_unit_table.json").read_text(encoding="utf-8"))
    ger = tbl["factions"]["german"]
    hq_bp = ger["buildings"][0]["bp"]
    t1_bp = ger["buildings"][1]["bp"]
    pio_bp = ger["units"][0]["sbps"]
    gren_bp = ger["units"][1]["sbps"]
    bunk_bp = "ebps/races/german/buildings/defensive_structure/bunker/bunker_mp.rgd"

    bridge = LivePlayerViewAdapter(Spy(faction="german"))
    bridge.available_symbols = {"ebps:1488", "upgrade:129", "upgrade:133"}

    # Step 1: t=200s, 100 MP, 65 Muni, no bunker yet -> saving_heal=True (saving 150 MP for bunker)
    frame = dict(
        completed_tick=1600,
        facts=[
            dict(domain="economy_population", subject="own_hud", field="manpower", value=100.0, knowledge="current"),
            dict(domain="economy_population", subject="own_hud", field="munition", value=65.0, knowledge="current"),
        ],
        bindings=dict(candidates=[
            dict(subject="entity:1", kind="entity", runtime_id=1, known_relation="own", blueprint=hq_bp, position=[0.0, 0.0]),
            dict(subject="entity:2", kind="entity", runtime_id=2, known_relation="own", blueprint=t1_bp, position=[15.0, 0.0]),
            dict(subject="squad:10", kind="squad", runtime_id=10, known_relation="own", blueprint=pio_bp, position=[8.0, 0.0]),
            dict(subject="squad:11", kind="squad", runtime_id=11, known_relation="own", blueprint=gren_bp, position=[40.0, 0.0]),
            dict(subject="squad:12", kind="squad", runtime_id=12, known_relation="own", blueprint=gren_bp, position=[45.0, 0.0]),
            dict(subject="squad:13", kind="squad", runtime_id=13, known_relation="own", blueprint=gren_bp, position=[50.0, 0.0]),
        ], static_blueprints={}),
    )
    row = {"own_auxiliary": {"player_information": {"domains": {
        "own_technology": {"available": True, "buildings": [
            {"id": 1, "blueprint": hq_bp, "progress": 1.0},
            {"id": 2, "blueprint": t1_bp, "progress": 1.0},
        ], "proposals": [
            {"actor_id": 10, "blueprint": "bunker_mp", "position": [12.0, 4.0], "direction": 0, "legal": True},
        ]},
    }}}}
    bridge.decide(frame, observer_row=row, model_player_id=0)
    assert bridge.saving_heal_mp is True

    # Step 2: MP rises to 180 -> Pioneer builds bunker_mp (opcode=79, ebps:1488)
    frame["completed_tick"] += 16
    frame["facts"][0]["value"] = 180.0
    cmds_b = bridge.decide(frame, observer_row=row, model_player_id=0)
    b_cmds = [c for c in cmds_b if c.get("opcode") == 79 and c.get("argument_symbol") == "ebps:1488"]
    assert len(b_cmds) == 1 and b_cmds[0]["actor_id"] == 10
    assert bridge.build_lock_tier.get(10) == 99

    # Step 3: bunker_mp observed complete (entity:3, progress=1.0) -> lock releases, upgrade:129 emitted on entity:3, saving_heal clears!
    frame["completed_tick"] += 16
    frame["facts"][0]["value"] = 80.0
    frame["bindings"]["candidates"].append(dict(subject="entity:3", kind="entity", runtime_id=3, known_relation="own", blueprint=bunk_bp, position=[12.0, 4.0]))
    row["own_auxiliary"]["player_information"]["domains"]["own_technology"]["buildings"].append({"id": 3, "blueprint": bunk_bp, "progress": 1.0})
    row["own_auxiliary"]["player_information"]["domains"]["own_technology"]["proposals"] = []
    cmds_u = bridge.decide(frame, observer_row=row, model_player_id=0)
    u_cmds = [c for c in cmds_u if c.get("opcode") == 15 and c.get("argument_symbol") == "upgrade:129"]
    assert len(u_cmds) == 1 and u_cmds[0]["actor_id"] == 3
    assert 10 not in bridge.build_lock_tier
    assert bridge.saving_heal_mp is False

    # Step 4: hq_upgrades.heal observed True -> rem_muni unblocks Grenadier MG42 LMG (upgrade:133) at 65 Muni!
    frame["completed_tick"] += 16
    frame["facts"].append(dict(domain="hq_upgrades", subject="own", field="heal", value=True, knowledge="current"))
    cmds_w = bridge.decide(frame, observer_row=row, model_player_id=0)
    assert bridge.hq_heal_ordered is True
    assert any(c.get("opcode") == 45 and c.get("argument_symbol") == "upgrade:133" for c in cmds_w)

    # Step 5: Fail-safe when ebps:1488 unavailable -> MUST NOT trap saving_heal or reserve Muni!
    bridge_nf = LivePlayerViewAdapter(Spy(faction="german"))
    bridge_nf.available_symbols = {"upgrade:133"}  # no ebps:1488 / upgrade:129
    frame_nf = dict(completed_tick=1600, facts=[
        dict(domain="economy_population", subject="own_hud", field="manpower", value=100.0, knowledge="current"),
        dict(domain="economy_population", subject="own_hud", field="munition", value=65.0, knowledge="current"),
    ], bindings=dict(candidates=frame["bindings"]["candidates"][:6], static_blueprints={}))
    cmds_nf = bridge_nf.decide(frame_nf, observer_row=row, model_player_id=0)
    assert bridge_nf.saving_heal_mp is False
    assert any(c.get("opcode") == 45 and c.get("argument_symbol") == "upgrade:133" for c in cmds_nf)
