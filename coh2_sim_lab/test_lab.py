"""Automated verification suite for coh2_sim_lab (maps, unit tables, C11 DLL, live bridge)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))
from live_bridge import Coh2LiveLnnMoe, LivePlayerViewAdapter, MAC_IN, MIC_IN, MAC_OUT, MIC_OUT


def test_maps() -> None:
    maps = sorted((LAB_DIR / "maps").glob("*.coh2map"))
    assert len(maps) == 5, f"Expected 5 extracted maps, got {len(maps)}"
    for mp in maps:
        lines = mp.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("COH2MAP v1 "), f"Bad header in {mp.name}"
        pts = [ln for ln in lines if ln.startswith("PT ")]
        vps = [ln for ln in pts if ln.split()[2] == "3"]
        edges = [ln for ln in lines if ln.startswith("EDGE ")]
        assert len(pts) >= 15 and len(vps) == 3 and len(edges) >= 30, f"Incomplete map geometry in {mp.name}"
    print(f"[PASS] Maps verified ({len(maps)} real MPScenarios.sga maps)")


def test_unit_table() -> None:
    data = json.loads((LAB_DIR / "coh2_unit_table.json").read_text(encoding="utf-8"))
    for fac in ("soviet", "german"):
        f = data["factions"][fac]
        assert len(f["buildings"]) == 5
        assert len(f["units"]) == 15, f"Expected 15 units (12 core + 3 commander), got {len(f['units'])}"
        assert all(u["symbol"].startswith("sbps:") for u in f["units"])
        assert all(u["dmg"] > 0 and u["speed"] >= 3.0 for u in f["units"])
    diffs = {d["name"]: d for d in data["ai_difficulties"]}
    assert (diffs["ULTRA"]["mp_mult"] > diffs["EXPERT"]["mp_mult"] > diffs["HARD"]["mp_mult"]
            > diffs["STANDARD"]["mp_mult"] > diffs["EASY"]["mp_mult"])
    assert diffs["ULTRA"]["fuel_mult"] == diffs["EXPERT"]["fuel_mult"] * 2.0
    print("[PASS] Soviet & Ostheer unit/building/Commander/ULTRA AI-difficulty tables verified")


def test_commander_opcode86() -> None:
    repo = LAB_DIR.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from combat_rebuild.actions import DECODER, CANONICAL

    ctx = CANONICAL.ActionContext(
        player_id=1000, player_index=1, own_squads=frozenset(), own_entities=frozenset(),
        visible_squads=frozenset(), visible_entities=frozenset(),
        blueprint_paths={
            "abilities:351": "abilities/soviet/timed_ability/throw_away_hack_ui/cmd_guard_troops.rgd",
            "abilities:346": "abilities/soviet/timed_ability/throw_away_hack_ui/cmd_120mm_mortar_crew.rgd",
        },
    )
    for sym in ("abilities:351", "abilities:346"):
        act = DECODER.decode_policy_action(
            opcode=86, player_id=1000, actor_kind="player", actor_id=1000,
            target_kind="position", target_id=None, position=[12.0, 0.0, -8.0],
            blueprint_symbol=sym, direction_bin=None, queued=False, count=1,
        )
        cmd_name, fields = CANONICAL.compile_action(act, ctx)
        assert cmd_name == "FULL_PLAYER_ABILITY_POSITION", f"Unexpected route: {cmd_name}"
        assert fields["blueprint"].endswith(".rgd")
    print("[PASS] Live Commander opcode=86 (Guards Rifle abilities:351 & HM-120 abilities:346) verified")


def test_fast_direct_frame_and_fow() -> None:
    repo = LAB_DIR.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from live_bridge import observer_row_to_fast_frame

    roles = dict(model_player_id=1000, model_player_index=1, model_team=1, enemy_player_id=1001, enemy_team=2)
    row = dict(
        seq=5,
        sample_completed_world_ticks=120,
        entities=[
            dict(id=10, owner_id=1000, x=150.0, y=0.0, z=10.0, visible=True),
            dict(id=201, owner_id=1001, x=20.0, y=0.0, z=-5.0, visible=True),
            dict(id=202, owner_id=1001, x=-120.0, y=0.0, z=50.0, visible=False),  # HIDDEN! Must NOT leak!
        ],
        own_auxiliary=dict(
            observer_player_id=1000,
            game_time=15.0,
            resources=dict(manpower=400.0, fuel=25.0, munition=60.0),
            resource_income_rates=dict(manpower=270.0, fuel=14.0, munition=20.0),
            resource_population=dict(used=12.0, cap=100.0),
            visible_entity_ids=[201],
            squads=[dict(id=100, position=[140.0, 0.0, 12.0], entity_ids=[101, 102, 103, 104])],
            visible_squads=[
                dict(id=300, visible_entity_ids=[201]),
                dict(id=301, visible_entity_ids=[202]),  # hidden entity -> must be excluded!
            ],
            player_information=dict(domains=dict(
                public_vp=dict(own_team_id=0, teams=[
                    dict(team_id=0, available=True, tickets=495),
                    dict(team_id=1, available=True, tickets=480),
                ]),
                player_view_v23=dict(
                    own_buildings=[dict(actor_id=10, blueprint="ebps/races/soviet/buildings/base_building/hq_mp.rgd")],
                    own_squads=[dict(id=100, blueprint="sbps/races/soviet/soldiers/engineer_squad/combat_engineer_squad_mp.rgd",
                                     ui_health_fraction=0.9, veterancy_rank=1, cover_level=2,
                                     in_building=False, pinned=False, suppressed=False, retreating=False)],
                    visible_foreign_squads=[dict(id=300, blueprint="sbps/races/german/vehicles/panzer_iv_sdkfz_161_mp.rgd", ui_health_fraction=0.8)],
                    public_points=[dict(key="vp_0", runtime_entity_id=500, kind="victory", position=[0.0, 0.0],
                                        current_ownership_available=True, current_ownership_scope="player",
                                        current_player_owner_available=True, current_owner_id=None)],
                ),
                own_production=dict(available=True, commander=dict(
                    activation_observed=True, command_points=2.5, t34_85_unlocked=True,
                ), candidates=[dict(
                    kind="callin", native_can_cast=True, symbol="sbps:139",
                    ability_symbol="abilities:351", position=[145.0, 10.0],
                )]),
                own_technology=dict(available=True, busy_actor_ids=[], buildings=[], proposals=[]),
            )),
        ),
    )
    frame = observer_row_to_fast_frame(row, roles)
    cands = frame["bindings"]["candidates"]
    foreign_ids = [c["runtime_id"] for c in cands if c["known_relation"] == "visible_foreign"]
    assert foreign_ids == [300], f"FOW leak or missing visible squad: {foreign_ids}"
    ckpt = LAB_DIR / "checkpoints" / "soviet_lnn_moe.bin"
    if ckpt.exists():
        m = Coh2LiveLnnMoe(ckpt)
        ad = LivePlayerViewAdapter(m)
        cmds = ad.decide(frame, observer_row=row, model_player_id=1000)
        assert isinstance(cmds, list) and ad.commander_activations_seen == 1 and ad.max_cp_seen == 2.5
        m.close()
    print("[PASS] Low-latency observer_row_to_fast_frame + strict FOW filter + Commander runtime verified")


def test_dll_and_checkpoints() -> None:
    for name, expected_fac in (("soviet_lnn_moe.bin", "soviet"), ("ostheer_lnn_moe.bin", "german")):
        ckpt = LAB_DIR / "checkpoints" / name
        assert ckpt.exists(), f"Missing trained checkpoint: {ckpt}"
        m = Coh2LiveLnnMoe(ckpt)
        info = m.info()
        assert info["faction"] == expected_fac, f"Wrong faction in {name}: {info}"
        assert info["stage"] >= 1, f"{name} has not yet completed Tier 0 (Easy AI): {info}"
        xm = np.zeros(MAC_IN, dtype=np.float32)
        ym1 = m.macro(xm, 2.0)
        assert ym1.shape == (MAC_OUT,) and np.isfinite(ym1).all()
        xs = np.zeros(MIC_IN, dtype=np.float32)
        ys1 = m.micro(1001, xs, 1.0)
        assert ys1.shape == (MIC_OUT,) and np.isfinite(ys1).all()
        # Determinism check after reset
        m.reset()
        ym2 = m.macro(xm, 2.0)
        assert np.allclose(ym1, ym2, atol=1e-6), f"Non-deterministic inference in {name}"
        m.close()
        print(f"[PASS] C11 DLL + {name} verified: {info}")


if __name__ == "__main__":
    test_maps()
    test_unit_table()
    test_commander_opcode86()
    test_fast_direct_frame_and_fow()
    test_dll_and_checkpoints()
    print("[ALL TESTS PASSED]")
