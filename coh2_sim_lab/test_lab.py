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


def test_t3_construction_and_no_phantom_retreat() -> None:
    """Regression guard for v6.6 fixes: T3 motorpool_mp must not be vetoed & healthy squads under fire must not phantom-retreat."""
    repo = LAB_DIR.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from live_bridge import observer_row_to_fast_frame

    ckpt = LAB_DIR / "checkpoints" / "soviet_lnn_moe.bin"
    assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
    roles = dict(model_player_id=1000, model_player_index=1, model_team=1, enemy_player_id=1001, enemy_team=2)
    row = dict(
        seq=50,
        sample_completed_world_ticks=3600,
        entities=[
            dict(id=10, owner_id=1000, x=150.0, y=0.0, z=-100.0, visible=True),
            dict(id=11, owner_id=1000, x=140.0, y=0.0, z=-95.0, visible=True),
            dict(id=201, owner_id=1001, x=12.0, y=0.0, z=-12.0, visible=True),
            dict(id=202, owner_id=1001, x=-5.0, y=0.0, z=-5.0, visible=True),
        ],
        own_auxiliary=dict(
            observer_player_id=1000,
            game_time=450.0,
            resources=dict(manpower=240.0, fuel=78.0, munition=60.0),
            resource_income_rates=dict(manpower=240.0, fuel=15.0, munition=25.0),
            resource_population=dict(used=42.0, cap=100.0),
            visible_entity_ids=[201, 202],
            squads=[
                dict(id=101, position=[145.0, 0.0, -98.0], entity_ids=[1001, 1002, 1003, 1004]),
                dict(id=102, position=[135.0, 0.0, -92.0], entity_ids=[1005, 1006, 1007, 1008]),
                dict(id=103, position=[20.0, 0.0, -20.0], entity_ids=[1011, 1012, 1013, 1014, 1015, 1016]),
                dict(id=104, position=[25.0, 0.0, -18.0], entity_ids=[1021, 1022, 1023, 1024]),
                dict(id=105, position=[18.0, 0.0, -15.0], entity_ids=[1031, 1032]),
                dict(id=106, position=[35.0, 0.0, -25.0], entity_ids=[1041, 1042, 1043, 1044]),
                dict(id=107, position=[45.0, 0.0, -30.0], entity_ids=[1051, 1052, 1053, 1054]),
                dict(id=108, position=[30.0, 0.0, -22.0], entity_ids=[1061, 1062]),  # wounded ZiS-3: MUST NEVER get opcode=54!
            ],
            visible_squads=[
                dict(id=301, visible_entity_ids=[201]),
                dict(id=302, visible_entity_ids=[202]),
            ],
            player_information=dict(domains=dict(
                public_vp=dict(own_team_id=0, teams=[
                    dict(team_id=0, available=True, tickets=420),
                    dict(team_id=1, available=True, tickets=410),
                ]),
                player_view_v23=dict(
                    own_buildings=[
                        dict(actor_id=10, blueprint="ebps/races/soviet/buildings/base_building/hq_mp.rgd"),
                        dict(actor_id=11, blueprint="ebps/races/soviet/buildings/base_building/weapon_support_center_mp.rgd"),
                    ],
                    own_squads=[
                        dict(id=101, blueprint="sbps/races/soviet/soldiers/engineer_squad/combat_engineer_squad_mp.rgd", ui_health_fraction=1.0, veterancy_rank=0, cover_level=0, in_building=False, pinned=False, suppressed=False, retreating=False, under_attack=False),
                        dict(id=102, blueprint="sbps/races/soviet/soldiers/engineer_squad/combat_engineer_squad_mp.rgd", ui_health_fraction=1.0, veterancy_rank=0, cover_level=0, in_building=False, pinned=False, suppressed=False, retreating=False, under_attack=False),
                        dict(id=103, blueprint="sbps/races/soviet/soldiers/conscript_squad/conscript_squad_mp.rgd", ui_health_fraction=1.0, veterancy_rank=0, cover_level=0, in_building=False, pinned=False, suppressed=False, retreating=False, under_attack=True),
                        dict(id=104, blueprint="sbps/races/soviet/soldiers/conscript_squad/conscript_squad_mp.rgd", ui_health_fraction=0.65, veterancy_rank=0, cover_level=0, in_building=False, pinned=False, suppressed=False, retreating=False, under_attack=True),
                        dict(id=105, blueprint="sbps/races/soviet/soldiers/conscript_squad/conscript_squad_mp.rgd", ui_health_fraction=0.25, veterancy_rank=0, cover_level=0, in_building=False, pinned=False, suppressed=True, retreating=False, under_attack=True),
                        dict(id=106, blueprint="sbps/races/soviet/weapons/m1910_maxim_heavy_machine_gun_squad/m1910_maxim_heavy_machine_gun_squad_mp.rgd", ui_health_fraction=1.0, veterancy_rank=0, cover_level=0, in_building=False, pinned=False, suppressed=False, retreating=False, under_attack=False),
                        dict(id=107, blueprint="sbps/races/soviet/weapons/m1942_zis-3_76mm_at_gun_squad/m1942_zis-3_76mm_at_gun_squad_mp.rgd", ui_health_fraction=1.0, veterancy_rank=0, cover_level=0, in_building=False, pinned=False, suppressed=False, retreating=False, under_attack=False),
                        dict(id=108, blueprint="sbps/races/soviet/weapons/m1942_zis-3_76mm_at_gun_squad/m1942_zis-3_76mm_at_gun_squad_mp.rgd", ui_health_fraction=0.25, veterancy_rank=0, cover_level=0, in_building=False, pinned=False, suppressed=False, retreating=False, under_attack=True),
                    ],
                    visible_foreign_squads=[
                        dict(id=301, blueprint="sbps/races/german/soldiers/grenadier_squad/grenadier_squad_mp.rgd", ui_health_fraction=1.0),
                        dict(id=302, blueprint="sbps/races/german/vehicles/scoutcar_sdkfz222_mp.rgd", ui_health_fraction=1.0),
                    ],
                    public_points=[dict(key="vp_0", runtime_entity_id=500, kind="victory", position=[0.0, 0.0],
                                        current_ownership_available=True, current_ownership_scope="player",
                                        current_player_owner_available=True, current_owner_id=1001)],
                ),
                own_production=dict(available=True, queues=[], candidates=[]),
                own_technology=dict(
                    available=True, busy_actor_ids=[],
                    buildings=[
                        dict(id=10, blueprint="hq_mp", progress=1.0, position=[150.0, -100.0]),
                        dict(id=11, blueprint="weapon_support_center_mp", progress=1.0, position=[140.0, -95.0]),
                    ],
                    proposals=[dict(actor_id=101, blueprint="motorpool_mp", position=[135.0, -90.0], direction=0, legal=True)],
                ),
            )),
        ),
    )
    frame = observer_row_to_fast_frame(row, roles)
    m = Coh2LiveLnnMoe(ckpt)
    ad = LivePlayerViewAdapter(m)
    ad.available_symbols = {"ebps:1618", "ebps:1620", "ebps:1622", "sbps:104", "sbps:108", "sbps:112", "sbps:116", "sbps:176"}
    cmds_all: list[dict] = []
    # Run 3 ticks so per-tick micro cap (3 orders/tick) covers all 7 squads
    for step in range(3):
        frame["completed_tick"] = 3600 + step * 16
        cmds_all.extend(ad.decide(frame, observer_row=row, model_player_id=1000))
    m.close()

    assert any(c["opcode"] == 79 and c.get("argument_symbol") == "ebps:1618" for c in cmds_all), (
        f"T3 motorpool_mp construct (opcode=79, ebps:1618) was NOT emitted: {cmds_all}"
    )
    retreats = {c["actor_id"] for c in cmds_all if c["opcode"] == 54}
    assert 103 not in retreats, f"Full-HP 6/6 Conscript phantom-retreated under fire! retreats={retreats}"
    assert 104 not in retreats, f"Healthy 4/6 Conscript phantom-retreated under fire! retreats={retreats}"
    assert 105 in retreats, f"Near-wipe 2/6 Conscript failed to retreat! retreats={retreats}"
    assert 108 not in retreats, f"ZiS-3 AT gun received illegal opcode=54 retreat! retreats={retreats}"
    assert any(c["actor_id"] == 108 and c["opcode"] == 38 for c in cmds_all), (
        f"Wounded ZiS-3 AT gun did not pull back via opcode=38: {[c for c in cmds_all if c['actor_id'] == 108]}"
    )
    print("[PASS] Live-bridge T3 motorpool_mp, AT-gun no-T-retreat & anti-phantom-retreat regression verified")


if __name__ == "__main__":
    test_maps()
    test_unit_table()
    test_commander_opcode86()
    test_fast_direct_frame_and_fow()
    test_dll_and_checkpoints()
    test_t3_construction_and_no_phantom_retreat()
    print("[ALL TESTS PASSED]")
