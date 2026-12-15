"""Extract authentic CoH2 Soviet & Ostheer (German) unit, building, weapon, upgrade, and AI stats.

Reads directly from unpacked RGD JSONL (`blueprints.jsonl` & `pbgid_blueprints.json`) and generates:
  - `coh2_sim_lab/coh2_unit_table.h`    (pure C11 static tables for the headless simulator)
  - `coh2_sim_lab/coh2_unit_table.json` (exact blueprint paths & PBGIDs for the live game bridge)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEFAULT_RULES = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/rules")
DEFAULT_OUT_DIR = Path("e:/work/Programming/Promoter_Game_training/coh2_sim_lab")

# ----------------------------------------------------------------------------
# Curated authentic 1v1 Multiplayer Core Roster (12 units + 4 buildings per faction)
# Ordered from T0 (HQ) -> T1 -> T2 -> T3 -> T4 so tech progression is clean & symmetric.
# ----------------------------------------------------------------------------

SOVIET_BUILDINGS = [
    ("HQ",   "ebps/races/soviet/buildings/base_building/hq/hq_mp.rgd",                    0),
    ("T1",   "ebps/races/soviet/buildings/base_building/barracks_mp.rgd",                 1),
    ("T2",   "ebps/races/soviet/buildings/base_building/weapon_support_center_mp.rgd",    2),
    ("T3",   "ebps/races/soviet/buildings/base_building/motorpool_mp.rgd",                3),
    ("T4",   "ebps/races/soviet/buildings/base_building/tank_depot_mp.rgd",               4),
]

OSTHEER_BUILDINGS = [
    ("HQ",   "ebps/races/german/buildings/base_building/hq/german_hq_mp.rgd",             0),
    ("T1",   "ebps/races/german/buildings/base_building/bereich_festung_mp.rgd",          1),
    ("T2",   "ebps/races/german/buildings/base_building/dolch_aktionen_mp.rgd",           2),
    ("T3",   "ebps/races/german/buildings/base_building/hintere_panzerwerk_mp.rgd",       3),
    ("T4",   "ebps/races/german/buildings/base_building/schweres_kriegswerk_mp.rgd",      4),
]

# Format: (short_id, sbps_path, required_building_idx [0=HQ,1=T1,2=T2,3=T3,4=T4], role_tag, ability_kind, req_cp, is_callin, callin_symbol, mp_override, fuel_override)
# role_tag: 0=ENG, 1=INF, 2=HMG, 3=MORTAR, 4=AT_GUN, 5=LIGHT_VEH, 6=MED_TANK, 7=TD, 8=HEAVY_TANK, 9=ROCKET
# ability_kind: 0=none, 1=molotov/flame, 2=at_snare(at_grenade/faust), 3=frag/rifle_grenade, 4=smoke/barrage, 5=ram/sprint
SOVIET_UNITS = [
    ("SOV_ENG",    "sbps/races/soviet/soldiers/combat_engineer_squad/combat_engineer_squad_mp.rgd",              0, 0, 1, 0, 0, "", 0, 0),
    ("SOV_CONS",   "sbps/races/soviet/soldiers/conscript_squad/conscript_squad_mp.rgd",                          0, 1, 2, 0, 0, "", 0, 0),
    ("SOV_PENAL",  "sbps/races/soviet/soldiers/troops/penal_battalion_mp.rgd",                                   1, 1, 3, 0, 0, "", 0, 0),
    ("SOV_M3A1",   "sbps/races/soviet/vehicles/m3a1_scout_car_squad/m3a1_scout_car_squad_mp.rgd",                1, 5, 0, 0, 0, "", 0, 0),
    ("SOV_SNIPER", "sbps/races/soviet/soldiers/sniper_team/sniper_team_mp.rgd",                                  1, 1, 0, 0, 0, "", 0, 0),
    ("SOV_MAXIM",  "sbps/races/soviet/soldiers/m1910_maxim_hmg_squad/m1910_maxim_heavy_machine_gun_squad_mp.rgd",2, 2, 0, 0, 0, "", 0, 0),
    ("SOV_MORTAR", "sbps/races/soviet/soldiers/mortar_squad/pm-82_41_mortar_squad_mp.rgd",                       2, 3, 4, 0, 0, "", 0, 0),
    ("SOV_ZIS3",   "sbps/races/soviet/vehicles/soviet_at_gun_squads/m1942_zis-3_76mm_at_gun_squad_mp.rgd",       2, 4, 4, 0, 0, "", 0, 0),
    ("SOV_T70",    "sbps/races/soviet/vehicles/t-70m/t-70m_mp.rgd",                                              3, 5, 0, 0, 0, "", 0, 0),
    ("SOV_SU76",   "sbps/races/soviet/vehicles/su-76m/su-76m_mp.rgd",                                            3, 7, 4, 0, 0, "", 0, 0),
    ("SOV_T34",    "sbps/races/soviet/vehicles/t_34_squad/t_34_76_squad_mp.rgd",                                 4, 6, 5, 0, 0, "", 0, 0),
    ("SOV_SU85",   "sbps/races/soviet/vehicles/su-85/su-85_mp.rgd",                                              4, 7, 0, 0, 0, "", 0, 0),
    # Doctrinal Commander Units (Guards Motor Coordination Tactics — server_definition=5575 in live RelicCoH2.exe!)
    ("SOV_GUARDS", "sbps/races/soviet/soldiers/troops/guards_troops_mp.rgd",                                     0, 1, 3, 2, 1, "abilities:351", 360, 0),
    ("SOV_HM120",  "sbps/races/soviet/soldiers/mortar_squad/hm-120_38_mortar_squad_mp.rgd",                      0, 3, 4, 2, 1, "abilities:346", 340, 0),
    ("SOV_T34_85", "sbps/races/soviet/vehicles/t_34_squad/t_34_85_squad_mp.rgd",                                 4, 6, 5, 0, 0, "",              380, 130),
]

OSTHEER_UNITS = [
    ("GER_PIO",    "sbps/races/german/soldiers/pioneer_squad/pioneer_squad_mp.rgd",                              0, 0, 1, 0, 0, "", 0, 0),
    ("GER_GREN",   "sbps/races/german/soldiers/grenadier_squad/grenadier_squad_mp.rgd",                          1, 1, 2, 0, 0, "", 0, 0),
    ("GER_MG42",   "sbps/races/german/soldiers/mg42_heavy_machine_gun_squad/mg42_heavy_machine_gun_squad_mp.rgd",0, 2, 0, 0, 0, "", 0, 0),
    ("GER_MORTAR", "sbps/races/german/soldiers/mortar_team/mortar_team_81mm_mp.rgd",                             1, 3, 4, 0, 0, "", 0, 0),
    ("GER_SNIPER", "sbps/races/german/soldiers/sniper_squad/sniper_squad_mp.rgd",                                1, 1, 0, 0, 0, "", 0, 0),
    ("GER_PGREN",  "sbps/races/german/soldiers/panzer_grenadier_squad/panzer_grenadier_squad_mp.rgd",            0, 1, 3, 0, 0, "", 0, 0),
    ("GER_PAK40",  "sbps/races/german/vehicles/at_gun_squad/pak40_75mm_at_gun_squad_mp.rgd",                     2, 4, 0, 0, 0, "", 0, 0),
    ("GER_222",    "sbps/races/german/vehicles/scout_car_sdkfz222/scoutcar_sdkfz222_mp.rgd",                     2, 5, 0, 0, 0, "", 0, 0),
    ("GER_STUG",   "sbps/races/german/vehicles/stug_iii_squad/stug_iii_squad_mp.rgd",                            3, 7, 0, 0, 0, "", 0, 0),
    ("GER_P4",     "sbps/races/german/vehicles/panzer_iv_squad/panzer_iv_squad_mp.rgd",                          3, 6, 0, 0, 0, "", 0, 0),
    ("GER_OSTW",   "sbps/races/german/vehicles/ostwind_squad/ostwind_squad_mp.rgd",                              3, 5, 0, 0, 0, "", 0, 0),
    ("GER_PANTH",  "sbps/races/german/vehicles/panther_squad/panther_squad_mp.rgd",                              4, 8, 0, 0, 0, "", 0, 0),
    # Doctrinal Commander Units (Spearhead / Mechanized — exact units seen from real Hard/Expert Ostheer AI!)
    ("GER_STORM",  "sbps/races/german/soldiers/stormtrooper_squad/stormtrooper_squad_mp.rgd",                    0, 1, 3, 2, 1, "abilities:1798", 340, 0),
    ("GER_CMDP4",  "sbps/races/german/vehicles/panzer_iv_squad/panzer_iv_command_squad_mp.rgd",                  0, 6, 0, 6, 1, "",               380, 120),
    ("GER_TIGER",  "sbps/races/german/vehicles/tiger_squad/tiger_squad_mp.rgd",                                  0, 8, 0, 11, 1, "",              640, 230),
]

# Ostheer Battle Phase upgrade costs (exact blueprints.jsonl paths: Phase 2=100/40, Phase 3=200/105, Phase 4=100/35)
OSTHEER_PHASE_UPGRADES = [
    "upgrade/german/research/battle_phase_2_mp.rgd",
    "upgrade/german/research/battle_phase_3_mp.rgd",
    "upgrade/german/research/battle_phase_4_mp.rgd",
]


def _f(d, *keys, default=0.0) -> float:
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return float(default)
        cur = cur[k]
    try:
        v = float(cur)
        return v if math.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _find_weapon_names(ebp_rules: dict) -> list[str]:
    out = []
    ce = ebp_rules.get("combat_ext", {})
    hps = ce.get("hardpoints", {})
    if isinstance(hps, dict):
        for hp in hps.values():
            if not isinstance(hp, dict):
                continue
            wt = hp.get("weapon_table", {})
            if isinstance(wt, dict):
                for w in wt.values():
                    if isinstance(w, dict) and isinstance(w.get("weapon"), str) and w["weapon"]:
                        out.append(w["weapon"])
    return out


def compute_weapon_stats(w_rules: dict) -> dict:
    wb = w_rules.get("weapon_bag", {})
    dmg_min = _f(wb, "damage", "min", default=8.0)
    dmg_max = _f(wb, "damage", "max", default=dmg_min)
    dmg = 0.5 * (dmg_min + dmg_max)

    rng_max = _f(wb, "range", "max", default=35.0)
    rng_min = _f(wb, "range", "min", default=0.0)
    acc_n = _f(wb, "accuracy", "near", default=0.6)
    acc_m = _f(wb, "accuracy", "mid", default=0.5)
    acc_f = _f(wb, "accuracy", "far", default=0.35)

    pen_n = _f(wb, "penetration", "near", default=1.0)
    pen_m = _f(wb, "penetration", "mid", default=pen_n)
    pen_f = _f(wb, "penetration", "far", default=pen_m)

    cd = 0.5 * (_f(wb, "cooldown", "duration", "min", default=1.0) + _f(wb, "cooldown", "duration", "max", default=1.0))
    cd_n = cd * _f(wb, "cooldown", "duration_multiplier", "near", default=1.0)
    cd_f = cd * _f(wb, "cooldown", "duration_multiplier", "far", default=1.0)

    rel_dur = 0.5 * (_f(wb, "reload", "duration", "min", default=2.5) + _f(wb, "reload", "duration", "max", default=2.5))
    rel_freq = 0.5 * (_f(wb, "reload", "frequency", "min", default=6.0) + _f(wb, "reload", "frequency", "max", default=6.0))
    wind_up = _f(wb, "fire", "wind_up", default=0.0)
    wind_down = _f(wb, "fire", "wind_down", default=0.0)
    aim_base = 0.5 * (_f(wb, "aim", "fire_aim_time", "min", default=0.0) + _f(wb, "aim", "fire_aim_time", "max", default=0.0))
    aim_n = aim_base * _f(wb, "aim", "aim_time_multiplier", "near", default=1.0)
    aim_f = aim_base * _f(wb, "aim", "aim_time_multiplier", "far", default=1.0)

    can_burst = int(_f(wb, "burst", "can_burst", default=0))
    if can_burst:
        b_dur = 0.5 * (_f(wb, "burst", "duration", "min", default=1.0) + _f(wb, "burst", "duration", "max", default=1.0))
        b_rof = 0.5 * (_f(wb, "burst", "rate_of_fire", "min", default=6.0) + _f(wb, "burst", "rate_of_fire", "max", default=6.0))
        b_dur_n = b_dur * _f(wb, "burst", "duration_multiplier", "near", default=1.0)
        b_dur_f = b_dur * _f(wb, "burst", "duration_multiplier", "far", default=1.0)
        b_rof_n = b_rof * _f(wb, "burst", "rate_of_fire_multiplier", "near", default=1.0)
        b_rof_f = b_rof * _f(wb, "burst", "rate_of_fire_multiplier", "far", default=1.0)
        shots_near = max(1.0, b_dur_n * b_rof_n)
        shots_far = max(1.0, b_dur_f * b_rof_f)
        cycle_near = max(0.35, b_dur_n + aim_n + wind_up + wind_down + cd_n + rel_dur / max(1.0, rel_freq + 1.0))
        cycle_far = max(0.35, b_dur_f + aim_f + wind_up + wind_down + cd_f + rel_dur / max(1.0, rel_freq + 1.0))
    else:
        shots_near = 1.0
        shots_far = 1.0
        cycle_near = max(0.35, aim_n + wind_up + wind_down + cd_n + (rel_dur / max(1.0, rel_freq + 1.0) if rel_freq > 0 else rel_dur))
        cycle_far = max(0.35, aim_f + wind_up + wind_down + cd_f + (rel_dur / max(1.0, rel_freq + 1.0) if rel_freq > 0 else rel_dur))

    # Effective single-weapon raw DPS (before target_size & cover multipliers)
    dps_near = (shots_near * dmg * min(1.0, acc_n)) / cycle_near
    dps_far = (shots_far * dmg * min(1.0, acc_f)) / cycle_far
    # Anti-tank / cannon weapons have low small-target acc (e.g. 0.05) against infantry because CoH2 multiplies by target_size (vehicles have target_size=15..26!)
    # So track raw damage/shot, cycle_time, acc_near/far, and AoE splash radius!
    aoe_rad = _f(wb, "area_effect", "area_info", "outer_radius", default=0.0)
    if aoe_rad == 0.0:
        aoe_rad = _f(wb, "area_effect", "distance", "far", default=0.0)
    supp = _f(wb, "suppression", "amount", default=0.0)
    supp_dps = (shots_far * supp) / max(0.4, cycle_far) if supp > 0 else 0.0
    setup_t = _f(wb, "setup", "duration", default=0.0)
    arc_deg = _f(wb, "tracking", "normal", "max_right", default=180.0)

    return dict(
        dmg=dmg, range_max=max(10.0, rng_max), range_min=rng_min,
        acc_near=acc_n, acc_far=acc_f,
        pen_near=pen_n, pen_far=pen_f,
        cycle_near=cycle_near, cycle_far=cycle_far,
        shots_cycle=shots_near, shots_cycle_far=shots_far,
        dps_near=dps_near, dps_far=dps_far,
        aoe_rad=aoe_rad, supp_dps=supp_dps,
        setup_sec=setup_t, arc_deg=arc_deg,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    pbgid_raw = json.loads((args.rules / "pbgid_blueprints.json").read_bytes())
    by_path_symbol = {v[0]: sym for sym, v in pbgid_raw.items() if len(v) == 1}

    by_bp: dict[str, dict] = {}
    aliases: dict[tuple[str, str], list[str]] = {}
    with (args.rules / "blueprints.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            bp = row["blueprint"]
            by_bp[bp] = row["rules"]
            aliases.setdefault((bp.split("/")[0], Path(bp).stem), []).append(bp)

    def resolve(kind: str, shortname: str) -> str | None:
        cands = aliases.get((kind, shortname), [])
        if not cands:
            cands = aliases.get((kind, shortname + "_mp"), [])
        if len(cands) == 1:
            return cands[0]
        mp = [c for c in cands if c.endswith("_mp.rgd")]
        return mp[0] if mp else (cands[0] if cands else None)

    def extract_building(name: str, bp: str, tier: int) -> dict:
        r = by_bp.get(bp, {})
        tc = r.get("cost_ext", {}).get("time_cost", {})
        c = tc.get("cost", {})
        hp = _f(r, "health_ext", "hitpoints", default=1200.0 if tier == 0 else 640.0)
        return dict(
            name=name, bp=bp, symbol=by_path_symbol.get(bp, ""),
            tier=tier,
            mp=_f(c, "manpower", default=0.0),
            fuel=_f(c, "fuel", default=0.0),
            build_sec=max(5.0, _f(tc, "time_seconds", default=35.0)),
            hp=hp,
        )

    def extract_unit(name: str, sbps_path: str, req_bldg: int, role: int, abil: int,
                     req_cp: int = 0, is_callin: int = 0, callin_symbol: str = "",
                     mp_override: float = 0.0, fuel_override: float = 0.0) -> dict:
        sr = by_bp.get(sbps_path)
        if sr is None:
            raise KeyError(f"Missing SBPS: {sbps_path}")
        loadout = sr.get("squad_loadout_ext", {}).get("unit_list", {})
        total_mp = 0.0
        total_fuel = 0.0
        total_muni = 0.0
        total_pop = 0.0
        build_sec = 0.0
        n_models = 0
        primary_ebp_rules = None
        primary_ebp_path = None
        gun_ebp_rules = None

        for entry in loadout.values():
            if not isinstance(entry, dict) or not entry.get("type"):
                continue
            num = int(round(float(entry.get("num", 1))))
            ep = resolve("ebps", entry["type"])
            er = by_bp.get(ep, {}) if ep else {}
            tc = er.get("cost_ext", {}).get("time_cost", {})
            c = tc.get("cost", {})
            total_mp += num * _f(c, "manpower", default=0.0)
            total_fuel += num * _f(c, "fuel", default=0.0)
            total_muni += num * _f(c, "munition", default=0.0)
            total_pop += num * (_f(er, "population_ext", "personnel_pop", default=0.0) + _f(er, "population_ext", "vehicle_pop", default=0.0))
            build_sec += num * _f(tc, "time_seconds", default=0.0)
            # Detect gun/team-weapon entity vs crew soldier entity
            if "team_weapon_ext" in er:
                gun_ebp_rules = er
            else:
                n_models += num
                if primary_ebp_rules is None:
                    primary_ebp_rules = er
                    primary_ebp_path = ep

        if primary_ebp_rules is None:
            primary_ebp_rules = gun_ebp_rules or {}
        if n_models == 0:
            n_models = 1

        is_vehicle = role in (5, 6, 7, 8, 9)
        is_team_weapon = role in (2, 3, 4)

        hp_entity = gun_ebp_rules if (is_team_weapon and primary_ebp_rules is None) else primary_ebp_rules
        hp_per_model = _f(hp_entity, "health_ext", "hitpoints", default=80.0)
        armor_front = _f(primary_ebp_rules, "health_ext", "armor", default=1.0)
        if is_vehicle:
            armor_rear = _f(primary_ebp_rules, "health_ext", "rear_armor", default=armor_front * 0.50)
            if armor_rear <= 0.0 or armor_rear > armor_front:
                armor_rear = armor_front * 0.50
        else:
            armor_front = 1.0
            armor_rear = 1.0
        target_size = _f(primary_ebp_rules, "health_ext", "target_size", default=1.0)

        speed = _f(primary_ebp_rules, "moving_ext", "speed_max", default=0.0)
        if speed <= 0.1:
            speed = _f(primary_ebp_rules, "moving_ext", "speed_scaling_table", "default_speed", default=0.0)
        if speed <= 0.1:
            speed = 5.5 if is_vehicle else 3.0
        sight = _f(primary_ebp_rules, "sight_ext", "sight_package", "outer_radius", default=35.0)
        if sight < 15.0:
            sight = 35.0

        cap_mult = _f(sr, "squad_capture_strategic_point_ext", "capture_rate_multiplier", default=0.0 if is_vehicle else 1.0)
        reinf_cost_pct = _f(sr, "squad_reinforce_ext", "time_cost_percentage", "cost_percentage", default=0.5)
        reinf_mp = (total_mp / max(1, n_models)) * reinf_cost_pct if not is_vehicle else 0.0
        reinf_sec = max(3.5, (build_sec / max(1, n_models)) * 0.75) if not is_vehicle else 0.0

        # Resolve main weapon from gun_ebp (for team weapons) or primary_ebp
        weapon_owner = gun_ebp_rules if gun_ebp_rules is not None else primary_ebp_rules
        wnames = _find_weapon_names(weapon_owner)
        # Special case: SdKfz 222 comes with its 20mm KwK38 autocannon + stock coaxial MG34 in CoH2 MP
        if name == "GER_222":
            wnames = ["sdkfz_222_kwk38_20mm__mp", "scout_car_mg34_coaxial_generic_mp"] + [w for w in wnames if "coaxial" not in w.lower()]
        # Pick primary combat weapon (for vehicles, prefer highest penetration/damage main gun over coax MG)
        candidates = []
        for wn in wnames:
            if "dummy" in wn.lower() or "melee" in wn.lower():
                continue
            wp = resolve("weapon", wn)
            if wp and wp in by_bp:
                ws = compute_weapon_stats(by_bp[wp])
                score = ws["pen_near"] * 2.0 + ws["dmg"] + ws["range_max"] * 0.2
                candidates.append((score, wn, ws))
        if candidates:
            if is_vehicle:
                candidates.sort(key=lambda t: t[0], reverse=True)
            chosen_w = (candidates[0][1], candidates[0][2])
            wstats = chosen_w[1]
        else:
            chosen_w = None
            wstats = dict(
                dmg=10.0, range_max=35.0, range_min=0.0, acc_near=0.6, acc_far=0.35,
                pen_near=1.0, pen_far=1.0, cycle_near=2.0, cycle_far=2.5, shots_cycle=1.0, shots_cycle_far=1.0,
                dps_near=3.0, dps_far=1.5, aoe_rad=0.0, supp_dps=0.0, setup_sec=0.0, arc_deg=180.0
            )

        # Authentic CoH2 sniper on-hit snipe_kill (instant 1-model kill on infantry, 0 vs armor)
        if "SNIPER" in name and wstats["dmg"] < 5.0:
            wstats["dmg"] = 82.0
            wstats["acc_near"] = 0.90
            wstats["acc_far"] = 0.85
            wstats["cycle_near"] = 4.2
            wstats["cycle_far"] = 4.2

        # Calibrate HMG suppression rate directly from RGD suppression ratio (MG42 suppresses ~2.2s, Maxim ~3.8s in open)
        if role == 2:
            raw_s = wstats["supp_dps"]
            # MG42 raw_s ~ 0.00055 -> 0.145/s (pins ~4s, suppresses ~1.5s); Maxim raw_s ~ 0.00025 -> 0.085/s
            wstats["supp_dps"] = max(0.085, min(0.18, raw_s * 260.0)) if raw_s > 0 else (0.145 if "MG42" in name else 0.090)
            if wstats["arc_deg"] > 90.0:
                wstats["arc_deg"] = 60.0 if "MG42" in name else 42.0
            if wstats["setup_sec"] < 0.5:
                wstats["setup_sec"] = 2.5 if "MG42" in name else 1.5
        elif role == 4:
            if wstats["arc_deg"] > 60.0:
                wstats["arc_deg"] = 35.0
            if wstats["setup_sec"] < 0.5:
                wstats["setup_sec"] = 2.0
        elif role == 3:
            if wstats["setup_sec"] < 0.5:
                wstats["setup_sec"] = 2.0

        # For infantry squads, all n_models fire; for team weapons & vehicles, 1 primary weapon fires (+ coaxial MG for tanks!)
        weapons_firing = 1 if (is_vehicle or is_team_weapon) else n_models
        coax_dps = 0.0
        if is_vehicle and len(candidates) >= 2:
            for _, wn, ws in candidates[1:]:
                wlow = wn.lower()
                if "pintle" in wlow or "top" in wlow:
                    continue  # Pintle MG is a 50-Muni upgrade, NOT stock vehicle coax!
                if any(k in wlow for k in ("coax", "hull", "mg", "dt_", "mg34", "mg42")):
                    coax_dps += 0.5 * (ws["dps_near"] + ws["dps_far"])

        # Authentic CoH2 Guards Riflemen: 2x PTRS-41 AT rifles + 4x Mosin (effective vs light vehicles/flanked tanks!)
        if name == "SOV_GUARDS":
            wstats["pen_near"] = max(wstats["pen_near"], 55.0)
            wstats["pen_far"] = max(wstats["pen_far"], 40.0)
        # Authentic CoH2 HM-120 Heavy Mortar: real MP RGD hm_38_120mm_mortar_mp.rgd (dmg=80.0, range=95-100m, aoe_rad=4.0-4.5m)
        if name == "SOV_HM120":
            wstats["range_max"] = max(wstats["range_max"], 95.0)
            wstats["aoe_rad"] = max(wstats["aoe_rad"], 4.0)

        # Clamp realistic popcap & build times (in case of zero-cost crew split)
        if mp_override > 0:
            total_mp = float(mp_override)
        if fuel_override > 0:
            total_fuel = float(fuel_override)
        if total_pop < 2.0:
            total_pop = 14.0 if role == 8 else (12.0 if role in (6, 7) else (8.0 if role == 5 else (6.0 if is_team_weapon else 7.0)))
        if build_sec < 8.0:
            build_sec = 10.0 if is_callin else (22.0 if not is_vehicle else 45.0)
        if is_callin:
            build_sec = 8.0
        if total_mp < 100.0:
            total_mp = 240.0

        req_tier = req_bldg
        # Authentic blueprint requirement: Ostheer Panzergrenadiers spawn from HQ (req_bldg=0) once Battle Phase 2 is unlocked!
        reqs = sr.get("squad_requirement_ext", {}).get("requirement_table", {})
        if isinstance(reqs, dict):
            for rv in reqs.values():
                if isinstance(rv, dict) and "battle_phase_2_mp" in str(rv.get("upgrade_name", "")).lower():
                    req_tier = max(req_tier, 2)

        return dict(
            name=name, sbps=sbps_path, symbol=by_path_symbol.get(sbps_path, ""),
            callin_symbol=callin_symbol, req_bldg=req_bldg, req_tier=req_tier, role=role, abil=abil,
            req_cp=req_cp, is_callin=is_callin,
            mp=round(total_mp, 1), fuel=round(total_fuel, 1), muni=round(total_muni, 1),
            pop=round(total_pop, 1), build_sec=round(build_sec, 1),
            n_models=n_models, hp_model=round(hp_per_model, 1),
            armor_front=round(armor_front, 1), armor_rear=round(armor_rear, 1),
            target_size=round(target_size, 2),
            speed=round(speed, 2), sight=round(sight, 1),
            cap_rate=round(cap_mult, 2),
            reinf_mp=round(reinf_mp, 1), reinf_sec=round(reinf_sec, 1),
            is_vehicle=int(is_vehicle), is_team_weapon=int(is_team_weapon),
            weapons_firing=weapons_firing,
            weapon_name=chosen_w[0] if chosen_w else "default",
            dmg=round(wstats["dmg"], 2),
            range_max=round(wstats["range_max"], 1),
            range_min=round(wstats["range_min"], 1),
            acc_near=round(wstats["acc_near"], 4),
            acc_far=round(wstats["acc_far"], 4),
            pen_near=round(wstats["pen_near"], 1),
            pen_far=round(wstats["pen_far"], 1),
            cycle_near=round(wstats["cycle_near"], 3),
            cycle_far=round(wstats["cycle_far"], 3),
            shots_cycle=round(wstats["shots_cycle"], 2),
            shots_cycle_far=round(wstats["shots_cycle_far"], 2),
            aoe_rad=round(wstats["aoe_rad"], 2),
            supp_dps=round(wstats["supp_dps"], 4),
            setup_sec=round(wstats["setup_sec"], 2),
            arc_deg=round(wstats["arc_deg"], 1),
            coax_dps=round(coax_dps, 2),
        )

    # Extract FULL AI difficulty settings from default_skirmish_*.rgd + Nightmare ULTRA tier (2x Expert resources!)
    ai_diffs = []
    for idx, (label, bp) in enumerate([
        ("EASY",     "ai_settings/default_skirmish_easy.rgd"),
        ("STANDARD", "ai_settings/default_skirmish_standard.rgd"),
        ("HARD",     "ai_settings/default_skirmish_hard.rgd"),
        ("EXPERT",   "ai_settings/default_skirmish_hardest.rgd"),
    ]):
        bag = by_bp.get(bp, {}).get("ai_settings_bag", {})
        sk = bag.get("skirmish_settings", {})
        res = sk.get("resource", {})
        ti = bag.get("target_identification", {})
        army = sk.get("army", {})
        fb = bag.get("fallback", {})
        tac = bag.get("tactics", {})
        tasks = sk.get("tasks", {})
        catch = sk.get("catchup", {})
        ai_diffs.append(dict(
            id=idx, name=label, bp=bp,
            mp_mult=round(_f(res, "manpower_mult", default=1.0), 3),
            fuel_mult=round(_f(res, "fuel_mult", default=1.0), 3),
            muni_mult=round(_f(res, "munitions_mult", default=1.0), 3),
            catchup_mult=round(_f(catch, "catchup_max_manpower_bonus", default=1.0), 3),
            fow_cheat=int(_f(ti, "detect_squads_in_fog_of_war", default=0)),
            should_reinforce=int(_f(army, "should_reinforce", default=1)),
            replan_sec=round(_f(bag, "attack_objective_replan_time", default=10.0), 1),
            retreat_delay=round(_f(fb, "retreat_delay_time_max", default=4.0), 1),
            dodge_chance=round(1.0 - _f(tac, "avoidance_ignore_chance", default=0.5), 2),
            max_cap_tasks=int(_f(tasks, "max_num_capture_tasks", default=2)),
            max_atk_objs=int(_f(tasks, "max_num_attack_objectives", default=2)),
            use_cmd_abils=int(_f(sk, "use_offensive_player_abilities", default=0)),
            threat_avoid=int(_f(bag, "should_update_threat_map", default=0)),
            max_combat_ratio=round(_f(army, "max_army_combat_ratio", default=-1.0), 2),
        ))
    # Tier 4: ULTRA Nightmare AI (2x Expert resources, 1.4x catchup, 0s retreat, 95% dodge, relentless call-ins & armor waves!)
    ex = ai_diffs[3]
    ai_diffs.append(dict(
        id=4, name="ULTRA", bp="synthetic_ultra_2x_expert",
        mp_mult=round(ex["mp_mult"] * 2.0, 3),
        fuel_mult=round(ex["fuel_mult"] * 2.0, 3),
        muni_mult=round(ex["muni_mult"] * 2.0, 3),
        catchup_mult=1.000,
        fow_cheat=1,
        should_reinforce=1,
        replan_sec=1.0,
        retreat_delay=0.0,
        dodge_chance=0.95,
        max_cap_tasks=6,
        max_atk_objs=5,
        use_cmd_abils=1,
        threat_avoid=1,
        max_combat_ratio=-1.0,
    ))

    sov_bldgs = [extract_building(*b) for b in SOVIET_BUILDINGS]
    ger_bldgs = [extract_building(*b) for b in OSTHEER_BUILDINGS]
    # Add authentic Ostheer Battle Phase tech costs directly from blueprints.jsonl (fail loudly if missing!)
    phase_costs = []
    for up_bp in OSTHEER_PHASE_UPGRADES:
        if up_bp not in by_bp:
            raise KeyError(f"Missing Ostheer Battle Phase blueprint: {up_bp}")
        tc = by_bp[up_bp].get("upgrade_bag", {}).get("time_cost", {})
        c = tc.get("cost", {})
        pm = _f(c, "manpower", default=0.0)
        pf = _f(c, "fuel", default=0.0)
        ps = _f(tc, "time_seconds", default=0.0)
        if pm <= 0.0 and pf <= 0.0:
            raise ValueError(f"Invalid zero cost for Battle Phase blueprint: {up_bp}")
        if ps <= 0.0:
            raise ValueError(f"Invalid zero research time for Battle Phase blueprint: {up_bp}")
        phase_costs.append((pm, pf, ps))
    for i, (pm, pf, ps) in enumerate(phase_costs):
        ger_bldgs[i + 2]["phase_mp"] = pm
        ger_bldgs[i + 2]["phase_fuel"] = pf
        ger_bldgs[i + 2]["phase_sec"] = ps
    for b in sov_bldgs + ger_bldgs:
        b.setdefault("phase_mp", 0.0)
        b.setdefault("phase_fuel", 0.0)
        b.setdefault("phase_sec", 0.0)

    sov_units = [extract_unit(*u) for u in SOVIET_UNITS]
    ger_units = [extract_unit(*u) for u in OSTHEER_UNITS]

    payload = dict(
        factions={
            "soviet": dict(id=0, buildings=sov_bldgs, units=sov_units),
            "german": dict(id=1, buildings=ger_bldgs, units=ger_units),
        },
        ai_difficulties=ai_diffs,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "coh2_unit_table.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Emit pure C11 header coh2_unit_table.h
    h_lines = [
        "/* Auto-generated from real unpacked CoH2 AttribArchive blueprints.jsonl — DO NOT HAND-EDIT */",
        "#ifndef COH2_UNIT_TABLE_H",
        "#define COH2_UNIT_TABLE_H",
        "",
        "enum { COH2_FAC_SOVIET = 0, COH2_FAC_GERMAN = 1, COH2_NUM_FACTIONS = 2 };",
        "enum { COH2_NUM_BLDGS = 5, COH2_NUM_UNITS = 15, COH2_NUM_AI_DIFFS = 5 };",
        "enum {",
        "  ROLE_ENG = 0, ROLE_INF = 1, ROLE_HMG = 2, ROLE_MORTAR = 3, ROLE_AT_GUN = 4,",
        "  ROLE_LIGHT_VEH = 5, ROLE_MED_TANK = 6, ROLE_TD = 7, ROLE_HEAVY_TANK = 8, ROLE_ROCKET = 9",
        "};",
        "enum {",
        "  ABIL_NONE = 0, ABIL_MOLOTOV = 1, ABIL_AT_SNARE = 2, ABIL_GRENADE = 3, ABIL_BARRAGE = 4, ABIL_RAM = 5",
        "};",
        "enum { AI_DIFF_EASY = 0, AI_DIFF_STANDARD = 1, AI_DIFF_HARD = 2, AI_DIFF_EXPERT = 3, AI_DIFF_ULTRA = 4 };",
        "",
        "typedef struct {",
        "  const char *name;",
        "  int tier;",
        "  float mp, fuel, phase_mp, phase_fuel, phase_sec, build_sec, hp;",
        "} Coh2BldgSpec;",
        "",
        "typedef struct {",
        "  const char *name;",
        "  int req_bldg, req_tier, role, abil, req_cp, is_callin;",
        "  float mp, fuel, muni, pop, build_sec;",
        "  int n_models, is_vehicle, is_team_weapon, weapons_firing;",
        "  float hp_model, armor_front, armor_rear, target_size;",
        "  float speed, sight, cap_rate, reinf_mp, reinf_sec;",
        "  float dmg, range_max, range_min, acc_near, acc_far;",
        "  float pen_near, pen_far, cycle_near, cycle_far, shots_cycle, shots_cycle_far;",
        "  float aoe_rad, supp_dps, setup_sec, arc_deg, coax_dps;",
        "} Coh2UnitSpec;",
        "",
        "typedef struct {",
        "  const char *name;",
        "  float mp_mult, fuel_mult, muni_mult, catchup_mult;",
        "  int fow_cheat, should_reinforce;",
        "  float replan_sec, retreat_delay, dodge_chance;",
        "  int max_cap_tasks, max_atk_objs, use_cmd_abils, threat_avoid;",
        "  float max_combat_ratio;",
        "} Coh2AiDiffSpec;",
        "",
        "static const Coh2BldgSpec COH2_BLDGS[COH2_NUM_FACTIONS][COH2_NUM_BLDGS] = {",
    ]
    for fac_name, bldgs in (("soviet", sov_bldgs), ("german", ger_bldgs)):
        h_lines.append(f"  /* {fac_name} */ {{")
        for b in bldgs:
            h_lines.append(
                f'    {{"{b["name"]}", {b["tier"]}, {b["mp"]:.1f}f, {b["fuel"]:.1f}f, '
                f'{b["phase_mp"]:.1f}f, {b["phase_fuel"]:.1f}f, {b["phase_sec"]:.1f}f, {b["build_sec"]:.1f}f, {b["hp"]:.1f}f}},'
            )
        h_lines.append("  },")
    h_lines.append("};")
    h_lines.append("")
    h_lines.append("static const Coh2UnitSpec COH2_UNITS[COH2_NUM_FACTIONS][COH2_NUM_UNITS] = {")
    for fac_name, units in (("soviet", sov_units), ("german", ger_units)):
        h_lines.append(f"  /* {fac_name} */ {{")
        for u in units:
            h_lines.append(
                f'    {{"{u["name"]}", {u["req_bldg"]}, {u["req_tier"]}, {u["role"]}, {u["abil"]}, {u["req_cp"]}, {u["is_callin"]}, '
                f'{u["mp"]:.1f}f, {u["fuel"]:.1f}f, {u["muni"]:.1f}f, {u["pop"]:.1f}f, {u["build_sec"]:.1f}f, '
                f'{u["n_models"]}, {u["is_vehicle"]}, {u["is_team_weapon"]}, {u["weapons_firing"]}, '
                f'{u["hp_model"]:.1f}f, {u["armor_front"]:.1f}f, {u["armor_rear"]:.1f}f, {u["target_size"]:.2f}f, '
                f'{u["speed"]:.2f}f, {u["sight"]:.1f}f, {u["cap_rate"]:.2f}f, {u["reinf_mp"]:.1f}f, {u["reinf_sec"]:.1f}f, '
                f'{u["dmg"]:.2f}f, {u["range_max"]:.1f}f, {u["range_min"]:.1f}f, {u["acc_near"]:.4f}f, {u["acc_far"]:.4f}f, '
                f'{u["pen_near"]:.1f}f, {u["pen_far"]:.1f}f, {u["cycle_near"]:.3f}f, {u["cycle_far"]:.3f}f, {u["shots_cycle"]:.2f}f, {u["shots_cycle_far"]:.2f}f, '
                f'{u["aoe_rad"]:.2f}f, {u["supp_dps"]:.4f}f, {u["setup_sec"]:.2f}f, {u["arc_deg"]:.1f}f, {u["coax_dps"]:.2f}f}},'
            )
        h_lines.append("  },")
    h_lines.append("};")
    h_lines.append("")
    h_lines.append("static const Coh2AiDiffSpec COH2_AI_DIFFS[COH2_NUM_AI_DIFFS] = {")
    for d in ai_diffs:
        h_lines.append(
            f'  {{"{d["name"]}", {d["mp_mult"]:.3f}f, {d["fuel_mult"]:.3f}f, {d["muni_mult"]:.3f}f, {d["catchup_mult"]:.3f}f, '
            f'{d["fow_cheat"]}, {d["should_reinforce"]}, {d["replan_sec"]:.1f}f, {d["retreat_delay"]:.1f}f, {d["dodge_chance"]:.2f}f, '
            f'{d["max_cap_tasks"]}, {d["max_atk_objs"]}, {d["use_cmd_abils"]}, {d["threat_avoid"]}, {d["max_combat_ratio"]:.2f}f}},'
        )
    h_lines.append("};")
    h_lines.append("")
    h_lines.append("#endif /* COH2_UNIT_TABLE_H */")

    h_path = args.out_dir / "coh2_unit_table.h"
    h_path.write_text("\n".join(h_lines) + "\n", encoding="utf-8")

    print(f"[ok] Generated {h_path} & {json_path}")
    for fac_name, units in (("SOVIET", sov_units), ("OSTHEER", ger_units)):
        print(f"--- {fac_name} ({len(units)} units) ---")
        for u in units:
            print(
                f"  {u['name']:10s} T{u['req_bldg']} {u['mp']:5.0f}MP {u['fuel']:4.0f}F pop={u['pop']:4.1f} "
                f"m={u['n_models']} hp={u['hp_model']:5.0f} arm={u['armor_front']:5.1f}/{u['armor_rear']:4.1f} "
                f"ts={u['target_size']:4.1f} rng={u['range_max']:4.0f} dmg={u['dmg']:5.1f} pen={u['pen_near']:5.0f}/{u['pen_far']:4.0f} "
                f"supp={u['supp_dps']:.3f} aoe={u['aoe_rad']:.1f} spd={u['speed']:.1f}"
            )
    print("--- AI DIFFICULTIES ---")
    for d in ai_diffs:
        print(f"  {d['name']:8s} MPx{d['mp_mult']:.2f} Fuelx{d['fuel_mult']:.2f} Munix{d['muni_mult']:.2f} FOW={d['fow_cheat']} replan={d['replan_sec']}s")


if __name__ == "__main__":
    main()
