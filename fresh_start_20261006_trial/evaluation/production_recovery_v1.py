"""Current OWN production support; native execution remains authoritative.

Ordinary building candidates pass observed necessary conditions plus the freshly
unpacked nominal menu/cost/population data. They are NOT full engine legality or
modified-price proofs. Doctrinal call-ins additionally require the exact native
position-ability predicate. This module never chooses a preferred army or edits
construction/retreat support; the production head learns among these candidates.
"""
from __future__ import annotations

import math
from .controlled_resources import require, validate_binding

SCHEMA = "owned_production_recovery_v1"
# symbol: (blueprint, producer, manpower, fuel, population)
UNITS = {
    "sbps:104": ("combat_engineer_squad_mp", "hq_mp", 170, 0, 5),
    "sbps:108": ("conscript_squad_mp", "hq_mp", 240, 0, 7),
    "sbps:141": ("penal_battalion_mp", "barracks_mp", 300, 0, 8),
    "sbps:170": ("m3a1_scout_car_squad_mp", "barracks_mp", 190, 15, 3),
    "sbps:112": ("m1910_maxim_heavy_machine_gun_squad_mp", "weapon_support_center_mp", 260, 0, 7),
    "sbps:116": ("pm-82_41_mortar_squad_mp", "weapon_support_center_mp", 240, 0, 6),
    "sbps:176": ("m1942_zis-3_76mm_at_gun_squad_mp", "weapon_support_center_mp", 320, 0, 7),
    "sbps:172": ("m5_halftrack_squad_mp", "motorpool_mp", 240, 30, 5),
    "sbps:178": ("su-76m_mp", "motorpool_mp", 280, 75, 8),
    "sbps:182": ("t-70m_mp", "motorpool_mp", 260, 70, 6),
    "sbps:184": ("t_34_76_squad_mp", "tank_depot_mp", 300, 90, 10),
    "sbps:180": ("su-85_mp", "tank_depot_mp", 350, 130, 15),
    "sbps:186": ("t_34_85_squad_mp", "tank_depot_mp", 380, 130, 14),
    "sbps:159": ("katyusha_bm-13n_squad_mp", "tank_depot_mp", 360, 85, 12),
    "sbps:139": ("guards_troops_mp", "hq_mp", 360, 0, 9),
    "sbps:114": ("hm-120_38_mortar_squad_mp", "hq_mp", 340, 0, 9),
}
CALLINS = {
    "sbps:139": ("abilities:351", "cmd_guard_troops", "guard_troops"),
    "sbps:114": ("abilities:346", "cmd_120mm_mortar_crew", "hm120_mortar_unlock"),
}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def observation(row, owner):
    """Validate the actual callback-bound domain, including typed own actors."""
    auxiliary = row["own_auxiliary"]
    validate_binding(auxiliary, owner)
    require(row.get("game_state") == 0 and type(row.get("world_ticks")) is int
            and type(row.get("sample_completed_world_ticks")) is int
            and row["world_ticks"] <= row["sample_completed_world_ticks"], "production past frame")
    info = auxiliary["player_information"]
    require(info["player_id"] == owner and info["game_time"] == auxiliary["game_time"], "production callback owner/clock")
    domain = info.get("domains", {}).get("own_production")
    if domain is None:
        return dict(schema=SCHEMA, available=False, candidates=[], unknown_reasons=["production_domain_missing"])
    require(isinstance(domain, dict) and domain.get("schema") == SCHEMA, "production domain schema")
    if domain.get("available") is not True:
        require(domain.get("candidates", []) == [], "unavailable production has enabled items")
        return dict(domain, candidates=[])
    require(domain.get("information_player_id") == owner
            and domain.get("game_time") == auxiliary["game_time"], "production domain owner/clock")
    resources, population = domain.get("resources", {}), domain.get("population", {})
    require(all(_number(resources.get(k)) for k in ("manpower", "fuel", "munition"))
            and all(_number(population.get(k)) for k in ("used", "cap")), "production economy unknown")
    require(resources == auxiliary["resources"], "production resource snapshot mismatch")
    native_population=auxiliary.get("resource_population", {})
    require(native_population.get("available") is True and
            all(native_population.get(k)==population[k] for k in ("used","cap")), "production population snapshot mismatch")
    own = {entity["id"]: entity for entity in row.get("entities", []) if entity.get("owner_id") == owner}
    candidates = domain.get("candidates")
    require(isinstance(candidates, list) and len(candidates) <= 512, "production candidate bound")
    seen = set()
    for candidate in candidates:
        require(isinstance(candidate, dict), "production candidate type")
        ident, symbol = candidate.get("actor_id"), candidate.get("symbol")
        require(type(ident) is int and ident > 0 and ident in own and symbol in UNITS
                and (ident, symbol) not in seen, "production own identity/symbol/duplicate")
        seen.add((ident, symbol))
        blueprint, producer, manpower, fuel, pop = UNITS[symbol]
        require(candidate.get("blueprint") == blueprint and candidate.get("producer_blueprint") == producer
                and own[ident].get("blueprint", "").replace("\\", "/").split("/")[-1].removesuffix(".rgd") == producer,
                "production producer menu identity")
        require(candidate.get("producer_complete") is True and candidate.get("queue_size") == 0
                and type(candidate.get("queue_size")) is int, "production producer state")
        expected = dict(manpower=manpower, fuel=fuel, munition=0, population=pop)
        require(candidate.get("cost") == expected and candidate.get("cost_source") == "unpacked_nominal",
                "production nominal cost catalogue mismatch")
        require(resources["manpower"] >= manpower and resources["fuel"] >= fuel
                and population["used"] + pop <= population["cap"], "production necessary affordability/population")
        require(candidate.get("full_legality_proved") is False, "production proof overclaim")
        commander = domain.get("commander") or {}
        if symbol in CALLINS:
            ability_symbol, ability_blueprint, unlock = CALLINS[symbol]
            require(candidate.get("kind") == "callin" and candidate.get("availability_evidence") == "native_can_cast"
                    and candidate.get("native_can_cast") is True
                    and candidate.get("ability_symbol") == ability_symbol
                    and candidate.get("ability_blueprint") == ability_blueprint, "call-in native ability predicate")
            require(commander.get("activation_observed") is True
                    and commander.get("upgrades", {}).get(unlock) is True
                    and _number(commander.get("command_points")) and commander["command_points"] >= 2,
                    "call-in commander/CP not observed")
            position = candidate.get("position")
            require(isinstance(position, list) and len(position) == 2
                    and all(type(v) in (int, float) and math.isfinite(v) and -256 <= v <= 256 for v in position),
                    "call-in position")
        else:
            require(candidate.get("kind") == "building" and candidate.get("availability_evidence") == "necessary_conditions",
                    "building necessary predicate")
            if symbol == "sbps:186":
                require(commander.get("activation_observed") is True
                        and commander.get("upgrades", {}).get("t34_85_unlock") is True,
                        "T34-85 doctrinal unlock unknown")
    return domain


def build_production_support(row, frame, vocabularies):
    owner = row["own_auxiliary"]["observer_player_id"]
    domain = observation(row, owner)
    vocabulary = vocabularies["production"]
    require(isinstance(vocabulary, dict) and sorted(vocabulary.values()) == list(range(len(vocabulary))),
            "production vocabulary indices")
    tokens = len(frame["present"])
    keys = {tuple(key): index for index, key in enumerate(frame["keys"])}
    require(len(keys) == len(frame["keys"]) <= tokens, "production frame identities")
    support = [[False] * len(vocabulary) for _ in range(tokens)]
    selected = []
    for candidate in domain["candidates"]:
        actor = keys.get(("entity", candidate["actor_id"]))
        production = vocabulary.get(candidate["symbol"])
        if actor is not None and production is not None and bool(frame["present"][actor]):
            support[actor][production] = True
            selected.append(candidate)
    return support, dict(schema=SCHEMA, available=domain.get("available") is True,
                         candidates=selected, unknown_reasons=domain.get("unknown_reasons", []),
                         commander=domain.get("commander"), full_legality_proved=False,
                         ordinary_support="OWN completed idle producer + verified static menu and nominal cost + current stock/population/known requirements; native execution can still reject")


def resolve_production(row, frame, prediction, vocabularies):
    """Return a typed call-in override; original PPO action stays opcode 3."""
    if prediction.get("opcode") != 3:
        return None
    actor = frame["keys"][prediction["actor"]]
    symbol = next((s for s, i in vocabularies["production"].items() if i == prediction["production"]), None)
    owner = row["own_auxiliary"]["observer_player_id"]
    candidate = next((c for c in observation(row, owner)["candidates"]
                      if list(actor) == ["entity", c["actor_id"]] and c["symbol"] == symbol), None)
    require(candidate is not None, "selected production is outside recorded support")
    if candidate["kind"] != "callin":
        return None
    return dict(opcode=86, name="player_ability_position", player_id=owner, actor_id=owner,
                blueprint_symbol=candidate["ability_symbol"], position=[candidate["position"][0], 0., candidate["position"][1]],
                queued=False, production_candidate=candidate)
