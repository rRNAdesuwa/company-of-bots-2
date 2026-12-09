"""Pure synthetic tests: no game, collector, learner, Torch or NumPy import."""
import copy
import hashlib
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.controlled_resources import parse_auxiliary, validate_binding, parse_fields
from evaluation.predicted_commands import bind_prediction, verify_roles, normalize_blueprint_paths
from evaluation.native_match import natural_result, fresh_observer
from evaluation.sampler_adapter import sampler_type


def fields():
    value = {
        "observer_id": "1003", "aux_observer_id": "1003", "aux_available": "1",
        "aux_resource_available": "1", "aux_resource_player_id": "1003",
        "aux_resource_request_observer_id": "1003", "aux_resource_player_race": "soviet",
        "aux_resource_player_is_ai": "0", "aux_resource_player_is_human": "1",
        "aux_resource_player_ai_enabled": "0", "aux_resource_producer_version": "controlled_soviet_resource_owner_v5",
        "aux_resource_owner_mode": "trial_model_controlled", "aux_resource_callback_token": "fixture-e00000000",
        "aux_resource_callback_sequence": "27", "aux_game_time": "10", "aux_resource_callback_game_time": "10",
        "aux_resource_balance_getter": "Player_GetResource", "aux_resource_income_getter": "Player_GetResourceRate",
        "aux_resource_clock_getter": "World_GetGameTime", "aux_resource_clock_units": "game_seconds",
        "aux_resource_income_units": "resource_per_game_second",
        "aux_resource_income_semantics": "engine_Player_GetResourceRate_not_independently_upkeep_adjusted",
        "aux_resource_income_units_source": "local_official_BIA_ScarFunctions_API_Player_GetResourceRate_per_second",
        "aux_manpower": "390", "aux_munition": "0", "aux_fuel": "20",
        "aux_manpower_rate": "6.5", "aux_munition_rate": "0.1", "aux_fuel_rate": "0.2",
        "aux_squads": "5:2", "aux_squad_count": "1", "aux_squad_motion": "5,0,0,0,1,0,0,0,0,0",
        "aux_entity_visibility_verified": "1", "aux_visible_entities": "9", "aux_visible_squads": "",
        "aux_resource_population_available": "1", "aux_resource_population_used": "4", "aux_resource_population_cap": "100",
        "aux_information_schema": "controlled_player_information_v1"}
    information = {"schema": "controlled_player_information_v1", "player_id": 1003, "game_time": 10,
                   "domains": {"public_vp": {"available": True, "teams": []}, "queue": {"available": False, "value": None}}}
    value["aux_information_hex"] = json.dumps(information).encode().hex()
    return value


def parse(value=None):
    value = fields() if value is None else value
    return parse_auxiliary(";".join(f"{k}={v}" for k, v in value.items()), owner=1003,
        expected_token="fixture-e00000000", ack_sequence=27, ack_status="ok",
        request_points_payload="0.0,0.0,0.0", command_path="fixture-command", ack_path="fixture-ack")


def row():
    return {"game_state": 0, "world_ticks": 77, "sample_completed_world_ticks": 82,
            "seq": 1, "own_auxiliary": parse(),
            "visibility": {"usable": True, "observer_player_id": 1003},
            "entities": [{"id": 1, "owner_id": 1003}, {"id": 2, "owner_id": 1003},
                         {"id": 9, "owner_id": None, "visible": True}]}


def players():
    return [{"index": 1, "player_id": 1003, "team_zero_based": 0, "race": "soviet",
             "human": True, "ai_is_ai_player": False, "ai_enabled": False},
            {"index": 2, "player_id": 1001, "team_zero_based": 1, "race": "german",
             "human": False, "ai_is_ai_player": True, "ai_enabled": True,
             "difficulty_applied": True, "ai_difficulty": 0}]


def fixture_prediction(opcode):
    return {"opcode": opcode, "actor": 1, "target_kind": 0, "target": 2,
            "production": 1, "build": 1, "upgrade": 1, "ability": 1,
            "direction": 0, "queue": 0, "movement_variant": 0,
            "position": [256.0, 128.0], "selection": [False, True, False]}


FRAME = {"keys": [("entity", 1), ("squad", 5), ("entity", 9)], "present": [True] * 3,
         "actor_types": [1, 2, -1]}
VOCAB = {"production": {"unknown": 0, "sbps:unit": 1}, "build": {"unknown": 0, "ebps:building": 1},
         "upgrade": {"unknown": 0, "upgrade:u": 1}, "ability": {"unknown": 0, "abilities:a": 1}}
PATHS = {"sbps:unit": "unit", "ebps:building": "building", "upgrade:u": "u", "abilities:a": "a"}


class Contracts(unittest.TestCase):
    def test_observer_torn_read_retries_then_accepts_current_same_token(self):
        calls = []
        valid = SimpleNamespace(mtime=100.0, token="episode", players=players())
        values = iter((None, valid))
        adapter = SimpleNamespace(observer_status=lambda session: (calls.append(session), next(values))[1])
        with patch("evaluation.native_match.time.time", return_value=100.1), \
                patch("evaluation.native_match.time.monotonic", return_value=5.0), \
                patch("evaluation.native_match.time.sleep") as sleep:
            self.assertIs(fresh_observer(adapter, "owned", expected_token="episode"), valid)
            self.assertEqual(calls, ["owned", "owned"])
            sleep.assert_called_once_with(0.005)

    def test_observer_stale_future_and_token_mismatch_are_not_accepted(self):
        for stamp in (89.9, 100.1):
            observer = SimpleNamespace(mtime=stamp, token="episode")
            adapter = SimpleNamespace(observer_status=lambda session: observer)
            with self.subTest(stamp=stamp), \
                    patch("evaluation.native_match.time.time", return_value=100.0), \
                    patch("evaluation.native_match.time.monotonic", side_effect=(5.0, 5.5, 7.0)), \
                    patch("evaluation.native_match.time.sleep") as sleep:
                with self.assertRaisesRegex(ValueError, "two seconds"):
                    fresh_observer(adapter, "owned", expected_token="episode")
                sleep.assert_called_once_with(0.005)
        adapter = SimpleNamespace(observer_status=lambda session: SimpleNamespace(mtime=100.0, token="different"))
        with patch("evaluation.native_match.time.time", return_value=100.0), \
                patch("evaluation.native_match.time.monotonic", return_value=5.0), \
                patch("evaluation.native_match.time.sleep") as sleep:
            with self.assertRaisesRegex(ValueError, "token changed"):
                fresh_observer(adapter, "owned", expected_token="episode")
            sleep.assert_not_called()

    def test_ai_disabled_controlled_resources_and_unknown_availability(self):
        aux = parse(); validate_binding(aux, 1003)
        self.assertFalse(aux["resource_player_ai_enabled"])
        self.assertFalse(aux["player_information"]["domains"]["queue"]["available"])
        self.assertIsNone(aux["player_information"]["domains"]["queue"]["value"])

    def test_old_ai_v4_enabled_or_foreign_getter_rejected(self):
        for changes in ({"aux_resource_player_ai_enabled": "1"}, {"aux_resource_player_id": "1004"},
                        {"aux_resource_producer_version": "soviet_ai_resource_owner_v1"},
                        {"aux_resource_owner_mode": "collection"}):
            value = fields(); value.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError): parse(value)

    def test_request_token_sequence_duplicate_and_source_hash(self):
        for changes in ({"aux_resource_callback_token": "fake"}, {"aux_resource_callback_sequence": "28"}):
            value = fields(); value.update(changes)
            with self.assertRaises(ValueError): parse(value)
        with self.assertRaises(ValueError): parse_fields("x=1;x=2")
        aux = parse(); aux["resource_source"]["ack_message"] += ";tampered=1"
        with self.assertRaises(ValueError): validate_binding(aux, 1003)

    def test_information_owner_clock_nonfinite_and_stock_incomplete(self):
        value = fields()
        information = {"schema": "controlled_player_information_v1", "player_id": 1004, "game_time": 10}
        value["aux_information_hex"] = json.dumps(information).encode().hex()
        with self.assertRaises(ValueError): parse(value)
        value = fields(); value["aux_information_hex"] = b'{"x":NaN}'.hex()
        with self.assertRaises(ValueError): parse(value)
        value = fields(); value["aux_manpower"] = "nan"
        with self.assertRaises(ValueError): parse(value)

    def test_all_masked_actor_hidden_target_and_cancel_rejected(self):
        prediction = fixture_prediction(38); prediction["target_kind"] = 1
        frame = copy.deepcopy(FRAME); frame["present"][1] = False
        with self.assertRaises(ValueError): bind_prediction(prediction, frame, row(), verify_roles(players()), VOCAB, PATHS)
        value = row(); value["entities"][2]["visible"] = False
        with self.assertRaises(ValueError): bind_prediction(prediction, FRAME, value, verify_roles(players()), VOCAB, PATHS)
        prediction = fixture_prediction(46)
        with self.assertRaisesRegex(ValueError, "queue_index"): bind_prediction(prediction, FRAME, row(), verify_roles(players()), VOCAB, PATHS)

    def test_basic_model_decisions_bind_actual_transport(self):
        for opcode, actor, target_kind, expected in ((3, 0, 0, "BUILD_SQUAD"), (38, 1, 1, "MOVE"),
                (42, 1, 2, "FULL_CAPTURE"), (43, 1, 2, "ATTACK_ENTITY"), (47, 1, 1, "ATTACK_MOVE"),
                (54, 1, 0, "RETREAT")):
            prediction = fixture_prediction(opcode)
            prediction.update(actor=actor, target_kind=target_kind)
            with self.subTest(opcode=opcode):
                action, context, bound = bind_prediction(prediction, FRAME, row(), verify_roles(players()), VOCAB, PATHS)
                self.assertEqual(bound["transport"], expected)
                self.assertEqual(context.player_id, 1003)
                self.assertFalse(bound["effect_verified"])

    def test_world_position_is_not_scaled_twice(self):
        prediction = fixture_prediction(38); prediction["target_kind"] = 1
        action, _, bound = bind_prediction(prediction, FRAME, row(), verify_roles(players()), VOCAB, PATHS)
        self.assertEqual(action.position, (256.0, 0.0, 128.0))
        self.assertEqual(bound["fields"]["x"], 256.0)
        self.assertEqual(bound["fields"]["z"], 128.0)

    def test_full_rgd_to_typed_shortname_preserves_symbol_and_input(self):
        paths = {"sbps:294": "sbps/races/soviet/combat_engineer_squad_mp.rgd",
                 "ebps:104": "ebps\\races\\soviet\\buildings\\barracks_mp.rgd",
                 "upgrade:15": "upgrade/soviet/u.rgd", "abilities:13": "abilities/soviet/a.rgd"}
        before = copy.deepcopy(paths)
        self.assertEqual(normalize_blueprint_paths(paths), {"sbps:294": "combat_engineer_squad_mp",
            "ebps:104": "barracks_mp", "upgrade:15": "u", "abilities:13": "a"})
        self.assertEqual(paths, before)
        production_paths = dict(PATHS, **{"sbps:unit": "sbps/races/soviet/combat_engineer_squad_mp.rgd"})
        predicted = fixture_prediction(3); predicted["actor"] = 0
        _, _, bound = bind_prediction(predicted, FRAME, row(), verify_roles(players()), VOCAB, production_paths)
        self.assertEqual(bound["fields"]["blueprint"], "combat_engineer_squad_mp")

    def test_ambiguous_basename_or_wrong_rgd_type_cannot_execute(self):
        for paths in ({"sbps:unit": "ebps/races/soviet/unit.rgd"},
                      {"sbps:unit": "sbps/races/soviet/unit.rgd", "sbps:other": "sbps/races/german/unit.rgd"},
                      {"sbps:unit": "sbps/../unit.rgd"}):
            prediction = fixture_prediction(3); prediction["actor"] = 0
            with self.subTest(paths=paths), self.assertRaisesRegex(ValueError, "shortname"):
                bind_prediction(prediction, FRAME, row(), verify_roles(players()), VOCAB, paths)
        # Ambiguity is type-specific: BP_GetSquadBlueprint and
        # BP_GetEntityBlueprint are distinct native getter namespaces.
        self.assertEqual(normalize_blueprint_paths({"sbps:a": "sbps/a/unit.rgd", "ebps:b": "ebps/b/unit.rgd"}),
                         {"sbps:a": "unit", "ebps:b": "unit"})

    def test_no_ai_vs_ai_or_hard_enemy_is_model_trial(self):
        for mutate in (lambda p: p[0].update(ai_enabled=True), lambda p: p[1].update(ai_difficulty=1),
                       lambda p: p[1].update(human=True), lambda p: p[1].update(player_id=1003)):
            value = players(); mutate(value)
            with self.assertRaises(ValueError): verify_roles(value)

    def test_natural_model_win_requires_commands_roles_and_original_winner(self):
        observation = SimpleNamespace(terminal_reason="natural", winner_team=1, winner_source="scar_vp_tickers")
        roles = verify_roles(players())
        self.assertTrue(natural_result(observation, roles, model_acknowledgements=2, sampled_frames=5, roles_unchanged=True)["model_win"])
        for attempts, unchanged in ((0, True), (2, False)):
            self.assertFalse(natural_result(observation, roles, model_acknowledgements=attempts, sampled_frames=5, roles_unchanged=unchanged)["model_win"])
        observation.terminal_reason = "timeout"
        self.assertFalse(natural_result(observation, roles, model_acknowledgements=2, sampled_frames=5, roles_unchanged=True)["model_win"])

    def test_empty_raw_reason_requires_explicit_native_poll_terminal_and_winner(self):
        roles = verify_roles(players())
        observation = SimpleNamespace(terminal_reason="", winner_team=2, winner_source="scar_ccm_winning_team")
        result = natural_result(observation, roles, model_acknowledgements=0, sampled_frames=5,
                                roles_unchanged=True, native_poll_terminal=True)
        self.assertTrue(result["natural_model_game_qualified"])
        self.assertTrue(result["model_loss"])
        self.assertEqual(result["terminal_reason"], "")
        self.assertEqual(result["effective_terminal_reason"], "natural")
        self.assertEqual(result["qualification_source"], "native_poll_terminal_with_ccm_or_vp_winner")
        without = natural_result(observation, roles, model_acknowledgements=0, sampled_frames=5, roles_unchanged=True)
        self.assertFalse(without["natural_model_game_qualified"])
        self.assertEqual(without["terminal_reason"], "")
        self.assertEqual(without["effective_terminal_reason"], "")
        for change in ({"winner_source": "scar_surviving_assets"}, {"winner_team": None},
                       {"terminal_reason": "timeout"}, {"terminal_reason": "forced"}):
            bad = SimpleNamespace(**dict(vars(observation), **change))
            with self.subTest(change=change):
                self.assertFalse(natural_result(bad, roles, model_acknowledgements=2, sampled_frames=5,
                    roles_unchanged=True, native_poll_terminal=True)["natural_model_game_qualified"])
        for frames, unchanged in ((0, True), (5, False)):
            self.assertFalse(natural_result(observation, roles, model_acknowledgements=2, sampled_frames=frames,
                roles_unchanged=unchanged, native_poll_terminal=True)["natural_model_game_qualified"])

    def test_typed_protocol_import_does_not_import_numpy_or_torch(self):
        from evaluation.predicted_commands import protocol
        canonical, decoder = protocol()
        self.assertEqual(set(decoder.POLICY_OPCODES), {3, 5, 11, 13, 15, 38, 39, 42, 43, 44, 45, 46, 47,
                       48, 49, 52, 54, 55, 62, 68, 71, 75, 79, 86, 89})
        for name in ("torch", "numpy", "psutil", "promoter_coh2.event_sampler"):
            self.assertNotIn(name, sys.modules)

    def test_sampler_private_functions_do_not_weaken_old_validator(self):
        def legacy_validator(_auxiliary, _observer):
            raise ValueError("old v4 rejects controlled owner")
        namespace = {"validate_ai_resource_binding": legacy_validator}
        exec("def bind_observer_scalar_state(state, auxiliary, observer):\n"
             "    validate_ai_resource_binding(auxiliary, observer)\n"
             "    return dict(state, resources=dict(auxiliary['resources']))\n"
             "class Original:\n"
             "    @staticmethod\n"
             "    def _exact_auxiliary_error(auxiliary, observer):\n"
             "        try: validate_ai_resource_binding(auxiliary, observer)\n"
             "        except ValueError as error: return str(error)\n"
             "        return ''\n"
             "    def sample(self):\n"
             "        return bind_observer_scalar_state({},self.auxiliary,1003)\n", namespace)
        original = namespace["Original"]
        adapted = sampler_type(original)
        require_auxiliary = parse()
        self.assertIn("old v4", original._exact_auxiliary_error(require_auxiliary, 1003))
        self.assertEqual(adapted._exact_auxiliary_error(require_auxiliary, 1003), "")
        instance = original(); instance.auxiliary = require_auxiliary
        instance.__class__ = adapted
        self.assertEqual(instance.sample()["resources"], require_auxiliary["resources"])
        self.assertIs(original._exact_auxiliary_error.__globals__["validate_ai_resource_binding"], legacy_validator)
        self.assertIs(original.sample.__globals__["bind_observer_scalar_state"], namespace["bind_observer_scalar_state"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
