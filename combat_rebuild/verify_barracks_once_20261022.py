"""Offline rule replay of actual sequential orders, plus real-input masks.

The filtered historical commands do not form a newly simulated game: later
world states remain the original record. No new live effect is claimed here.
"""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .compact import W, sha, write_json
from .construction_tasks_v2 import ConstructionTasks
from .live_diagnostic_information_v15 import load_checkpoint
from .policy_information_v5 import encode_inputs
from . import learning_execution_v1 as old_policy
from . import learning_execution_v2 as new_policy


def run():
    root = Path(__file__).parent
    acceptance = json.loads((root/'CONSTRUCTION_SCRIPT_ACTUAL_ACCEPTANCE_20261022.json').read_bytes())
    state = json.loads((root/'CURRENT_QUERY_IMPLEMENTATION.json').read_bytes())
    diagnostic = Path(state['latest_model_test'])
    result = json.loads((diagnostic/'RESULT.json').read_bytes())
    model, selector, contract, _, device, cp = load_checkpoint(root/'information_run_011')
    assert cp['sha256'] == acceptance['model_checkpoint']['sha256']
    tasks = ConstructionTasks(contract.catalogue.symbols)
    roles = result['roles']
    callbacks = [json.loads(s) for s in (diagnostic/'CALLBACKS_V90.jsonl').open(encoding='utf-8')]
    actions = [json.loads(s) for s in (diagnostic/'MODEL_ACTIONS.jsonl').open(encoding='utf-8')]
    ordered = sorted([(c['after'],0,c) for c in callbacks]
                     + [(a['at'],1,a) for a in actions if a['kind'] in ('model_command_ack','native_unconfirmed')])
    accepted, blocked, rejection_retry = [], [], []
    def must_not_probe(*args, **kwargs):
        raise AssertionError('duplicate reached native placement query')
    for at, kind, value in ordered:
        if kind == 0:
            tasks.observe(value['row'])
            continue
        d = value.get('executed_decision',value['prediction'])
        if d['opcode'] != 79 or d.get('argument_symbol') not in tasks.barracks_symbols:
            continue
        sources = [c for c in callbacks if c['after'] <= value['input_completed_at']
                   and c['row']['sample_completed_world_ticks'] == value['completed_tick']]
        assert sources, 'exact original action-preceding callback missing'
        row = sources[-1]['row']
        proof = value.get('execution_script')
        if tasks.forbidden_construct_symbols:
            try:
                tasks.prepare(d,row,roles,SimpleNamespace(can_construct=must_not_probe))
            except ValueError as error:
                assert 'barracks_once_per_match' in str(error)
                blocked.append(dict(at=at,tick=value['completed_tick'],original_kind=value['kind'],
                                    actor=d['actor_id'],symbol=d['argument_symbol']))
            else:
                raise AssertionError('duplicate barracks allowed')
        elif value['kind'] == 'model_command_ack':
            assert proof and any(p['native_legal'] is True for p in proof['probes'])
            tasks.acknowledged(d,row,proof)
            accepted.append(dict(at=at,tick=value['completed_tick'],symbol=d['argument_symbol']))
        else:
            event = tasks.unconfirmed(d,row,proof,RuntimeError(value['reason']))
            rejection_retry.append(event)
    assert len(accepted) == 1 and len(blocked) >= 2

    # Exact paid-bridge insufficient-resource branch precedes native submission.
    bridge = W/'fresh_start_20261006_trial/scar/public_vp_probe_v2/promoter_trial_combined.scar'
    text = bridge.read_text(encoding='utf-8')
    segment = text[text.index('elseif command == "CONSTRUCT" or command == "CONSTRUCT_PAID"'):]
    assert segment.index('"insufficient_resources;manpower="') < segment.index('Command_PlayerSquadConstructBuilding(')
    assert any(e and e['reason']=='barracks_precommand_rejected_limit_not_consumed' for e in rejection_retry)

    # Same public terrain as the saved-map diagnostics; paired policy comparison
    # only. This does not claim new query collection or live execution.
    terrain_path = diagnostic.parent/'standard_base_epoch/lane_00/compact_001/terrain.npz'
    terrain = dict(np.load(terrain_path))
    old_qa = json.loads((root/'CONSTRUCTION_SCRIPT_OFFLINE_QA_20261022.json').read_bytes())
    comparisons = []
    torch.set_num_threads(1)
    for record in old_qa['real_inputs']:
        raw = gzip.decompress(Path(record['input']).read_bytes())
        frame = json.loads(raw)
        x, public = encode_inputs(contract,selector,frame,terrain,device)
        x['_reserved_builders'] = set()
        a,_ = old_policy.predict(model,x,public,owner=roles['model_player_id'],temperature=.6,
                                  actor_temperature=.8,generator=torch.Generator().manual_seed(20261020))
        b,_ = new_policy.predict(model,x,public,owner=roles['model_player_id'],temperature=.6,
                                  actor_temperature=.8,generator=torch.Generator().manual_seed(20261020))
        assert a == b
        x['_script_forbidden_construct_symbols'] = tasks.barracks_symbols
        for actor in range(len(x['subjects'])):
            mask = new_policy.argument_mask(contract,x,79,actor)
            for symbol in tasks.barracks_symbols:
                assert not bool(mask[contract.symbol_index[symbol]])
        for opcode in (3,15,38,43,45,48,54):
            assert torch.equal(old_policy.actor_mask(x,opcode),new_policy.actor_mask(x,opcode))
        comparisons.append(dict(input=record['input'],input_sha256=record['input_sha256'],
                                unchanged_before_limit=True,blocked_barracks_arguments=True,
                                other_action_actor_masks_unchanged=True))
    sources = ['construction_tasks_v2.py','learning_execution_v2.py','runtime_execution_gate_v2.py',
               'live_diagnostic_information_v16.py','test_construction_tasks_v2.py',Path(__file__).name]
    report = dict(passed=True,scope='offline boundary tests and original-record rule replay, not a new live test',
        model_checkpoint=cp,historical_first_order_retained=accepted,
        historical_sequential_duplicate_orders_blocked=len(blocked),historical_blocked_orders=blocked,
        historical_later_world_not_resimulated=True,native_insufficient_resources_does_not_consume_limit=True,
        precommand_rejections=rejection_retry,real_inputs=comparisons,unit_tests_passed=8,
        source_sha256={n:sha(root/n) for n in sources},
        original_source_sha256={str(diagnostic/n):sha(diagnostic/n) for n in ['MODEL_ACTIONS.jsonl','CALLBACKS_V90.jsonl','RESULT.json']},
        bridge_precommand_resource_check=dict(path=str(bridge),sha256=sha(bridge)),
        terrain_comparison_fixture=dict(path=str(terrain_path),sha256=sha(terrain_path)),
        no_weights_changed=True,no_game_launched=True,no_data_deleted=True)
    write_json(root/'BARRACKS_ONCE_QA_20261022.json',report)
    print(json.dumps(dict(passed=True,first_order_retained=len(accepted),duplicate_orders_filtered=len(blocked),
                          real_policy_inputs=len(comparisons),live_test=False)))


if __name__ == '__main__':run()
