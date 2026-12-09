"""Actual chronological frames: recurrent gradient, no future-frame input."""
import json
import torch
from .compact import W,write_json
from .train import Data
from .policy_moe_v1 import EncoderContract,encode_inputs
from .information_selector_v7 import InformationSelector,needed_request
from .information_training_io_v2 import Inputs
from .role_strategy_moe_v1 import CombatPolicy,RoleStrategyConfig,MemorySession
from .query_input_v3 import QuerySession
from .query_curriculum_v5 import trajectory
from .learning_supervision_v5 import loss
from .sparse_experts_v1 import routing_loss,clear_routing_losses


def run():
    torch.set_num_threads(2);torch.manual_seed(20261026)
    root=W/'combat_rebuild/train_cycle_20261026'
    inventory=json.loads((root/'INVENTORY.json').read_bytes());source=next(g for g in inventory['games'] if not g['existing_holdout'])
    contract=EncoderContract();data=Data([source['compact']],contract);inputs=Inputs(data,'cpu')
    rows=[];seen=set()
    for row in sorted(data.labels,key=lambda r:(r['index'],r['ordinal'])):
        if row['index'] in seen:continue
        seen.add(row['index']);frame=inputs.frame(row)
        if rows and frame['completed_tick']<=rows[-1][1]:continue
        rows.append((row,frame['completed_tick']));contract.fit_facts(frame['facts'])
        if len(rows)==6:break
    assert len(rows)==6
    selector=InformationSelector(contract.symbols,sorted(contract.catalogue.data['entries']),content_width=128)
    model=CombatPolicy(contract,128,RoleStrategyConfig(unit_experts=32));session=MemorySession();objectives=[];proof=[]
    for row,tick in rows:
        frame=inputs.frame(row);q=QuerySession(contract.catalogue);q.advance(frame,episode=row['game'])
        obs=trajectory(row,frame,contract.catalogue)[-1][0] if needed_request(row['decision']) else q.observation()
        x,px=encode_inputs(contract,selector,obs,data.terrain[row['game']])
        seconds=next((f['value'] for f in obs['facts'] if f['subject']=='own_hud' and f['field']=='game_seconds' and f['knowledge']=='current'),None)
        previous,delta=session.before(row['game'],tick,seconds)
        x.update(_strategic_state=previous,_strategic_delta_seconds=delta)
        task,_=loss(model,x,px,row['decision']);objective=task+routing_loss(model)
        assert bool(torch.isfinite(objective));objectives.append(objective)
        session.commit(tick,model.next_strategy,seconds);clear_routing_losses(model)
        proof.append(dict(game=row['game'],input_index=row['index'],input_completed_tick=tick,previous_state_tick=proof[-1]['input_completed_tick'] if proof else None,ordinal=row['ordinal'],opcode=row['decision']['opcode']))
    (torch.stack(objectives).mean()).backward()
    recurrent_grad=float(model.strategy.cell.weight_hh.grad.abs().sum())
    assert recurrent_grad>0 and torch.isfinite(model.strategy.cell.weight_hh.grad).all()
    reset,_=session.before('new_game_for_reset_check',0,0.);assert reset is None
    write_json(root/'ROLE_STRATEGY_REAL_SEQUENCE_QA.json',dict(passed=True,frames=proof,actual_recurrent_weight_gradient_l1=recurrent_grad,
        strict_chronology=True,episode_reset_verified=True,future_frame_inputs=False,full_training_completed=False,combat_ability_proved=False,all_data_retained=True))

if __name__=='__main__':run()
