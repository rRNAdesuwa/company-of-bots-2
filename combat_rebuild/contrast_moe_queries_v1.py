"""Diagnostic query intervention; assisted scores are not autonomous ability."""
import json,time
from collections import Counter,defaultdict
from pathlib import Path
import torch
from .compact import W,sha,write_json
from .train import Data
from .policy_moe_v1 import EncoderContract,Vocabulary,CombatPolicy,encode_inputs
from .sparse_experts_v1 import MoEConfig
from .information_selector_v7 import InformationSelector,needed_request
from .information_training_io_v2 import Inputs
from .query_input_v3 import QuerySession
from .query_curriculum_v5 import trajectory
from .train_information_v4 import acquire,exposed_label
from .learning_query_v4 import predict
from .action_family_sampling_v1 import family


@torch.no_grad()
def run():
    root=W/'combat_rebuild/train_cycle_20261026';probe=root/'heldout_probe_001'
    prior=json.loads((probe/'RESULT.json').read_bytes());snapshot=probe/'partial_snapshot.pt'
    assert sha(snapshot)==prior['checkpoint_sha256']
    state=torch.load(snapshot,map_location='cpu',weights_only=False)
    manifest=json.loads((root/'moe_run_001/MANIFEST.json').read_bytes());rows=json.loads((probe/'PROBE_ROWS.json').read_bytes())
    torch.set_num_threads(2);contract=EncoderContract();contract.fields=Vocabulary(state['fields']);contract.categories=Vocabulary(state['categories'])
    selector=InformationSelector(state['symbols'],state['blueprints'],width=state['selector_width'],content_width=state['width'])
    model=CombatPolicy(contract,state['width'],MoEConfig(**state['moe']));model.load_state_dict(state['combat'],strict=True);selector.load_state_dict(state['information'],strict=True)
    selector.configure_sampling(temperature=1.,seed=20261026);selector.eval();model.eval()
    games={r['game'] for r in rows};assert games<=set(manifest['holdout_games'])
    data=Data([g['compact'] for g in manifest['games'] if g['game'] in games],contract);inputs=Inputs(data,'cpu')
    counts={mode:defaultdict(Counter) for mode in ('autonomous_cold_queries','assisted_relevant_query')};records=[]
    for n,row in enumerate(rows):
        frame=inputs.frame(row);req=needed_request(row['decision']);name=family(row['decision']['opcode'])
        q=QuerySession(contract.catalogue);q.advance(frame,episode=row['game']);acquire(selector,q)
        observations={'autonomous_cold_queries':q.observation()}
        if req is not None:observations['assisted_relevant_query']=trajectory(row,frame,contract.catalogue)[-1][0]
        else:
            basic=QuerySession(contract.catalogue);basic.advance(frame,episode=row['game']);observations['assisted_relevant_query']=basic.observation()
        item=dict(game=row['game'],index=row['index'],ordinal=row['ordinal'],family=name)
        for mode,obs in observations.items():
            x,px=encode_inputs(contract,selector,obs,data.terrain[row['game']]);d,_=predict(model,x,px,owner=data.readers[row['game']].start['binding']['observer'])
            c=counts[mode][name];c['n']+=1;c['label_exposed']+=int(exposed_label(contract,x,row['decision']))
            op=bool(d and d['opcode']==row['decision']['opcode']);actor=bool(op and d['actor_id']==row['decision']['actor_id']);argument=bool(actor and d.get('argument_symbol')==row['decision'].get('argument_symbol'))
            c['opcode_correct']+=int(op);c['actor_opcode_correct']+=int(actor);c['actor_argument_correct']+=int(argument)
            item[mode]=dict(prediction=d,label_exposed=bool(exposed_label(contract,x,row['decision'])))
        records.append(item)
        if n%25==0:write_json(root/'QUERY_CONTRAST_PROGRESS.json',dict(completed_rows=n,total=len(rows),at=time.time()))
    write_json(root/'QUERY_CONTRAST_1250.json',dict(completed=True,checkpoint_step=state['combat_steps'],checkpoint_sha256=prior['checkpoint_sha256'],counts=counts,records=records,
        identical_checkpoint_and_frames=True,autonomous_mode_is_cold_queries=True,
        assisted_mode_uses_label_actor_and_family_for_query_only=True,assisted_scores_are_not_autonomous_model_ability=True,
        action_argument_not_preloaded=True,training_mutated=False,all_data_retained=True,not_live_combat_evidence=True,finished=time.time()))
    print(json.dumps(counts,ensure_ascii=False))

if __name__=='__main__':run()
