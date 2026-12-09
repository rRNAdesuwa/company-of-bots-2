"""One bounded, frozen held-out probe; never deploy or mutate running training."""
import argparse,hashlib,io,json,random,time,os
from collections import defaultdict
from pathlib import Path
import torch
from .compact import sha,write_json
from .train import Data
from .information_training_io_v2 import Inputs
from .information_selector_v7 import InformationSelector
from .policy_moe_v1 import EncoderContract,Vocabulary,CombatPolicy,encode_inputs,verify_parameter_separation,SCHEMA
from .sparse_experts_v1 import MoEConfig
from .action_family_sampling_v1 import family
from .learning_query_v4 import predict
from . import evaluate_information_v8 as evaluation


def run(training,output):
    training=Path(training);output=Path(output);output.mkdir(exist_ok=False)
    torch.set_num_threads(2);started=time.time()
    manifest=json.loads((training/'MANIFEST.json').read_bytes())
    # Open one immutable byte image. Atomic replacement of the trainer's path
    # cannot mix tensors from two optimizer steps in this snapshot.
    blob=(training/'partial.pt').read_bytes();digest=hashlib.sha256(blob).hexdigest()
    state=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
    assert state['schema']==SCHEMA and state['manifest_sha256']==sha(training/'MANIFEST.json')
    snapshot=output/'partial_snapshot.pt';snapshot.write_bytes(blob);del blob
    assert sha(snapshot)==digest
    for source,expected in manifest['source_pins'].items():assert sha(source)==expected,source
    contract=EncoderContract();contract.fields=Vocabulary(state['fields']);contract.categories=Vocabulary(state['categories'])
    assert contract.symbols==state['symbols']
    selector=InformationSelector(state['symbols'],state['blueprints'],width=state['selector_width'],content_width=state['width'])
    combat=CombatPolicy(contract,state['width'],MoEConfig(**state['moe']))
    selector.load_state_dict(state['information'],strict=True);combat.load_state_dict(state['combat'],strict=True)
    selector.configure_sampling(temperature=1.,seed=20261026);verify_parameter_separation(selector,combat)
    holdout=set(manifest['holdout_games']);assert not holdout & set(manifest['train_games'])
    data=Data([g['compact'] for g in manifest['games'] if g['game'] in holdout],contract)
    groups=defaultdict(list)
    for row in data.labels:groups[family(row['decision']['opcode'])].append(row)
    rng=random.Random(202610261);rows=[r for key in sorted(groups) for r in rng.sample(groups[key],min(16,len(groups[key])))]
    write_json(output/'PROBE_ROWS.json',rows)
    def progress(**value):
        write_json(output/'PROGRESS.json',dict(value,pid=os.getpid(),updated=time.time(),checkpoint_step=state['combat_steps']))
    evaluation.encode_inputs=encode_inputs;evaluation.predict=predict
    metrics=evaluation.evaluate(selector,combat,Inputs(data,'cpu'),rows,progress,sequential=True)
    result=dict(completed=True,checkpoint_step=state['combat_steps'],checkpoint_sha256=digest,checkpoint_snapshot=str(snapshot),
        checkpoint_partial=state['partial'],sampled_rows=len(rows),whole_game_holdout=True,training_mutated=False,
        exploratory_probe_not_full_validation=True,training_completed=False,not_live_combat_evidence=True,
        metrics=metrics,all_data_retained=True,started=started,finished=time.time())
    write_json(output/'RESULT.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--training',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.training,a.output)
