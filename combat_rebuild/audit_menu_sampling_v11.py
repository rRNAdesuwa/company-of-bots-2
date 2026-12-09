"""Audit the actual runtime sampling policy, distinct from greedy validation."""
import argparse,json,time
from pathlib import Path
import torch
from .compact import sha,write_json
from .train import Data
from .information_training_io_v2 import Inputs
from .information_selector_v7 import InformationSelector
from .policy_information_v5 import EncoderContract,CombatPolicy,Vocabulary,encode_inputs
from . import evaluate_information_v8 as evaluation
from .learning_query_v4 import predict

def run(root):
    root=Path(root);result=json.loads((root/'RESULT.json').read_bytes());assert result['completed']
    cp=result['checkpoint'];assert sha(cp['path'])==cp['sha256']
    state=torch.load(cp['path'],map_location='cpu',weights_only=False)
    c=EncoderContract();c.fields=Vocabulary(state['fields']);c.categories=Vocabulary(state['categories'])
    selector=InformationSelector(state['symbols'],state['blueprints']);selector.load_state_dict(state['information']);selector.configure_sampling(temperature=1.,seed=20261020)
    model=CombatPolicy(c,64);model.load_state_dict(state['combat'])
    manifest=json.loads((root/'MANIFEST.json').read_bytes());assert all(sha(p)==v for p,v in manifest['source_pins'].items())
    data=Data([g['compact'] for g in manifest['games']],c);inputs=Inputs(data,'cpu')
    rows=[r for r in data.labels if r['game'] in manifest['holdout_games']]
    torch.set_num_threads(1);seed=20261020;generator=torch.Generator().manual_seed(seed)
    def actual_policy(model,x,px,*,owner):
        return predict(model,x,px,owner=owner,temperature=.6,actor_temperature=.8,generator=generator)
    # Process-local evaluator injection. No model, source file or label changes.
    evaluation.predict=actual_policy
    evaluation.encode_inputs=encode_inputs
    def progress(**value):
        value['updated']=time.time();write_json(root/'MENU_POLICY_AUDIT_PROGRESS.json',value);print(json.dumps(value),flush=True)
    metrics=evaluation.evaluate(selector,model,inputs,rows,progress,sequential=True)
    predicted=metrics['predicted_opcodes_per_frame']
    families={k:sum(predicted.get(str(op),0) for op in ops) for k,ops in
              dict(production=[3],construction=[79],skills=[13,48],research=[15,45],attack=[43,47]).items()}
    report=dict(completed=True,checkpoint_sha256=cp['sha256'],sampling_seed=seed,temperature=.6,actor_temperature=.8,
        independent_query_model=True,query_temperature=1.,query_sampling_seed=20261020,query_sampling_candidate=True,query_handler_version=3,teacher_actor_or_action_in_inference=False,actual_sampling_policy_metrics=metrics,
        emitted_action_families=families,all_core_families_emitted=all(families.values()),
        bounded_diagnostic_only=True,combat_ability_proved=False,greedy_qualification_unchanged=result['short_test_eligible'],
        auditor_sha256=sha(__file__),predictor_sha256=sha(Path(__file__).with_name('learning_query_v4.py')),capture_binding_sha256=sha(Path(__file__).with_name('actions_public_capture_v2.py')),availability_sha256=sha(Path(__file__).with_name('queried_option_availability_v1.py')),encoder_sha256=sha(Path(__file__).with_name('policy_information_v5.py')))
    write_json(root/'MENU_POLICY_AUDIT.json',report);print(json.dumps(dict(families=families,macro=metrics['macro_opcode_recall'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();run(a.root)
