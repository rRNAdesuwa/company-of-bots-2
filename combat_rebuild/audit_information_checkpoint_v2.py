"""Read a verified partial checkpoint; report real supervised families and state."""
import argparse,json
from collections import Counter
from pathlib import Path
import torch
from .compact import sha,write_json
from .train import Data
from .policy_information_v2 import EncoderContract,CombatPolicy,Vocabulary,verify_parameter_separation
from .information_selector_v2 import InformationSelector

def run(root):
    root=Path(root);receipt=json.loads((root/'LATEST_PARTIAL_CHECKPOINT.json').read_bytes())
    assert sha(receipt['path'])==receipt['sha256'] and receipt['reloaded_exact']
    state=torch.load(receipt['path'],map_location='cpu',weights_only=False)
    c=EncoderContract();c.fields=Vocabulary(state['fields']);c.categories=Vocabulary(state['categories'])
    selector=InformationSelector(state['symbols'],state['blueprints'],width=state['selector_width'],content_width=state['width'])
    combat=CombatPolicy(c,state['width'])
    selector.load_state_dict(state['information']);combat.load_state_dict(state['combat'])
    verify_parameter_separation(selector,combat)
    m=json.loads((root/'MANIFEST.json').read_bytes());data=Data([g['compact'] for g in m['games']],c)
    used={tuple(x) for x in state['combat_used']}
    labels=[r for r in data.labels if (r['game'],r['ordinal']) in used]
    assert len(labels)==len(used)
    parameters={}
    for family,model in [('information',selector),('combat',combat)]:
        optimizer=state[family+'_optimizer'];ids=[i for g in optimizer['param_groups'] for i in g['params']]
        names=list(model.named_parameters());assert len(ids)==len(names)
        parameters[family]={name:dict(requires_grad=p.requires_grad,
            optimizer_has_state=i in optimizer['state'],
            momentum_l1=float(optimizer['state'].get(i,{}).get('exp_avg',torch.tensor(0.)).abs().sum()))
            for i,(name,p) in zip(ids,names)}
    out=dict(partial_checkpoint=receipt,supervised_unique_commands=len(labels),
        actual_supervised_opcodes=Counter(str(r['decision']['opcode']) for r in labels),
        actual_supervised_arguments=Counter(r['decision']['argument_symbol'] for r in labels if r['decision'].get('argument_symbol')),
        all_parameters_trainable=all(p['requires_grad'] for f in parameters.values() for p in f.values()),
        independent_parameter_storage=True,parameters=parameters,
        limitation='Optimizer state and supervised labels prove training activity, not autonomous action quality or successful combat.',
        data_retained=True)
    write_json(root/f"CHECKPOINT_TRAINING_AUDIT_{state['combat_steps']:06d}.json",out)
    print(json.dumps({k:v for k,v in out.items() if k!='parameters'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();run(a.root)
