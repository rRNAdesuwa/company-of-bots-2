"""Full held-out chronological query-only audit, not a gameplay claim."""
import json,time
from collections import defaultdict
import torch
from .compact import W,write_json,sha
from .train import Data
from .information_training_io_v2 import Inputs
from .information_selector_v4 import InformationSelector
from .policy_information_v2 import EncoderContract,CombatPolicy,Vocabulary
from .train_information_v4 import evaluate

def run():
    torch.set_num_threads(1);root=W/'combat_rebuild/information_selector_temporal_v4'
    result=json.loads((root/'RESULT.json').read_bytes())
    state=torch.load(result['source_checkpoint'],map_location='cpu',weights_only=False)
    assert sha(result['source_checkpoint'])==result['source_sha256']
    query=torch.load(result['checkpoint'],map_location='cpu',weights_only=False)
    c=EncoderContract();c.fields=Vocabulary(state['fields']);c.categories=Vocabulary(state['categories'])
    selector=InformationSelector(state['symbols'],state['blueprints']);selector.load_state_dict(query['information'])
    combat=CombatPolicy(c,64);combat.load_state_dict(state['combat'])
    manifest=json.loads((W/'combat_rebuild/information_run_005/MANIFEST.json').read_bytes())
    data=Data([g['compact'] for g in manifest['games']],c);inputs=Inputs(data,'cpu')
    valid=[r for r in data.labels if r['game'] in manifest['holdout_games']]
    def progress(**value):
        value['updated']=time.time();write_json(root/'FULL_QUERY_AUDIT_PROGRESS.json',value);print(json.dumps(value),flush=True)
    results={}
    for sequential in (False,True):
        results['sequential' if sequential else 'cold']=evaluate(selector,combat,inputs,valid,progress,sequential=sequential,query_only=True)
    write_json(root/'FULL_QUERY_AUDIT.json',dict(completed=True,checkpoint_sha256=result['sha256'],**results))
if __name__=='__main__':run()
