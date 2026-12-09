"""Real admitted-frame disclosure checks; mutations are isolated QA only."""
import copy, hashlib, json
from collections import Counter
from .compact import W, canonical, write_json, sha
from .train import Data
from .query_input import QuerySession, Request, KINDS
from .query_curriculum import plan


def run():
    root=W/'combat_rebuild';manifest=json.loads((root/'rebuild_run_003/training/MANIFEST.json').read_bytes())
    data=Data([g['compact'] for g in manifest['games']]);seen=set();checks=[];types=Counter()
    for row in data.labels:
        key=(row['game'],row['decision']['opcode'])
        if key in seen:continue
        seen.add(key)
        frame=data.readers[row['game']].read(data.indices[row['game']][row['index']])
        q=QuerySession(data.contract.catalogue);q.advance(frame,episode=row['game'])
        basic=q.observation();private=copy.deepcopy(frame)
        changed=0
        for f in private['facts']:
            if f['domain'] in ('unit_health','unit_members','unit_equipment','unit_veterancy','abilities_upgrades','production_reinforcement','technology_commander'):
                f['value']=None;f['knowledge']='unknown';changed+=1
        shadow=QuerySession(data.contract.catalogue);shadow.advance(private,episode=row['game'])
        assert canonical(shadow.observation())==canonical(basic),'unrequested detail affected basic input'
        answers=[]
        for request in plan(row['decision'],frame):
            response=q.answer(request);types[request.kind]+=1
            assert response['completed_tick']==frame['completed_tick']
            answers.append(dict(request=request.__dict__,status=response['status'],facts=len(response['facts']),
                                source_observer_sha256=response['source_observer_sha256'],content_sha256=response['content_sha256']))
        # Unknown/future lifecycle is verified on a private QA copy, not data.
        following=copy.deepcopy(frame);following['completed_tick']+=1
        q.advance(following,episode=row['game'])
        assert not any(f['domain'] in ('unit_health','unit_members') and f['knowledge']=='current' for f in q.observation()['facts'])
        checks.append(dict(game=row['game'],input_index=row['index'],real_command_ordinal=row['ordinal'],
                           basic_sha256=hashlib.sha256(canonical(basic)).hexdigest(),
                           withheld_fields_mutated_in_QA_only=changed,answers=answers))
    result=dict(passed=True,real_frames=len(checks),query_kind_counts=types,checks=checks,
        all_original_data_unchanged=True,mutations_are_QA_only=True,live_acquisition_claimed=False,
        query_intent_is_generated_curriculum_not_AI_trace=True,catalogue_sha256=sha(root/'PUBLIC_ARMY_CATALOGUE.json'))
    write_json(root/'QUERY_REAL_DISCLOSURE_QA.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))


if __name__=='__main__':run()
