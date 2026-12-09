"""Current visible squads are legal targets; last-seen squads are not.

Extend the pointer table without changing the original admitted fact record.
Positions use only individually visible members, never hidden squad centres.
The same function is used for saved training frames and live model input.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from .compact import canonical,require,read_frame


def augment(frame, observer_row):
    return _augment_verified(frame, observer_row, hashlib.sha256(canonical(observer_row)).hexdigest())


def _augment_verified(frame, observer_row, original_row_sha256):
    require(original_row_sha256==frame['observer_row_sha256'],
            'target binding callback differs from admitted input')
    require(observer_row['sample_completed_world_ticks']==frame['completed_tick'], 'binding callback time differs')
    out=dict(frame,bindings=deepcopy(frame['bindings']))
    facts={(f['domain'],f['subject'],f['field']):f for f in frame['facts'] if f['knowledge']=='current'}
    def value(domain,subject,field):return facts.get((domain,subject,field),{}).get('value')
    existing={(c['kind'],c['runtime_id']) for c in out['bindings']['candidates']}
    added=[];unbound=[]
    for squad in observer_row['own_auxiliary']['visible_squads']:
        sid=squad['id'];subject='squad:'+str(sid)
        if ('squad',sid) in existing:continue
        require(value('world_visibility_events',subject,'knowledge_scope')=='currently_visible_foreign',
                'callback target lacks admitted current visibility')
        blueprint=value('unit_identity_body',subject,'blueprint')
        require(blueprint is not None,'visible target identity missing')
        coords=[];keys=[];confirmed=[]
        for eid in squad['visible_entity_ids']:
            member='entity:'+str(eid)
            if value('world_visibility_events',member,'knowledge_scope')!='currently_visible_foreign':continue
            confirmed.append(eid)
            x=value('unit_identity_body',member,'position.x');z=value('unit_identity_body',member,'position.z')
            if x is not None and z is not None:
                coords.append((x,z));keys.extend([['unit_identity_body',member,'position.x'],['unit_identity_body',member,'position.z']])
        if not confirmed:
            unbound.append(dict(squad_id=sid,reason='no_current_admitted_visible_member'));continue
        position=[sum(p[i] for p in coords)/len(coords) for i in (0,1)] if coords else None
        candidate=dict(subject=subject,kind='squad',runtime_id=sid,known_relation='visible_foreign',
            blueprint=blueprint,position=position,position_fact_keys=keys,
            position_semantics='currently_visible_member_centroid' if coords else 'unknown',
            visible_member_ids=confirmed,hidden_members_excluded=True)
        out['bindings']['candidates'].append(candidate);added.append(sid)
    out['target_binding_receipt']=dict(schema='visible_squad_binding_v1',added_squad_ids=added,
        observer_row_sha256=frame['observer_row_sha256'],completed_tick=frame['completed_tick'],
        unbound=unbound,original_admitted_facts_unchanged=True,global_input_complete_unchanged=True)
    return out


class FrameReader:
    def __init__(self,compact):
        self.root=Path(compact);self.start=json.loads((self.root/'START.json').read_bytes())
        self.raw=Path(self.start['raw_output'])
        self.context=None
        context_root=self.root
        context_receipt=context_root/'BINDING_CONTEXT_COMPLETE.json'
        if not context_receipt.is_file() and (self.raw/'RAW_PAYLOADS_REMOVED.json').is_file():
            retired=json.loads((self.raw/'RAW_PAYLOADS_REMOVED.json').read_bytes())
            require(retired.get('authorized_by_user') is True and Path(retired['raw'])==self.raw,
                    'retired raw identity differs')
            context_root=Path(retired['compact'])
            other=json.loads((context_root/'START.json').read_bytes())
            require(other['raw_output']==self.start['raw_output'] and
                    all(other['binding'][k]==self.start['binding'][k]
                        for k in ('pid','observer','episode','process_create_time')),
                    'retired context belongs to another game')
            context_receipt=context_root/'BINDING_CONTEXT_COMPLETE.json'
        if context_receipt.is_file():
            receipt=json.loads(context_receipt.read_bytes())
            payload=(context_root/'BINDING_CONTEXT.jsonl').read_bytes()
            require(receipt['schema']=='converted_visible_target_context_v1' and
                    hashlib.sha256(payload).hexdigest()==receipt['sha256'], 'converted target context differs')
            self.context=[json.loads(x) for x in payload.splitlines()]
            require(len(self.context)==receipt['observations'], 'converted context count differs')
            require(hashlib.sha256((context_root/'INDEX.jsonl').read_bytes()).hexdigest()==receipt['index_sha256'],
                    'converted context index differs')
            self.journal=None
        else:
            self.journal=[json.loads(x) for x in (self.raw/'BRACKET_JOURNAL_V94.jsonl').read_bytes().splitlines()]

    def augment_frame(self,frame):
        if self.context is not None:
            value=self.context[frame['original_journal_index']]
            require(value['index']==frame['index'] and value['native_sequence']==frame['native_sequence']
                    and value['completed_tick']==frame['completed_tick'], 'converted target context identity differs')
            row=dict(sample_completed_world_ticks=value['completed_tick'],
                     own_auxiliary=dict(visible_squads=value['visible_squads']))
            return _augment_verified(frame,row,value['observer_row_sha256'])
        from ai_live_ui_replayer_v102 import read_callback
        j=self.journal[frame['original_journal_index']]
        require(j['index']==frame['index'] and j['native_sequence']==frame['native_sequence'],'target journal differs')
        with (self.raw/'CALLBACKS_V90.jsonl').open('rb') as stream:after=read_callback(stream,j['after_ref'])
        return augment(frame,after['row'])

    def read(self,entry):
        return self.augment_frame(read_frame(self.root,entry))
