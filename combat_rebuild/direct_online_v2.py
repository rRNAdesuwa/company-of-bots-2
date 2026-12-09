"""Preserve current squad membership for the native typed command boundary."""
from copy import deepcopy
import hashlib
from .direct_online_v1 import DirectCapture as PreviousCapture
from .compact import canonical


def bind_command_membership(frame,row):
    if hashlib.sha256(canonical(row)).hexdigest()!=frame['observer_row_sha256']:
        raise ValueError('command membership must use the exact admitted callback')
    if row['sample_completed_world_ticks']!=frame['completed_tick']:
        raise ValueError('command membership callback time differs')
    aux=row['own_auxiliary'];facts={(f['domain'],f['subject'],f['field']):f['value']
        for f in frame['facts'] if f['knowledge']=='current'}
    members=[]
    for squad in aux['squads']:
        for entity in squad['entity_ids']:
            if facts.get(('world_visibility_events','entity:'+str(entity),'knowledge_scope'))=='own_roster_known':
                members.append(dict(entity_id=entity,squad_id=squad['id'],scope='current_own_roster'))
    for squad in aux['visible_squads']:
        for entity in squad['visible_entity_ids']:
            if facts.get(('world_visibility_events','entity:'+str(entity),'knowledge_scope'))=='currently_visible_foreign':
                members.append(dict(entity_id=entity,squad_id=squad['id'],scope='current_visible_foreign_members_only'))
    out=dict(frame,bindings=deepcopy(frame['bindings']))
    out['bindings']['native_command_membership']=dict(observer_row_sha256=frame['observer_row_sha256'],
        completed_tick=frame['completed_tick'],members=members,hidden_members_included=False,
        reason='retail EGroup commands reject entities attached to squads; squad commands remain available')
    return out


class DirectCapture(PreviousCapture):
    def input(self):
        value=super().input()
        if value is None:return None
        frame,terrain,source=value
        return bind_command_membership(frame,source.observer_row),terrain,source
