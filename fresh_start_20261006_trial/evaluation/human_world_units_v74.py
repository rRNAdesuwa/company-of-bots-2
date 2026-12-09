"""Normal displayed world decorators: public DTO fields, no guessed actor ID."""
from __future__ import annotations
import hashlib
from .human_frame_digest_v82 import FrameDigestContext, frame_digest
import math
from .human_accessible_input_v65 import canonical

NATIVE_INC_SHA256 = 'd94c5e6e6404bbebd9dea1310b9065e853ef8c766a4106f2f9f0a9b6282dad53'
CLASSES = frozenset(('[class _SquadDecorator]','[class Decorators_SquadDecorator]',
    '[class _StructureDecorator]','[class Decorators_StructureDecorator]',
    '[class _TeamWeaponDecorator]','[class Decorators_TeamWeaponDecorator]',
    '[class _SquadHoldDecorator]','[class Decorators_SquadDecoratorInHold]',
    '[class _StrategicPointDecorator]'))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def world_dtos(frame):
    """Yield source-path scoped objects; temporary DTO handles are not joins."""
    require(frame.get('tree_complete') is True and frame.get('binding_cycle_complete') is True,
            'world DTO incomplete native frame')
    for index,node in enumerate(frame.get('nodes',[])):
        dto=node.get('ui_world_selectable')
        if not dto or node.get('visible_chain') is not True or node.get('gate_read_complete') is not True:
            continue
        require(dto.get('schema')=='normal_world_selectable_v74' and dto.get('display_constructor') in CLASSES,
                'world DTO class/source not proved')
        yield index,node,dto


def native_world_selection_targets(frame):
    """Actual normal mouse handler/bounds only; after-click ACK is mandatory."""
    out=[]
    if not any(n.get('ui_world_selectable') for n in frame.get('nodes',[])):
        return out
    for index,node,dto in world_dtos(frame):
        if dto.get('available') is not True or dto.get('complete') is not True or dto.get('ordinary_mouse_selection_handler') is not True:
            continue
        require(dto.get('author_click_method')==1049 and dto.get('author_control_method')==22322 and
                dto.get('source')=='DataBinder.instance.getData(displayed_control)', 'world click normal handler proof')
        box=dto.get('bounds_stage')
        require(isinstance(box,dict), 'world click geometry missing')
        values=[box.get(k) for k in ('x','y','width','height')]
        require(all(type(v) in (int,float) and math.isfinite(v) for v in values) and values[2]>0 and values[3]>0,
                'world click geometry invalid')
        x,y=values[0]+values[2]/2,values[1]+values[3]/2
        if not (0<=x<frame['stage_width'] and 0<=y<frame['stage_height']):
            continue
        identity=dto.get('ui_object_identity_not_policy')
        require(type(identity) is str and identity, 'world click source identity missing')
        out.append(dict(x=round(x),y=round(y),source_frame_sequence=frame['sequence'],
            ui_identity_not_policy=identity,node_path=node['path'],source='normal_world_decorator',
            stage_width=frame['stage_width'],stage_height=frame['stage_height'],
            actor_id_inferred=False, selection_ack_still_required=True))
    return out


def collect_world_unit_facts(frame, *, observed_at, episode, observer, scope, frame_context=None):
    from .human_native_facts_v68 import gated_dto_values
    require(scope.episode==episode and scope.observer==observer,'world DTO scope owner/episode')
    require(observed_at==(frame['filetime']-116444736000000000)/1e7,'world DTO clock differs')
    frame_sha=frame_digest(frame, frame_context)
    facts=[];withheld=[];subjects=[]
    for index,node,dto in world_dtos(frame):
        base=['nodes',index,'ui_world_selectable']
        if dto.get('available') is not True or dto.get('complete') is not True:
            withheld.append(dict(source_path=base,reason=dto.get('reason','normal_DTO_read_incomplete')))
            continue
        require(dto.get('source')=='DataBinder.instance.getData(displayed_control)' and
                dto.get('constructor') in ('[class Squad]','[class Entity]','[class StrategicPoint]'),
                'world displayed DTO class/route differs')
        identity=dto.get('ui_object_identity_not_policy')
        require(type(identity) is str and identity,'world DTO identity provenance missing')
        require(isinstance(dto.get('fields'),dict),'world DTO scalar fields missing')
        subject='world_visible:'+str(frame['sequence'])+':'+node['path'];subjects.append(subject)
        def emit(domain,field,value,precision,path,gate=None):
            facts.append(dict(domain=domain,subject=subject,field=field,value=value,unit=None,
                precision=precision,access='on_screen',knowledge='current',observed_at=observed_at,
                evidence=dict(kind='normal_world_selectable_ui_v74',episode=episode,observer=observer,
                    frame_sha256=frame_sha,native_sequence=frame['sequence'],source_path=path,
                    native_include_sha256=NATIVE_INC_SHA256,ui_identity_not_policy=identity,
                    authored_field_gate=gate,world_actor_identity_inferred=False,
                    source='DataBinder.instance.getData(displayed_control)')))
        values,closed=gated_dto_values(dto['fields'],relation='unjoined_world_visible')
        for value in values:
            name=value['field']
            if value['child']:name=value['child'].lstrip('/')+'.'+name
            emit(value['domain'],name,value['value'],value['precision'],base+['fields',value['property']],value['gate'])
        withheld.extend(dict(source_path=base,**row) for row in closed)
        box=dto.get('bounds_stage')
        if isinstance(box,dict):
            for name in ('x','y','width','height'):
                value=box.get(name)
                require(type(value) in (int,float) and math.isfinite(value),'world DTO display geometry')
                emit('camera_minimap','screen_bounds.'+name,value,'render_geometry',base+['bounds_stage',name])
    return facts,dict(schema='normal_world_selectable_facts_v74',frame_sha256=frame_sha,
        fact_count=len(facts),subjects=subjects,withheld=withheld,world_actor_census_complete=False,
        ordinary_click_targets=len(native_world_selection_targets(frame)),
        world_actor_identity_inferred=False,absent_decorator_is_not_absent_actor=True,
        temporary_DTO_handles_not_persisted=True)


def verify_world_unit_fact(fact, frame, *, observed_at, episode, observer, scope):
    rows,_=collect_world_unit_facts(frame,observed_at=observed_at,episode=episode,observer=observer,scope=scope)
    return any(canonical(row)==canonical(fact) for row in rows)
