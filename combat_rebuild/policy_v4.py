"""Explicit current numeric channels alongside the complete structured input.

Full fact tokens remain present. Current health, models, resources and positions
also reach the decision heads without being diluted by thousands of static
blueprint facts. Missing values have a separate known flag and stay unknown.
"""
import math
import torch
from torch import nn
from .policy import Vocabulary
from .policy_v3 import CombatPolicy as ActorPolicy,EncoderContract as PreviousContract

SCHEMA='combat_full_facts_current_numeric_actor_policy_v4'
GLOBAL_FIELDS=(('manpower',300.),('munition',60.),('fuel',100.),('population_used',100.),
    ('population_cap',100.),('manpower_income',300.),('munition_income',30.),('fuel_income',30.),('game_seconds',600.))
ACTOR_FIELDS=(('unit_health','health_fraction',1.),('unit_members','remaining_models',6.),
    ('unit_veterancy','rank',3.),('unit_veterancy','progress_fraction',1.),
    ('production_reinforcement','queue_size',5.),('unit_status','cover_level',3.),
    *[('unit_status',name,1.) for name in ('suppressed','pinned','retreating','reinforcing','moving','attacking',
        'under_attack','camouflaged','upgrading','in_building','in_vehicle','idle')],
    ('unit_orders','has_destination',1.))


def known_number(value,scale):
    if isinstance(value,(bool,int,float)) and math.isfinite(float(value)):
        return [float(value)/scale,1.]
    return [0.,0.]


class EncoderContract(PreviousContract):
    def encode(self,frame,terrain,device='cpu'):
        x=super().encode(frame,terrain,device)
        current={(f['domain'],f['subject'],f['field']):f['value'] for f in frame['facts'] if f['knowledge']=='current'}
        g=[]
        for name,scale in GLOBAL_FIELDS:g.extend(known_number(current.get(('economy_population','own_hud',name)),scale))
        candidates=frame['bindings']['candidates']
        for relation in ('own','visible_foreign','public_point'):
            g.append(sum(c['known_relation']==relation for c in candidates)/20.)
        # Only positions in the authenticated current pointer table participate.
        foreign=[c['position'] for c in candidates if c['known_relation']=='visible_foreign' and c.get('position') is not None]
        points=[c['position'] for c in candidates if c['known_relation']=='public_point' and c.get('position') is not None]
        a=[]
        for c in candidates:
            values=[]
            for domain,name,scale in ACTOR_FIELDS:values.extend(known_number(current.get((domain,c['subject'],name)),scale))
            position=c.get('position')
            for targets in (foreign,points):
                if position is None or not targets:values.extend([0.,0.,0.,0.]);continue
                target=min(targets,key=lambda t:(t[0]-position[0])**2+(t[1]-position[1])**2)
                dx,dz=target[0]-position[0],target[1]-position[1]
                values.extend([dx/100.,dz/100.,math.hypot(dx,dz)/100.,1.])
            a.append(values)
        a.append([0.]*(len(ACTOR_FIELDS)*2+8)) # Player pointer has no unit health/position.
        x['current_global']=torch.tensor(g,dtype=torch.float32,device=device)
        x['current_actor']=torch.tensor(a,dtype=torch.float32,device=device)
        return x


class CombatPolicy(ActorPolicy):
    def __init__(self,contract,width=64):
        super().__init__(contract,width)
        self.current_global=nn.Sequential(nn.Linear(len(GLOBAL_FIELDS)*2+3,width),nn.GELU(),nn.Linear(width,width))
        self.current_actor=nn.Sequential(nn.Linear(len(ACTOR_FIELDS)*2+8,width),nn.GELU(),nn.Linear(width,width))
        self.global_output_norm=nn.LayerNorm(width);self.actor_output_norm=nn.LayerNorm(width)

    def encode(self,x):
        g,c=super().encode(x)
        return self.global_output_norm(g+self.current_global(x['current_global'])),self.actor_output_norm(c+self.current_actor(x['current_actor']))
