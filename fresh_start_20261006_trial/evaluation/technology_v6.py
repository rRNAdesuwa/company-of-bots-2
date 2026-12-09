"""Own construction observations; single-factor ablation disables completion bonuses.

Completion evidence remains bound to the original request and entity. Policy masks,
construction capability, reservations and all timing rules are unchanged.
"""
from .controlled_resources import validate_binding, require
import math

NAMES=('barracks_mp','weapon_support_center_mp','motorpool_mp','tank_depot_mp')
SYMBOLS={'weapon_support_center_mp':'ebps:1622','motorpool_mp':'ebps:1618','tank_depot_mp':'ebps:1620'}
COSTS={'weapon_support_center_mp':(160,15),'motorpool_mp':(200,75),'tank_depot_mp':(280,100)}

def observation(row, owner):
    aux=row['own_auxiliary']; validate_binding(aux,owner)
    require(row.get('game_state')==0 and row['world_ticks']<=row['sample_completed_world_ticks'],'tech requires completed past frame')
    info=aux['player_information']
    require(info['player_id']==owner and info['game_time']==aux['game_time'],'tech callback identity')
    domain=info.get('domains',{}).get('own_technology',{})
    require(domain.get('schema')=='owned_tech_construction_v4' and domain.get('available') is True,'tech unavailable: '+bytes.fromhex(domain.get('diagnostic_hex','')).decode('utf-8','replace'))
    require(domain.get('building_getter')=='Entity_GetBuildingProgress' and domain.get('legality_getter')=='Player_CanConstructOnPosition','tech getter binding')
    buildings=domain['buildings']; proposals=domain['proposals']; busy=domain['busy_actor_ids']
    require(isinstance(buildings,list) and len(buildings)<=256 and len(proposals)<=4,'tech size cap')
    ids=set(); complete=set(); pending=set()
    for b in buildings:
        require(type(b['id']) is int and b['id']>0 and b['id'] not in ids and b['blueprint'] in NAMES,'tech building identity')
        ids.add(b['id']); v=b['progress']
        require(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1,'unknown construction progress')
        require(len(b['position'])==2 and all(type(x) in (int,float) and math.isfinite(x) for x in b['position']),'unknown building position')
        (complete if v==1 else pending).add(b['blueprint'])
    target=(None if NAMES[3] in complete else 'tank_depot_mp' if NAMES[2] in complete else
            'motorpool_mp' if complete.intersection(NAMES[:2]) else 'weapon_support_center_mp')
    own={s['id'] for s in aux['squads']}
    require(isinstance(busy,list) and len(busy)==len(set(busy)) and all(type(i)is int and i in own for i in busy),'foreign busy actor')
    threatened=domain['threatened_actor_ids']
    require(isinstance(threatened,list) and len(threatened)==len(set(threatened)) and all(type(i)is int and i in own for i in threatened),'foreign threatened actor')
    actors=set()
    for p in proposals:
        require(type(p['actor_id'])is int and p['actor_id'] in own and p['actor_id'] not in actors and p['actor_id'] not in busy,'foreign/duplicate/busy constructor')
        actors.add(p['actor_id'])
        require(p['blueprint']==target and target not in pending and p['legal'] is True and p['direction']==0,'tech prerequisites/legality')
        require(len(p['position'])==2 and all(type(x) in (int,float) and math.isfinite(x) and -256<=x<=256 for x in p['position']),'tech position')
        mp,fuel=COSTS[target]
        require(aux['resources']['manpower']>=mp and aux['resources']['fuel']>=fuel,'tech resource budget')
    return domain

def masks(domain, keys, tokens, reservations=None, clock=None):
    available={p['actor_id'] for p in domain['proposals']}; busy=set(domain['busy_actor_ids'])
    threatened=set(domain['threatened_actor_ids'])
    complete={b['blueprint'] for b in domain['buildings'] if b['progress']==1}
    pending={ident for ident,r in (reservations or {}).items() if r['blueprint'] not in complete and 0<=clock-r['clock']<300}
    busy|=pending
    if pending: available.clear() # wait for prior accepted request, never duplicate it
    build=[False]*tokens; reserved=[False]*tokens; retreat=[True]*tokens
    for i,(kind,ident) in enumerate(keys):
        if kind=='squad': build[i]=ident in available; reserved[i]=ident in busy; retreat[i]=ident not in busy
    return build,reserved,retreat

class CompletionReward:
    """T3/T4 completion observations pay zero; baseline/rebuilds stay excluded."""
    def __init__(self): self.last_clock=None; self.baseline=None; self.seen=set(); self.requests={}; self.started={}
    def submitted(self, proposal, clock, receipt_sequence, decision_index):
        # An ACK enables tracking only. It awards zero and is not completion proof.
        require(proposal['blueprint'] in NAMES and len(proposal['position'])==2 and all(type(x) in (int,float) and math.isfinite(x) for x in proposal['position']),'invalid construction request')
        require(type(clock) in (int,float) and math.isfinite(clock) and type(receipt_sequence) is int and receipt_sequence>0 and type(decision_index) is int and decision_index>=0,'invalid construction request binding')
        previous=self.requests.get(proposal['blueprint'])
        require(previous is None or (clock>previous['clock'] and decision_index>previous['decision_index']),'construction request clock/decision not increasing')
        # A later legal retry may use a different site. Already observed starts
        # retain their own original request; a new ACK never rebinds a building.
        self.requests[proposal['blueprint']]=dict(clock=clock,position=list(proposal['position']),receipt_sequence=receipt_sequence,decision_index=decision_index)
    def step(self, domain, clock, reference):
        require(type(clock) in (int,float) and math.isfinite(clock) and (self.last_clock is None or clock>self.last_clock),'tech clock not increasing')
        self.last_clock=clock
        now={b['blueprint'] for b in domain['buildings'] if b['progress']==1}
        if self.baseline is None: self.baseline=now.copy(); self.seen=now.copy(); return []
        for b in domain['buildings']:
            request=self.requests.get(b['blueprint'])
            if request and clock>request['clock'] and b['progress']<1 and sum((a-c)**2 for a,c in zip(b['position'],request['position']))<=4:
                self.started.setdefault(b['id'],dict(clock=clock,blueprint=b['blueprint'],frame=reference,request=dict(request,position=list(request['position']))))
        events=[]
        for bp,amount in (('motorpool_mp',0.0),('tank_depot_mp',0.0)):
            if bp not in now or bp in self.seen:continue
            ids=[b['id'] for b in domain['buildings'] if b['blueprint']==bp and b['progress']==1 and b['id'] in self.started
                 and self.started[b['id']]['blueprint']==bp and self.started[b['id']]['request']['clock']<self.started[b['id']]['clock']<clock]
            if not ids:continue
            # Credit one matching entity and its immutable observed-start request.
            # Other completion IDs are retained as observations, never extra reward.
            ident=min(ids,key=lambda i:(self.started[i]['clock'],i))
            start=self.started[ident];request=start['request']
            self.seen.add(bp)
            events.append(dict(reward=amount,dt_game_seconds=0.,kind='own_tech_completed',blueprint=bp,building_ids=[ident],
                getter='Entity_GetBuildingProgress',progress=1,request=request,observed_construction_start=[start],completion_frame=reference,
                causal_combat_attribution='UNKNOWN',per_episode_absolute_budget=.2,request_binding='original_ACK_to_same_entity_observed_start_and_completion'))
        return events
