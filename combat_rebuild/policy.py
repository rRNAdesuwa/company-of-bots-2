"""Joint full-action policy with typed numeric facts and explicit unknowns.

Runtime IDs are pointer bindings, never categorical features. Public mechanics
are encoded separately for every selectable blueprint. All heads and encoders
are trainable; absence of supervision must be reported, never called learned.
"""
from collections import defaultdict
import json
import math
import torch
from torch import nn
from .actions import OPS,DECODER,ARGUMENTS
from .alignment import REQUIRED_DOMAINS,RELATION
from .catalogue import ArmyCatalogue,leaves

SCHEMA='combat_structured_full_action_v1'
KNOWLEDGE=('current','last_seen','public_static','unknown')


class Vocabulary:
    def __init__(self,values=None):self.values=values or {'<unknown>':0}
    def fit(self,value):
        if value not in self.values:self.values[value]=len(self.values)
        return self.values[value]
    def get(self,value):return self.values.get(value,0)


def scalars(value):
    if type(value) is bool:return [float(value),float(value),0.,1.,0.]
    if type(value) in (float,int):
        v=float(value)
        if not math.isfinite(v):raise ValueError('nonfinite fact')
        return [v/(1+abs(v)),math.copysign(math.log1p(abs(v)),v)/12.,1.,0.,0.]
    return [0.,0.,0.,0.,float(value is None)]


def normalize_field(field):
    # Native UI node addresses are evidence identities, not player information.
    if field.startswith('menu:'):
        parts=field.split(':');return 'menu:'+':'.join(parts[1:])
    return field


def flatten_facts(facts):
    for fact in facts:
        value=fact['value']
        entries=list(leaves(value)) if isinstance(value,(dict,list)) else [((),value)]
        if not entries:entries=[((),None)]
        for suffix,v in entries:
            yield dict(fact,field=normalize_field(fact['field'])+'/'+('/'.join(suffix)),value=v)


class EncoderContract:
    def __init__(self,catalogue=None):
        self.catalogue=catalogue or ArmyCatalogue();self.fields=Vocabulary();self.categories=Vocabulary()
        self.symbols=sorted(s for s in self.catalogue.symbols if s.split(':')[0] in ('sbps','ebps','upgrade','abilities'))
        self.symbol_index={s:i for i,s in enumerate(self.symbols)};self.public=[]
        for symbol in self.symbols:
            bp=self.catalogue.symbols[symbol];r=self.catalogue.data['entries'][bp]
            items=[dict(domain='unit_identity_body',subject=symbol,field='catalogue/'+('/'.join(k)),value=v,
                knowledge='public_static',age_seconds=0.) for k,v in leaves(r['authored_rules'])]
            self.public.append(items);self.fit_facts(items)

    def fit_facts(self,facts):
        for f in flatten_facts(facts):
            self.fields.fit(f['domain']+'/'+f['field'])
            if isinstance(f['value'],str):self.categories.fit(f['value'])

    def tensors(self,facts,device='cpu'):
        items=list(flatten_facts(facts));field=[];cat=[];numeric=[];domain=[]
        for f in items:
            field.append(self.fields.get(f['domain']+'/'+f['field']));v=f['value']
            cat.append(self.categories.get(v) if isinstance(v,str) else 0)
            knowledge=f['knowledge'];known=[float(knowledge==k) for k in KNOWLEDGE]
            age=f.get('age_seconds');age=0 if age is None else max(0,float(age))
            numeric.append(scalars(v)+known+[math.log1p(age)/10.,float(isinstance(v,str))])
            domain.append(REQUIRED_DOMAINS.index(f['domain']))
        return dict(field=torch.tensor(field,dtype=torch.long,device=device),
            category=torch.tensor(cat,dtype=torch.long,device=device),numeric=torch.tensor(numeric,dtype=torch.float32,device=device),
            domain=torch.tensor(domain,dtype=torch.long,device=device),items=items)

    def encode(self,frame,terrain,device='cpu'):
        facts=frame['facts'];x=self.tensors(facts,device);candidates=frame['bindings']['candidates']
        keys=[(r['kind'],r['runtime_id']) for r in candidates];subjects={r['subject']:i for i,r in enumerate(candidates)}
        # Current UI facts are linked only through their authenticated actor binding.
        prefixes={f"ui_command:{m['node']}:{m['route']}:":m['actor_subject'] for m in frame['bindings']['menus']}
        assignment=[];static_fact=[];static_actor=[];blueprint_actors=defaultdict(list)
        for subject,binding in frame['bindings']['static_blueprints'].items():
            if subject in subjects:blueprint_actors[binding['blueprint_subject']].append(subjects[subject])
        for fi,f in enumerate(x.pop('items')):
            subject=f['subject'];idx=subjects.get(subject,-1)
            if idx<0:
                for prefix,actor in prefixes.items():
                    if subject.startswith(prefix):idx=subjects.get(actor,-1);break
            assignment.append(idx)
            for ci in blueprint_actors.get(subject,[]):static_fact.append(fi);static_actor.append(ci)
        static=frame['bindings']['static_blueprints'];bps=[]
        for c in candidates:
            bps.append(static.get(c['subject'],{}).get('canonical_blueprint',c.get('blueprint')))
        own=[r['known_relation']=='own' for r in candidates]+[True]
        kinds=[{'entity':1,'squad':2,'point':3}[r['kind']] for r in candidates]+[0]
        relations=[{'own':0,'visible_foreign':1,'public_point':2}[r['known_relation']] for r in candidates]+[0]
        positions=[[(r.get('position') or [0.,0.])[0]/256.,(r.get('position') or [0.,0.])[1]/256.,float(r.get('position') is not None)] for r in candidates]+[[0.,0.,0.]]
        x.update(assignment=torch.tensor(assignment,dtype=torch.long,device=device),keys=keys+[('player',None)],blueprints=bps+[None],
            static_fact=torch.tensor(static_fact,dtype=torch.long,device=device),static_actor=torch.tensor(static_actor,dtype=torch.long,device=device),
            own=torch.tensor(own,dtype=torch.bool,device=device),kind=torch.tensor(kinds,dtype=torch.long,device=device),
            relation=torch.tensor(relations,dtype=torch.long,device=device),position=torch.tensor(positions,dtype=torch.float32,device=device),
            coverage=torch.tensor([float(frame['admission']['coverage_statuses'][d]=='verified') for d in REQUIRED_DOMAINS],device=device),
            terrain=torch.as_tensor(terrain['features'],dtype=torch.float32,device=device))
        x['public_actor_options']={op:torch.tensor([bool(self.catalogue.options[(bp,relation)])
            for bp in x['blueprints']],dtype=torch.bool,device=device) for op,relation in RELATION.items()}
        return x

    def public_tensors(self,device='cpu'):
        all_facts=[];segments=[]
        for i,facts in enumerate(self.public):
            flattened=list(flatten_facts(facts));all_facts.extend(facts);segments.extend([i]*len(flattened))
        x=self.tensors(all_facts,device);x.pop('items');x['segments']=torch.tensor(segments,dtype=torch.long,device=device)
        return x


def average(value,indices,count):
    sums=value.new_zeros((count,value.shape[-1]));den=value.new_zeros((count,1))
    sums.index_add_(0,indices,value);den.index_add_(0,indices,torch.ones_like(value[:,:1]))
    return sums/den.clamp_min(1)


class CombatPolicy(nn.Module):
    def __init__(self,contract,width=96):
        super().__init__();self.width=width;self.contract=contract
        self.field=nn.Embedding(len(contract.fields.values),width);self.category=nn.Embedding(len(contract.categories.values),width)
        self.numeric=nn.Sequential(nn.Linear(11,width),nn.GELU(),nn.Linear(width,width))
        self.kind=nn.Embedding(4,width);self.relation=nn.Embedding(3,width);self.position=nn.Linear(3,width)
        self.terrain=nn.Sequential(nn.Linear(24,width),nn.GELU(),nn.Linear(width,width))
        self.coverage=nn.Linear(len(REQUIRED_DOMAINS),width)
        self.context=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,dropout=0.,batch_first=True),2)
        self.opcode=nn.Linear(width,len(OPS));self.op_embedding=nn.Embedding(len(OPS),width)
        self.actor_query=nn.Linear(width*2,width);self.argument_query=nn.Linear(width*3,width)
        self.target_kind=nn.Linear(width*3,4);self.target_query=nn.Linear(width*3,width)
        self.ground_anchor=nn.Linear(width*3,width)
        self.ground=nn.Sequential(nn.Linear(width*3,width),nn.GELU(),nn.Linear(width,2))
        self.direction=nn.Linear(width*3,32);self.queue=nn.Linear(width*3,2)
        self.count=nn.Linear(width*3,20);self.cancel_index=nn.Linear(width*3,64);self.movement=nn.Linear(width*3,4)

    def facts(self,x):return self.field(x['field'])+self.category(x['category'])+self.numeric(x['numeric'])

    def encode(self,x):
        f=self.facts(x);dom=average(f,x['domain'],len(REQUIRED_DOMAINS))
        assigned=x['assignment']>=0;n=len(x['keys'])
        c=average(f[assigned],x['assignment'][assigned],n)
        c=c+average(f[x['static_fact']],x['static_actor'],n)
        c=c+self.kind(x['kind'])+self.relation(x['relation'])+self.position(x['position'])
        # Every authored terrain token is consumed, once per observation.
        terrain=self.terrain(x['terrain']).mean(0)+self.coverage(x['coverage'])
        tokens=torch.cat((terrain[None],dom,c),0)
        h=self.context(tokens[None])[0]
        return h[0],h[1+len(REQUIRED_DOMAINS):]

    def public(self,x):return average(self.facts(x),x['segments'],len(self.contract.symbols))

    def decode(self,global_,candidates,public,*,op_index,actor_index,argument_index=None):
        op=self.op_embedding(torch.tensor(op_index,device=global_.device));actor=candidates[actor_index]
        q=torch.cat((global_,op,actor));argument=public@self.argument_query(q)
        if argument_index is not None:actor=actor+public[argument_index]
        state=torch.cat((global_,op,actor))
        return dict(argument=argument,target_kind=self.target_kind(state),target=candidates@self.target_query(state),
            ground_anchor=candidates@self.ground_anchor(state),
            position=x_position(self.ground(state)),direction=self.direction(state),queue=self.queue(state),
            count=self.count(state),cancel_index=self.cancel_index(state),movement=self.movement(state))

    def actor_scores(self,global_,candidates,op_index):
        op=self.op_embedding(torch.tensor(op_index,device=global_.device))
        return candidates@self.actor_query(torch.cat((global_,op)))


def x_position(raw):
    # Continuous world x,z: no old sixteen-world-unit categorical bins.
    return raw


def actor_mask(x,opcode):
    kind={'entity':1,'squad':2,'player':0}[DECODER.actor_kind_for_opcode(opcode)]
    mask=x['own']&(x['kind']==kind)
    if opcode in x.get('public_actor_options',{}):mask=mask & x['public_actor_options'][opcode]
    return mask


def argument_mask(contract,x,opcode,actor_index):
    namespace=ARGUMENTS.get(opcode);namespace=(namespace,) if isinstance(namespace,str) else namespace
    if namespace is None:return None
    relation=RELATION.get(opcode);bp=x['blueprints'][actor_index]
    return torch.tensor([s.split(':')[0] in namespace and
        (relation is None or contract.catalogue.permits(bp,relation,s)) for s in contract.symbols],
        dtype=torch.bool,device=x['kind'].device)
