"""No game required. Build hook/p5 and provide lupa.lua51 for the SCAR tests."""
from copy import deepcopy
import csv
from itertools import product
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

import p5_roster as ro
import p5_scar as scar
import p5_worker as worker
import p5_ppo as ppo
import p5_train as train
from test_champion_parity import CPP,inputs

sys.path.insert(0,str(ppo.BUILD/'pytest_deps'))
from lupa.lua51 import LuaRuntime, LuaError

A=ro.ROOT/'multi_faction_team_audit'
FOUR=('soviet','west_german','aef','german','british','west_german','soviet','german')


def four():
    return ro.make('repro',FOUR,'redball_express',482)


def players(d):
    out=[]
    for i,race in enumerate(ro.validate(d)):
        pid=[1006,1000,1005,1001,1007,1002,1004,1003][i]
        out.append(dict(player_id=pid,race=race,team_zero_based=i%2,human=i==0,
            ai_is_ai_player=i!=0,ai_enabled=i!=0,ai_difficulty=3 if i else 0,
            population_cap=100,population_cap_applied=True,difficulty_applied=True,embedded_observer_sanitized=False))
    return sorted(out,key=lambda x:x['player_id'])


def test_all_ordered_rosters():
    total=0
    for host in ro.HOSTS:
        same,opp=(ro.ALLIES,ro.AXIS) if host=='soviet' else (ro.AXIS,ro.ALLIES)
        for n in range(1,5):
            for other in product(*[(same,opp)[i%2] for i in range(1,2*n)]):
                d=ro.make('test',[host,*other],ro.TRAIN[n][0],4)
                assert ro.bind(d,players(d))['own']==[1006]
                assert ro.request(d,900).lobby.map.slots==2*n
                total+=1
    assert total==1295


def test_rng_and_aliases():
    assert ro.sample('repro','soviet',4,482,map_id='redball_express')==four()
    assert ro.canon('okw')=='west_german'
    assert ro.canon('usf')==ro.canon('american')=='aef'
    assert ro.sample('q','soviet',1,4,opponent='german',map_id='across_the_rhine_2v2')['legacy']


@pytest.mark.parametrize('races',[(),('soviet',),('soviet',''),('german','west_german'),
    ('soviet','aef'),('aef','german'),('soviet','german','soviet'),('german','aef','british','soviet')])
def test_illegal(races):
    with pytest.raises(ValueError):
        ro.make('bad',races,'arnhem_checkpoint',1)


def test_wrong_world():
    d=four()
    real=players(d)
    binding=ro.bind(d,real)
    assert binding['own']==[1006] and binding['ally']==[1004,1005,1007]
    assert ro.bind(d,list(reversed(real)))==binding
    for change in [dict(player_id=1006),dict(ai_enabled=False),dict(ai_difficulty=1),
                   dict(embedded_observer_sanitized=True),dict(race='german'),dict(human=True),
                   dict(team_zero_based=1),dict(difficulty_applied=False),dict(population_cap=200)]:
        bad=deepcopy(real)
        bad[4].update(change)
        with pytest.raises(ValueError):ro.bind(d,bad)
    with pytest.raises(ValueError):ro.bind(d,real[:-1])
    with pytest.raises(ValueError):ro.bind(ro.sample('a','soviet',1,1,opponent='west_german'),
                                        players(ro.sample('a','soviet',1,1,opponent='german')))
    d['slots'][4]['controller']='human'
    d['digest']=ro.hashed({k:v for k,v in d.items() if k!='digest'})
    with pytest.raises(ValueError):ro.validate(d)


def test_pools_and_plan():
    assert not set(sum(ro.HOLD.values(),())).intersection(ro.MAPS[:len(ro.OLD)]+list(sum(ro.TRAIN.values(),())))
    assert ro.CAP=={1:4,2:4,3:3,4:2} and ro.SOFT[4]>300
    assert len(set(sum([ro.HOLD[i]+ro.TRAIN[i] for i in range(2,5)],())))==16
    for phase in train.MIX:
        mix=train.mix_for(phase)
        p=train.plan('german',mix,1,'suite')
        assert len(p)==20 and all(not d['holdout'] for d in p)
        groups=train.Counter(map(train.cell,p))
        assert groups['old']==mix[0] and groups['aef']==groups['british']==mix[1]//2
        assert all(groups[f'{i}v{i}']==mix[i] for i in (2,3,4))
    with pytest.raises(ValueError):train.mix_for('5C4','1,2,1,1,1')
    with pytest.raises(ValueError):ro.sample('x','soviet',4,5,map_id='sittard')
    assert train.mix_for('5B','10,6,0,0,0')[1]==6


def test_readonly_catalog():
    c=scar.catalog()
    s,e=c['SBP'],c['EBP']
    with (A/'classes_squads.csv').open(encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if r['mp_suffix']=='1']
    assert len(rows)==269
    for r in rows:
        m=s[r['name']]
        assert m['veh']==int(r['tag_vehicle']) and m['armor']==(float(r['ebp_armor']) if r['ebp_armor'] else None)
    new=[s[r['name']] for r in rows if r['race'] not in ro.HOSTS]
    assert sum(x['veh'] for x in new)==61
    assert sum((x['armor'] or 0)>=100 for x in new)==29
    with (A/'observed_units.csv').open(encoding='utf8') as f:
        seen=list(csv.DictReader(f))
    assert len(seen)==409 and all(r['name'] in s for r in seen)
    for bp,role in {'panzerfusilier':1,'kubelwagen':5,'m4a3_sherman':6,'churchill_default':8,
                    'sherman_firefly':7,'m1_57mm_at_gun':4,'brit_17_pounder_at_gun':4,
                    'raketenwerfer43_88mm_puppchen_antitank_gun':4,'sws_halftrack':-1}.items():
        assert s[bp+'_squad_mp']['role']==role
    assert e['infantry_support_mp']['kind']=='sws_flak'
    assert e['heavy_armor_support_mp']['kind']=='sws_medical'
    assert e['light_armor_support_mp']['kind']=='sws_repair'
    assert e['bunker_mp']['role']==2 and s['p_47_mark_mp']['kind']=='air'


def lua_seat():
    lua=LuaRuntime(unpack_returned_tuples=True)
    lua.execute(scar.preamble(four()))
    lua.execute('''
        GYM_STATE={}
        msgs={}
        function Gym_EmitLog(s) table.insert(msgs,s) end
        function World_GetPlayerCount() return 8 end
        function World_GetPlayerAt(i) return 999+i end
        function Player_GetID(p) return p end
        function Player_GetTeam(p) return p>=1004 and 0 or 1 end
        function Player_IsHuman(p) return p==1006 end
        function Player_GetRaceName(p)
            return ({"german","west_german","german","west_german","soviet","aef","soviet","british"})[p-999]
        end
        function AI_IsAIPlayer(p) return not Player_IsHuman(p) end
        AI_IsEnabled=AI_IsAIPlayer
        function AI_GetDifficulty(p) return p==1006 and 0 or 3 end
        function PromoterCapability_IsEmbeddedObserver() return false end
        function Player_GetMaxPopulation() return 100 end
        function World_OwnsSquad(s) return false end
        World_OwnsEntity=World_OwnsSquad
        function Squad_GetGameID(s) return s.id end
        function Squad_GetPlayerOwner(s) return s.pid end
        Entity_GetPlayerOwner=Squad_GetPlayerOwner
        Entity_GetGameID=Squad_GetGameID
        function Entity_IsSpawned(e) return true end
        function Squad_GetBlueprint(s) return s.bp end
        Entity_GetBlueprint=Squad_GetBlueprint
        function Gym_ShortBP(bp) return bp end
        function Squad_GetPosition(s) return {x=0,z=0} end
        Entity_GetPosition=Squad_GetPosition
        function Player_CanSeeSquad(p,s) return s.visible end
        Player_CanSeeEntity=Player_CanSeeSquad
        function Player_CanSeePosition(p,pos) return positionVisible end
        function Squad_GetHealthPercentage() return 1 end
        positionVisible=true
        mine={pid=1006,id=1}
        friend={pid=1004,id=2}
        target={pid=1000,id=3,visible=true,bp="brit_17_pounder_at_gun_squad_mp"}
        function Player_GetSquads(p) if p==1000 then return {target} end return {} end
        function Player_GetEntities(p)
            if p==1000 then return {{visible=true,id=4,pid=p,bp="brit_17_pounder_pit_mp"},
                                   {visible=true,id=5,pid=p,bp="brit_17_pounder_gun_mp"}} end
            return {}
        end
        SGroup_CountSpawned=table.getn
        EGroup_CountSpawned=table.getn
        function SGroup_GetSpawnedSquadAt(g,i) return g[i] end
        EGroup_GetSpawnedEntityAt=SGroup_GetSpawnedSquadAt
    ''')
    lua.execute((scar.P5/'seat.scar').read_text('utf8')+'''
        bind=Gym_FindPlayers
        function can(op,id,t)
            return Authorized({op,id,t},{mine,friend},{mine,friend},{[3]=target},{})
        end
        scan=P5ReadVisible
        points=P5Points
    ''')
    return lua


def test_lua_authorization_and_team_rebind():
    lua=lua_seat()
    l=lua.globals()
    assert l.bind()==1006
    for op in ['HQUPG','PROD','PHASE','SQUPG','RET','MOVE','BUILD','REINF','SPRINT','AMOVE','FACE']:
        assert l.can(op,1,0) and not l.can(op,2,0) and not l.can(op,99,0)
    for op in ('BREP','RESUME','REP'):
        assert not l.can(op,1,2)
    lua.execute('function AI_GetDifficulty(p) return 1 end')
    with pytest.raises(LuaError):l.bind()


def test_lua_fog_captured_at_and_mounted_dedup():
    l=lua_seat().globals()
    l.bind()
    _,e,fort,_=l.scan(1006)
    assert len(e)==1 and e[1].startswith('E|3|4|') and len(fort)==0
    assert l.can('ATK',1,3)
    l.target.pid=1004
    assert not l.can('ATK',1,3)
    l.target.pid=1000
    l.target.visible=False
    assert not l.can('ATK',1,3) and not len(l.scan(1006)[1])
    l.target.visible=True
    l.positionVisible=False
    assert not len(l.scan(1006)[1])
    l.positionVisible=True
    l.target.bp='raketenwerfer43_88mm_puppchen_antitank_gun_squad_mp'
    assert l.scan(1006)[1][1].startswith('E|3|4|')
    l.GYM_STATE.friends[2]=l.friend
    assert not l.can('ABIL',1,3)


def test_lua_no_credit_for_ally():
    lua=lua_seat()
    lua.execute('''
        bind()
        GYM_STATE.points={{ent=friend,eid=2,x=0,z=0,kind=3}}
        GYM_STATE.participated[2]=1
        function World_IsInSupply() return true end
        function conversion() return points(1006,{mine}) end
    ''')
    l=lua.globals()
    assert l.conversion()[0][1].endswith('|0') and l.GYM_STATE.captures==0
    l.friend.pid=1006
    l.GYM_STATE.participated[2]=1
    assert l.conversion()[0][1].endswith('|1') and l.GYM_STATE.captures==1
    l.conversion()
    assert l.GYM_STATE.captures==1


def test_scar_and_native_bounds(tmp_path):
    subprocess.run([ppo.BUILD/'Release/p5_protocol_test.exe'],check=True)
    path=tmp_path/'test.scar'
    scar.build(path,four())
    data=path.read_text('utf8')
    assert 'AI_Enable(' not in data and 'AI_SetDifficulty' not in data and 'CommandBridge_Poll' not in data
    assert 'Gym_FindHqPos(opp_p)' not in data and path.stat().st_size<1000000
    LuaRuntime().execute('assert(loadstring(...))',data)


def test_no_p5_legacy_golden(tmp_path):
    ref=json.loads((A/'golden.json').read_text('utf8'))
    exe=tmp_path/'ref.exe'
    subprocess.run(['g++','-std=c++20','-O1','-I',ro.ROOT/'hook/src','-x','c++','-','-o',exe],
                   cwd=tmp_path,check=True,input=CPP.encode())
    env={k:v for k,v in os.environ.items() if not k.startswith(('COH2_','PROMOTER_'))}
    for host in ro.HOSTS:
        model=train.champion(host)
        frames,expected=inputs(host)
        env.update(COH2_GYM_MODEL_PATH=str(model.model),COH2_GYM_FACTION=host,COH2_GYM_DIFF='3')
        for explore in ('0','1'):
            baseline=None
            for flags in ({},{'COH2_GYM_P5':'0'}):
                cmd=subprocess.check_output([exe,str(ref[host]['generation'])],env=dict(env,**flags,COH2_GYM_EXPLORE=explore),
                    cwd=tmp_path,input=('\n\n'.join(frames)+'\n\n').encode())
                result={'state':ro.hashed((tmp_path/'state').read_bytes()),'cmd':ro.hashed(cmd),
                        'V4_arrays':ro.hashed((tmp_path/'traj').read_bytes())}
                if explore=='0':
                    assert result==ref[host]['reference'] and cmd.decode().splitlines()==expected
                if baseline:assert baseline==result
                baseline=result
        for tactical,r3 in ((False,False),(True,False),(True,True)):
            compiled=[]
            for flags in ({},{'COH2_GYM_P5':'0'}):
                with patch.dict(os.environ,dict(env,**flags),clear=True):
                    path=tmp_path/'old.scar'
                    ro.gym.build_gym_scar(path,host,3,german_1v1=host=='german',tactical_branch=tactical,tactical_r3=r3)
                    compiled.append(path.read_bytes())
            assert compiled[0]==compiled[1]



@pytest.fixture
def tmp_path():
    with tempfile.TemporaryDirectory(dir=ro.ROOT,prefix='.gym_pool_p5_test_') as td:
        yield Path(td)


def anchor_cases(won=9,reference=9,margin=1):
    cases=train.evaluation('soviet','old',16,77,'anchor',False)
    rows=[]
    for i,d in enumerate(cases):
        for role,k in (('control',reference),('trial',won)):
            rows.append(dict(passed=True,clean=True,explore=False,role=role,roster=d,
                             v4=dict(win=i<k,delta=margin if role=='trial' else 0,cmd_ok=1,cmd_fail=0)))
    return rows,{d['episode_id']:d for d in cases}


@pytest.mark.parametrize('wins,base,margin,passed',[(8,2,50,False),(9,10,50,False),(10,9,-1,False),(9,9,0,True)])
def test_l1(wins,base,margin,passed):
    rows,expected=anchor_cases(wins,base,margin)
    assert train.paired_gate(rows,expected)['passed']==passed
    with pytest.raises(ValueError):train.paired_gate(rows[:-1],expected)
    rows[0]['explore']=True
    with pytest.raises(ValueError):train.paired_gate(rows,expected)


def test_side_atomic_rejection_and_resume(tmp_path):
    sov,ger=[tmp_path/h for h in ro.HOSTS]
    ger.mkdir()
    sov.mkdir()
    def snapshot():
        return {str(p):p.read_bytes() for p in ger.rglob('*') if p.is_file()}
    other=train.current(ger)
    original=train.current(sov)
    (ger/'sentinel').write_bytes(other.sha.encode())
    before=snapshot()
    candidate=tmp_path/'pending'
    candidate.mkdir()
    data=bytearray(original.model.read_bytes())
    struct.pack_into('<i',data,20,1588)
    (candidate/'model.bin').write_bytes(data)
    state=struct.pack('<I',0x4e4f5033)+bytes(ppo.OPT_SIZE-4)
    (candidate/'state.opt').write_bytes(state)
    manifest=dict(host='soviet',engine=train.engine(),gate=train.paired_gate(*anchor_cases()),
                  update=dict(parent=original.sha,gen=1588,sha=ro.hashed(bytes(data)),opt=ro.hashed(state)))
    assert train.publish(sov,candidate,manifest,original)
    last=train.current(sov)
    assert last.sha!=original.sha
    manifest['update']['parent']=last.sha
    manifest['gate']=train.paired_gate(*anchor_cases(8))
    assert not train.publish(sov,candidate,manifest,last)
    assert last==train.current(sov) and before==snapshot() and train.current(ger)==other
    manifest['gate']=train.paired_gate(*anchor_cases())
    with pytest.raises(ValueError):train.publish(sov,candidate,manifest,original)
    (candidate/'state.opt').write_bytes(b'broken')
    with pytest.raises(ValueError):train.publish(sov,candidate,manifest,last)
    assert last==train.current(sov) and before==snapshot()
    assert len(list((sov/'versions').iterdir()))==1


def test_frozen_groups_and_adam(tmp_path):
    assert np.bincount(ppo.regions()).tolist()==[9880,32096,1489,1560,48776,4160]
    src=worker.CHAMP['soviet'][0].read_bytes()
    for group in range(4):
        mask=[int(j==group) for j in range(4)]
        data=bytearray(src)
        data[48+4*np.flatnonzero(ppo.regions()==group)[0]]^=1
        opt=tmp_path/'state'
        state=bytearray(ppo.OPT_SIZE)
        struct.pack_into('<I5i',state,0,0x4e4f5033,*mask,0)
        opt.write_bytes(state)
        assert ppo.check_frozen(src,data,None,opt,mask,mask+[0])['frozen_delta']==0
        state[24]=1
        opt.write_bytes(state)
        with pytest.raises(ValueError):ppo.check_frozen(src,data,None,opt,mask,mask+[0])
        opt.write_bytes(state[:24]+bytes(ppo.OPT_SIZE-24))
        data[48]^=1
        with pytest.raises(ValueError):ppo.check_frozen(src,data,None,opt,mask,mask+[0])


def test_v4_strict_structure():
    d=four()
    raw=bytearray(ppo.HEADER.pack(0x47594d34,0,3,1,400,0,1200,1,1,1,0,0,0,0,2,0,0,0,2,0,0,0,0,
                                ro.MAPS.index(d['map_id']),0,1,1587,*worker.TEMPS,3)+bytes(660+444+1556))
    struct.pack_into('<2f',raw,128+116*4,1.5,2.9)
    struct.pack_into('<i',raw,128+159*4,-1)
    struct.pack_into('<i',raw,788,55000)
    struct.pack_into('<2fi',raw,788+93*4,1.5,2.9,3)
    struct.pack_into('<fi',raw,1232+44*4,2.9,2)
    r=dict(passed=True,clean=True,gen=1587,auth=3,isolated=True,exited=True,blocker=True,rec=0,roster=d,
           units_seen=2,vp=[400,0],winner=0,P5_WIRE=dict(frames=1,failed=0),P5_END=dict(frames=1,checked=2,ally_cmd_blocked=0))
    def parse(buf):
        return ppo.v4(bytes(buf),dict(r,traj_sha=ro.hashed(bytes(buf))))
    assert parse(raw)['decisions']==[0,1,1,0]
    for bad in [raw[:-1],raw+b'x']:
        with pytest.raises(ValueError):parse(bad)
    for pos,value in [(0,0x47594d33),(8,4),(8,1),(4,1),(104,1588),(788+95*4,4096),
                      (1232+386*4,2),(1232+45*4,21),(128,0x7fc00000)]:
        buf=raw.copy()
        struct.pack_into('<i',buf,pos,value)
        with pytest.raises(ValueError):parse(buf)


def test_bad_weights_and_failed_kl(tmp_path):
    model=train.champion('german')
    path=tmp_path/'bad'
    data=model.model.read_bytes()
    for bad in (data[:-4],data[:48+96472*4],data+b'x',data[:48]+struct.pack('f',float('inf'))+data[52:]):
        path.write_bytes(bad)
        with pytest.raises(ValueError):worker.weights(path,'german',ro.hashed(bad))
    with pytest.raises(ValueError):worker.weights(model.model,'soviet',model.sha)
    for value in ('nan','.0051'):
        with patch.object(ppo,'run',return_value=f'1 {value}\n'*4):
            with pytest.raises(ValueError):ppo.outer_kl(None,None,[],[1]*4,.005)



def test_training_workflow_cannot_skip_original_anchor(tmp_path):
    # Exercise the scheduling and rejection flow without creating a game or updating a model.
    args=train.parser().parse_args(['train','--phase','5C4'])
    side=tmp_path/'soviet'
    side.mkdir()
    def simulated_update(folder,*a):
        folder.mkdir()
        return dict(sha='trial-only',parent=train.champion('soviet').sha)
    class RolloutStub:
        log=tmp_path
        work=tmp_path
        versions=train.engine()
        calls=[]
        def run(self,items):
            assert len(items)==20 and all(role=='train' for _,_,role in items)
            self.calls.append('train')
            return []
        def evaluate(self,games,trial,control,seed):
            assert control==train.champion('soviet') and trial.sha=='trial-only'
            assert len(games)==16 and all(x['legacy'] for x in games)
            self.calls.append('anchor')
            return train.paired_gate(*anchor_cases(8))
    pool=RolloutStub()
    pool.args=args
    with patch.object(ppo,'update',side_effect=simulated_update):
        assert not train.train_one(pool,side,train.current(side),42,'test')
    assert pool.calls==['train','anchor'] and not (side/'accepted.json').exists()
    assert train.current(side)==train.champion('soviet')
    with pytest.raises(SystemExit):train.parser().parse_args(['train','--skip-anchor'])


def test_independent_refusal_is_side_local(tmp_path):
    side=tmp_path/'soviet'
    other=tmp_path/'german'
    side.mkdir()
    other.mkdir()
    def stage(parent,index):
        candidate=tmp_path/str(index)
        candidate.mkdir()
        data=bytearray(parent.model.read_bytes())
        struct.pack_into('<i',data,20,index)
        (candidate/'model.bin').write_bytes(data)
        state=struct.pack('<I',0x4e4f5033)+bytes(ppo.OPT_SIZE-4)
        (candidate/'state.opt').write_bytes(state)
        manifest=dict(host='soviet',engine=train.engine(),gate=train.paired_gate(*anchor_cases()),
                      update=dict(parent=parent.sha,gen=index,sha=ro.hashed(bytes(data)),opt=ro.hashed(state)))
        assert train.publish(side,candidate,manifest,parent)
        return train.current(side)
    original=train.current(side)
    germ=train.current(other)
    passed=stage(original,1588)
    train.independent_anchor(side,passed,{'passed':True,'groups':{'old':{}}})
    second=stage(passed,1589)
    refused={'passed':False,'groups':{'old':{}}}
    train.independent_anchor(side,second,refused)
    assert train.current(side)==passed and train.current(other)==germ
    train.independent_anchor(side,passed,refused)
    assert train.current(side)==original and train.current(other)==germ


def test_stratified_bound_and_independent_sets():
    assert train.lower_bound({'x':[0]*64},11,42) is None
    assert train.lower_bound({'x':[1,-1]*32},11,42)<0
    assert train.lower_bound({'x':[1,1,1,0]*16},11,42)>0
    d=train.evaluation('german','cross',64,88,'lockbox',True)
    assert train.Counter(map(train.cell,d))=={'aef':64,'british':64}
    for mode in train.MODES[2:]:
        plans=train.evaluation('soviet',mode,64,88,'lockbox',True)
        assert all(x['holdout'] and x['map_id'] not in sum(ro.TRAIN.values(),()) for x in plans)


def test_real_effect_chain_is_distinct_from_receipt():
    log='''PROD_SENT t=1.0 bp=example_mp eid=14 call=true spent=50.0
P5_SENT frame=2 op=CAP actor=12 target=43'''
    assert worker.effects(log,1006)==dict(production_matches=0,capture_events=0)
    log+='''
UNIT_SEEN t=11.0 sid=89 bp=example_mp pop=5
P5_CAPTURE frame=12 pid=1006 sid=12 eid=43 kind=1'''
    assert worker.effects(log,1006)==dict(production_matches=1,capture_events=1)
    with pytest.raises(ValueError):worker.effects(log,1004)


def test_real_projection_same_dimension_and_single_team_return(tmp_path):
    """Run the generated P5 decision code against controlled observations."""
    program=CPP.split('int main(')[0]+r'''
int main() {
    static_assert(GYM_MAC_IN==52 && GYM_MIC_IN==48 && GYM_PT_FEAT==16);
    std::string line,obs;
    while(std::getline(std::cin,line)){
        if(line.empty()){
            RunGymStep<>(obs.c_str());
            if(wire.failed) return 3;
            obs.clear();
        } else {
            if(!obs.empty()) obs+="\n";
            obs+=line;
        }
    }
    if(wire.seq!=2 || g_macSteps.size()!=2 || g_micSteps.empty()) return 4;
    for (const auto& s:g_micSteps) if (s.sq_id!=50001) return 5;
    for (float x:g_macSteps.front().x) std::cout<<x<<" ";
    for (float x:g_micSteps.front().x) std::cout<<x<<" ";
    std::cout<<g_macSteps.front().reward;
}'''
    exe=tmp_path/'projection.exe'
    subprocess.run(['g++','-std=c++20','-O1','-I',ppo.BUILD/'private/src','-I',scar.P5,
                    '-x','c++','-','-o',exe],input=program.encode(),cwd=tmp_path,check=True)
    def run(n,near=1,far=0,friend='',fort=False,rates=4,tick=1):
        d=ro.sample('test','soviet',n,482,opponent='west_german' if n==1 else None)
        env={k:v for k,v in os.environ.items() if not k.startswith(('COH2_','PROMOTER_'))}
        env.update(COH2_GYM_MODEL_PATH=str(train.champion('soviet').model),COH2_GYM_FACTION='soviet',
                   COH2_GYM_EXPLORE='0',COH2_GYM_DIFF='3',COH2_P5_DIGEST=d['digest'],
                   COH2_P5_SLOTS=''.join(map(ro.CODES.get,ro.validate(d))))
        frames=[]
        for k in (1,2):
            head=[2.9+1.5*(k-1),403,20,0,292,rates if k==2 else 4,6,5,100,500,500-(k-1)*tick,3000,
                  150,-100,-150,100,1,0,91]+[0]*21
            lines=['H|'+'|'.join(map(str,head)),'X|0|0|0|0|0',
                   'P|3|-1|45|65|91|0|0','P|3|-1|-50|-98|92|0|0','P|3|-1|-5|-7|93|0|0',
                   'P|1|-1|95|-84|94|0|0','S|50001|0|145|-100|1|4|4|0|0|0|0|0|0|0|0|0|0|1|0|0|0|0|0']
            for j in range(near+far):
                lines.append(f'E|{700+j}|1|{110 if j<near else -130}|-100|1|0|0|0|0|0')
            if friend:lines.append(f'A|989|1|{friend}|-100|1|0|0|0|0|0')
            if fort:lines.append('F|990|2|110|-100|1|0|1|0|0|0')
            body='\n'.join(lines)
            frames.append(f'R1|{d["digest"]}|{k}|{n}|{len(body)}|0|4|1|{int(bool(friend))}|{near+far}|{int(fort)}\n'+body)
        stdout=subprocess.check_output([exe],cwd=tmp_path,env=env,input=('\n\n'.join(frames)+'\n\n').encode())
        values=np.fromstring(stdout.decode(),sep=' ')
        assert values.shape==(101,) and np.isfinite(values).all()
        return values[:52],values[52:100],values[100]
    solo,sx,base=run(1)
    team,local,reward=run(4,far=3,rates=30)
    np.testing.assert_allclose(solo,team,atol=1e-6)
    assert local[23]==sx[23]==pytest.approx(.1) and team[42]==pytest.approx(.5)
    _,_,pressure=run(4,far=3,tick=0)
    assert pressure==pytest.approx(-.01) and reward==pytest.approx(base)
    assert reward-pressure==pytest.approx(1.4/500)
    crowded,threat,_=run(4,near=4)
    assert crowded[33]==solo[33] and threat[23]==pytest.approx(.4)
    assert crowded[42]==pytest.approx(2)
    support,cover,_=run(4,far=3,friend='140')
    away,distant,_=run(4,far=3,friend='-130')
    np.testing.assert_array_equal(team,support)
    np.testing.assert_array_equal(team,away)
    assert cover[22]-local[22]==pytest.approx(.1) and distant[22]==local[22]
    _,defence,_=run(4,far=3,fort=True)
    assert defence[23]==pytest.approx(.2)


def test_cli_accept_resume_and_side_specific_eval(tmp_path):
    """No engine or optimization. Exercise the real snapshot, run and CLI logic."""
    root=tmp_path/'ctl'
    visits=[]
    def rollout(self,entries):
        visits.append(('rollout',len(entries)))
        assert all(not d['holdout'] and role=='train' and d['host']=='german' for d,_,role in entries)
        return []
    def update(folder,host,model,sha,opt,*args):
        folder.mkdir()
        gen=worker.weights(model,host,sha)+1
        data=bytearray(model.read_bytes())
        struct.pack_into('<i',data,20,gen)
        (folder/'model.bin').write_bytes(data)
        state=struct.pack('<I',0x4e4f5033)+bytes(ppo.OPT_SIZE-4)
        (folder/'state.opt').write_bytes(state)
        return dict(parent=sha,gen=gen,sha=ro.hashed(bytes(data)),opt=ro.hashed(state))
    def evaluate(self,games,trial,control,seed,independent=False):
        visits.append(('evaluate',len(games)))
        assert all(d['host']=='german' for d in games)
        if independent:
            assert len(games)==256 and control==train.champion('german')
            return dict(passed=False,groups={'old':{}})
        if games[0]['legacy']:
            assert control==train.champion('german')
            return train.paired_gate(*anchor_cases())
        assert {train.cell(g) for g in games}=={'aef','british'}
        return dict(passed=True,groups={k:{'passed':True} for k in ('aef','british')})
    with (patch.object(train,'BASE',root),patch.object(train.Pool,'run',rollout),
          patch.object(ppo,'update',update),patch.object(train.Pool,'evaluate',evaluate),
          patch.object(train.psutil,'process_iter',return_value=[])):
        assert train.main(['train','--phase','5B','--host','german','--batches','2'])==0
        side=root/'main'/'german'
        assert visits==[('rollout',20),('evaluate',16),('evaluate',16)]*2
        assert train.current(side)!=train.champion('german')
        assert len(list((side/'versions').iterdir()))==2
        assert train.main(['eval','--mode','old','--host','both'])==2
        assert train.current(side)==train.champion('german') and visits[-1]==('evaluate',256)
        assert not (root/'main'/'soviet'/'accepted.json').exists()
        assert len(list((side/'attempts').glob('*/outcome.json')))==3

