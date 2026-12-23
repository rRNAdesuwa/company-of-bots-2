"""Offline only. Neither game binary nor a native session is needed."""
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

import p6_convert as cv
import p6_ppo as ppo
import p6_probe as probe
import p6_roster as ro
import p6_scar as scar
import p6_train as train
import p6_worker as worker

sys.path.insert(0, str(cv.ROOT/'hook/build/p5/pytest_deps'))
from lupa.lua51 import LuaRuntime, LuaError


def four():
    return ro.make('four', ('soviet','german','aef','german','british','west_german','aef','german'),
                   'redball_express', 42, (3, 3, 2))


def players(d):
    return sorted([dict(player_id=[1006,1000,1005,1001,1007,1002,1004,1003][i], race=race,
                        team_zero_based=i%2, human=i==0, ai_is_ai_player=i!=0, ai_enabled=i!=0,
                        ai_difficulty=int(d['levels'][i]), population_cap=100,
                        population_cap_applied=True, difficulty_applied=True, embedded_observer_sanitized=False)
                   for i, race in enumerate(ro.validate(d))], key=lambda p:p['player_id'])


def test_physical_slots_and_runtime_binding():
    d = four()
    rows = players(d)
    bound = ro.bind(d, rows[::-1])
    assert bound['own'] == [1006] and bound['ally'] == [1004, 1005, 1007]
    assert bound['identities'][1004] == (6, 0, 'aef', False, 2)
    for index, value in [(0, 2), (4, 3), (5, 1)]:
        bad = deepcopy(rows)
        bad[index]['ai_difficulty'] = value
        with pytest.raises(ValueError):
            ro.bind(d, bad)
    warnings = '\n'.join(f'GAME -- AI Player: {i} CPU - {ro.NAMES[int(d["levels"][i])].title()} -1 {i%2} {race}'
                         for i,race in enumerate(ro.validate(d)) if i)
    assert ro.physical(d, warnings)[5][1] == 2
    # Same two races, different physical CPU levels exchanged.
    with pytest.raises(ValueError):
        ro.physical(d, warnings.replace('2 CPU - Expert','2 CPU - Hard').replace('6 CPU - Hard','6 CPU - Expert'))
    with pytest.raises(ValueError):
        ro.physical(d, warnings.replace('7 CPU - Expert','7 CPU - Standard'))
    d['levels'] = '03333322'
    d['slots'][7]['difficulty'] = 2
    d['digest'] = ro.hashed({k:v for k,v in d.items() if k!='digest'})
    with pytest.raises(ValueError):
        ro.validate(d)


@pytest.mark.parametrize('bad', ['03','030','0332','03330330','33030303','0303030303','03x3','0313\n'])
def test_bad_code(bad):
    with pytest.raises(ValueError):
        ro.decode(bad)


@pytest.mark.parametrize('host', ro.HOSTS)
@pytest.mark.parametrize('n', [2,3,4])
def test_ladders_and_sampling(host, n, tmp_path):
    tiers = ro.ladder(n)
    assert len(tiers) == 3*(n-1)+1 and tiers[0] == (3,)*(n-1) and tiers[-1] == (0,)*(n-1)
    for a,b in zip(tiers, tiers[1:]):
        assert sum(a)-sum(b)==1 and all(i>=j for i,j in zip(a,b))
    if n==4:
        assert [''.join(map(str,t)) for t in tiers] == '333 332 322 222 221 211 111 110 100 000'.split()
    races = set()
    for i, levels in enumerate(tiers):
        d = ro.sample('x', host, n, 42+i, levels)
        assert ro.decode(d['levels']) == levels
        assert d['levels'][1::2]=='3'*n
        req = ro.request(d, 2400)
        for k, race in enumerate(ro.validate(d)):
            races.add(race)
            assert (race in ro.ALLIES) == ((host in ro.ALLIES) != bool(k%2))
            if k:
                assert req.lobby.slots[k].difficulty == ro.NAMES[int(d['levels'][k])]
        f = tmp_path/'session.scar'
        scar.build(f, d)
        text = f.read_text('utf8')
        LuaRuntime().compile(text)
        assert 'AI_SetDifficulty' not in text and 'AI_Enable(' not in text and 'FOW_Enable, false' not in text
        assert 'P6_DIFFICULTY={'+','.join(d['levels'])+'}' in text and 'R6|%s' in text
    assert len(races)>2
    current = train.plan(host,n,0,16,42,'pair')
    extra = train.plan(host,n,0,32,123,'confirm',current)
    assert len({(d['map_id'],ro.validate(d)) for d in current+extra}) == 48
    assert any(d['holdout'] for d in extra)
    assert all(d['active_per_team']==n for d in current+extra)
    train_cases = train.plan(host,n,1,40,44,'train')
    assert len(train_cases)==40 and all(not d['holdout'] and tuple(d['allies'])==tiers[1] for d in train_cases)


def test_lua_visible_only_and_pid_drift():
    d = four()
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute(scar.preamble(d)+(scar.P6/'slots.scar').read_text('utf8'))
    l = lua.globals()
    l.rows = lua.table_from(players(d)[::-1], recursive=True)
    lua.execute("""
        GYM_STATE={}
        function World_GetPlayerCount() return 8 end
        function World_GetPlayerAt(i) return rows[i] end
        function Player_GetID(p) return p.player_id end
        function Player_GetTeam(p) return p.team_zero_based end
        function Player_IsHuman(p) return p.human end
        function Player_GetRaceName(p) return p.race end
        function AI_IsAIPlayer(p) return not p.human end
        AI_IsEnabled=AI_IsAIPlayer
        function AI_GetDifficulty(p) return p.ai_difficulty end
        function PromoterCapability_IsEmbeddedObserver() return false end
        function Player_GetMaxPopulation() return 100 end
        function Player_GetCurrentPopulation(p) return p.player_id-990 end
        function Gym_EmitLog() end
        function World_OwnsSquad() return false end
        World_OwnsEntity=World_OwnsSquad
        function Squad_GetGameID(s) assert(not s.hidden) return s.id end
        function Squad_GetPlayerOwner(s) return s.owner end
        function Squad_GetPosition(s) assert(not s.hidden) return {x=12,z=23} end
        Entity_GetPosition=Squad_GetPosition
        function Squad_GetBlueprint(s) assert(not s.hidden) return 'tommy_squad_mp' end
        Entity_GetBlueprint=Squad_GetBlueprint
        function Gym_ShortBP(s) return s end
        function Squad_IsRetreating(s) return true end
        function Squad_IsUnderAttack(s) return true end
        function Squad_GetHealthPercentage(s) return .3 end
        function Squad_Count() return 2 end
        function Squad_GetMax() return 5 end
        function Player_CanSeeSquad(p,s) return not s.hidden end
        Player_CanSeeEntity=Player_CanSeeSquad
        function Player_CanSeePosition() return false end
        function Player_GetSquads(p)
            if p.player_id==1004 then return {{id=90,owner=p}} end
            if p.player_id==1000 then return {{hidden=true},{id=91,owner=p}} end
            return {}
        end
        function Player_GetEntities() return {{hidden=true}} end
        SGroup_CountSpawned=table.getn
        EGroup_CountSpawned=table.getn
        function SGroup_GetSpawnedSquadAt(g,i) return g[i] end
        EGroup_GetSpawnedEntityAt=SGroup_GetSpawnedSquadAt
    """)
    lua.execute((scar.P6/'seat.scar').read_text('utf8')+'\nbind=Gym_FindPlayers; scan=P6ReadVisible; pop=P6Population; points=P6Points')
    own = l.bind()
    assert l.pop()=='T|15|17|14'
    a,e,f,_ = l.scan(own)
    assert len(a)==1 and a[1].endswith('|6|1|1|2|5') and len(e)==len(f)==0
    lua.execute('GYM_STATE.points={{ent={},eid=55,x=5,z=6,kind=1}}; function Entity_GetPlayerOwner() error("hidden") end')
    assert l.points(own,lua.table())[0][1].endswith('|-2')
    lua.execute('function Player_CanSeePosition() return true end')
    assert len(l.scan(own)[1])==1
    lua.execute('rows[4].ai_difficulty=3; rows[3].ai_difficulty=2')
    with pytest.raises(LuaError):
        l.bind()
    lua.execute('rows[8].ai_difficulty=1')
    with pytest.raises(LuaError):
        l.P6VerifySlots()


@pytest.mark.parametrize('host', ro.HOSTS)
@pytest.mark.parametrize('n', [2,3,4])
def test_exact_warm_start(host,n):
    assert max(probe.parity(host,n).values()) < 1e-5
    p = cv.seed(host,n)
    assert p.model.parent.parent.name==f'{n}v{n}'
    with pytest.raises(ValueError):
        cv.weights(p.model,host,2 if n!=2 else 4,p.sha)
    with pytest.raises(ValueError):
        probe.Forward(cv.source(host))
    assert cv.seed(host,1)==cv.source(host)
    assert cv.verify(p,host,n)>0


def test_latency():
    timing=probe.benchmark()
    print(timing)
    assert timing['p95_ms']<1


def evidence(d,policy,blob):
    h = ppo.HEADER.unpack_from(blob)
    return dict(roster=d,winner=0 if h[3]==1 else 1, vp=list(h[4:6]), gen=h[26], explore=True,
                passed=True,clean=True,exited=True,isolated=True,auth=3,blocker=True,rec=0,
                model_sha=policy.sha,traj_sha=cv.sha(blob),units_seen=h[14],
                P6_WIRE=dict(frames=h[7],failed=0,ally=1),P6_END=dict(frames=h[7],checked=h[18],ally_cmd_blocked=0))


@pytest.mark.parametrize('host',ro.HOSTS)
def test_real_bridge_synthetic_frames(tmp_path,work,host):
    d=ro.sample('offline',host,4,27,(3,3,2))
    policy=cv.seed(host,4)
    env={k:v for k,v in os.environ.items() if not k.startswith(('COH2_','PROMOTER_'))}
    env.update(COH2_GYM_MODEL_PATH=str(policy.model),COH2_GYM_FACTION=host,COH2_GYM_SEED='42',
               COH2_GYM_EXPLORE='1',COH2_GYM_DIFF='3',COH2_P6_DIGEST=d['digest'],
               COH2_P6_DIFFS=d['levels'],COH2_P6_SLOTS=''.join(map(ro.CODES.get,ro.validate(d))),
               COH2_GYM_TRAJ_DIR=str(tmp_path),COH2_GYM_MAP_IDX=str(ro.MAPS.index(d['map_id'])))
    for name,v in zip(('MAC','MIC','PT','GATE'),worker.TEMPS):
        env['COH2_GYM_TEMP_'+name]=str(v)
    frames=[]
    for k in range(1,33):
        header=[2.9+1.5*(k-1),403,20,0,292,4,6,5,100,500-k,500,3000,150,-100,-150,100,1,0,91]+[0]*21
        body='\n'.join(['H|'+'|'.join(map(str,header)),'X|0|0|0|0|0','T|30|40|50',
             'P|3|0|45|65|91|1|0|2','P|3|-1|-50|-98|92|0|0|-1','P|3|-1|-5|-7|93|0|0|-1',
             'P|1|-1|95|-84|94|0|0|-2','S|50001|0|145|-100|1|4|4|0|0|0|0|0|0|0|0|0|0|1|0|0|0|0|0',
             'E|700|1|110|-100|1|0|0|0|0|0','A|989|1|121|-100|.3|0|0|0|0|0|2|0|1|2|5',
             'A|990|1|120|-100|.3|0|0|0|0|0|4|1|1|2|5'])
        frames.append(f'R6|{d["digest"]}|{k}|4|{len(body)}|0|4|1|2|1|0\n'+body)
    exe=cv.BUILD/'Release/p6_replay_test.exe'
    def run():
        return subprocess.run([exe],cwd=tmp_path,env=env,input=('\n\n'.join(frames)+'\n\n').encode(),capture_output=True)
    assert run().returncode==0
    [path]=tmp_path.glob('*.traj')
    data=path.read_bytes()
    info=ppo.v6(data,evidence(d,policy,data))
    assert info['frames'][0]==32 and info['bleed_max'][0]>0 and min(info['feature_nonzero'])>0
    _,a,u,q=ppo.read_rows(data)
    assert a['x'][0,52+14+9]==1 and u['x'][0,48+7]>0 and len(q)
    # Include the bridge's own sampled masks and log-probabilities in an update.
    # The extra trajectory covers heads with no choices in a short opening.
    tmp=work/'bridge.traj'
    tmp.write_bytes(data)
    extra=synthetic(work,ro.sample('extra',host,4,32,d['allies']),policy)
    child,stats=ppo.update(work/'replay',host,4,d['allies'],policy,
                           [(evidence(d,policy,data),tmp),extra],epochs=2)
    assert stats['decisions']==[48+x for x in info['decisions']]
    env['COH2_P6_DIFFS']='03333322'
    assert run().returncode!=0
    env['COH2_P6_DIFFS']=d['levels']
    env['COH2_GYM_MODEL_PATH']=str(cv.seed(host,2).model)
    assert run().returncode!=0


def softmax(z, temp):
    z=z.astype(np.float64)
    e=np.exp(np.maximum(-40,(z-z.max())/temp))
    return e/e.sum()


def distributions(policy, a, u, q, host):
    # Independent KL reference. The point head conditions on the stored squad state.
    w=np.frombuffer(policy.model.read_bytes(),'<f4',offset=48+4*297344).astype(np.float64)
    W=w[:64*112].reshape(64,112)
    matrix=np.concatenate((np.repeat(q['h'][:,None,:],4,axis=1),q['pf'][:,:4]),axis=2)
    residual=6*np.tanh(np.tanh(matrix@W.T+w[-129:-65])@w[-65:-1]+w[-1])
    p=[]
    with probe.Forward(policy) as fw:
        for j in range(len(a)):
            out=fw.step(1.5,a['x'][j],u['x'][j],q['pf'][j,:4],a['h'][j].copy(),u['h'][j].copy())
            m=softmax(out[[0,3,6,9]]+a['bias'][j,:4],worker.TEMPS[0])
            i=softmax(out[30:34]+u['bias'][j,:4],worker.TEMPS[1])
            pt=softmax(q['bias'][j,:4]+residual[j]*(.4 if host=='soviet' else 1),worker.TEMPS[2])
            z=(out[19:22]+np.array([0,-.6,.25]))/worker.TEMPS[3]
            g=1/(1+np.exp(-np.clip(z,-20,20)))
            p.append((m,i,pt,np.r_[g,1-g]))
    return [np.stack(rows) for rows in zip(*p)]


def synthetic(folder, d, policy, num=48):
    rng=np.random.default_rng(d['roster_seed'])
    a,u,q=[np.zeros(num,dtype=t) for t in (ppo.MAC,ppo.MIC,ppo.PT)]
    for rows in (a,u,q):
        rows['t']=np.arange(1,num+1)*1.5
        for name in ('h','bias'):
            rows[name]=rng.uniform(-.7,.7,rows[name].shape)
        rows['reward']=rng.uniform(-.08,.08,num)
    for rows in (a,u):
        rows['dt']=1.5
        rows['x']=rng.uniform(-1,1,rows['x'].shape)
    a['x'][:,52+13:52+42:14]=1
    a['x'][:,52+14*len(d['allies']):52+42]=0
    a['n']=q['n']=4
    a['idx'][:,:4]=[0,3,6,9]
    a['mask']=7
    u['id']=1
    u['mask']=15
    q['pf'][:,:4]=rng.uniform(-1,1,(num,4,32))
    hst=d['host']
    ps=distributions(policy,a,u,q,hst)
    for rows,p in zip((a,u,q),ps[:3],strict=True):
        for j in range(num):
            k=rng.choice(4,p=p[j])
            rows['choice'][j]=k
            rows['lp'][j]=np.log(max(1e-7,p[j,k]))
    for j,p in enumerate(ps[3][:,:3]):
        hit=rng.random(3)<p
        a['taken'][j]=hit @ np.array([1,2,4])
        a['gates'][j]=np.log(np.maximum(1e-7,np.where(hit,p,1-p))).sum()
    win=1 if d['roster_seed']%2 else -1
    a['reward'][-1]=win*3
    h=[0]*34
    h[:10]=[0x47594d36, cv.HOSTS.index(hst), 3, win, 240 if win==1 else 0, 0 if win==1 else 180,
            num*1.5, num, num, num]
    h[18]=1
    h[23:]=[ro.MAPS.index(d['map_id']),0,1,cv.verify(policy,hst,d['active_per_team']),
            *worker.TEMPS,float(a['reward'].sum()),d['active_per_team'],ro.packed(d['levels'])]
    data=ppo.HEADER.pack(*h)+a.tobytes()+u.tobytes()+q.tobytes()
    file=folder/(d['episode_id']+'.traj')
    file.write_bytes(data)
    return evidence(d,policy,data),file


@pytest.fixture
def work():
    with tempfile.TemporaryDirectory(dir=cv.ROOT,prefix='.gym_pool_p6_offline_') as name:
        yield Path(name)


@pytest.mark.parametrize('host', ro.HOSTS)
def test_exact_ppo_and_freeze(host,work):
    n=4
    parent=cv.seed(host,n)
    allies=(3,3,2)
    cases=[ro.sample(f's{i}',host,n,i,allies) for i in range(3)]
    records=[synthetic(work,d,parent) for d in cases]
    before=[ppo.read_rows(path.read_bytes())[1:] for _,path in records]
    child,stats=ppo.update(work/'next',host,n,allies,parent,records,epochs=3)
    print(host,stats['steps'],stats['exact_kl'])
    assert min(stats['steps'])==3 and stats['changed']['unused']==0
    assert min(stats['exact_kl'].values())>0
    expected=[]
    for data in before:
        p=distributions(parent,*data,host)
        q=distributions(child,*data,host)
        expected.append([np.mean(np.sum(a*np.log(a/b),axis=1)) for a,b in zip(p,q)])
    np.testing.assert_allclose(list(stats['exact_kl'].values()),np.mean(expected,axis=0),atol=2e-8,rtol=.003)
    grad=np.frombuffer(child.opt.read_bytes(),'<f4',cv.N,cv.ADAM.size)
    # New inputs on the two CfCs and point scorer, plus all new hidden paths.
    for base,x,h,d,old_x,old_h,old_d,out in [(0,116,112,128,52,64,64,30),(198872,64,80,96,48,44,48,16)]:
        wf=grad[base:base+(x+h)*h].reshape(h,x+h)
        assert wf[:old_h,old_x:x].any() and wf[old_h:].any()
        start=base+2*h*(x+h+1)+8*(h+1)
        stride=d*(h+1)+out*(d+1)
        ex=grad[start:start+8*stride].reshape(8,stride)
        assert ex[:,d*(h+1):-out].reshape(8,out,d)[:,:,old_d:].any()
        assert ex[:,:d*h].reshape(8,d,h)[:,old_d:].any()
    pt=grad[297344:297344+64*112].reshape(64,112)
    assert pt[:,96:].any() and pt[24:].any() and grad[-41:-1].any()
    records=[synthetic(work,d,child) for d in cases]
    grand,second=ppo.update(work/'again',host,n,allies,child,records,(0,1,0,0),epochs=2)
    assert second['steps']==[0,2,0,0,0]
    assert second['exact_kl']['pt']==second['exact_kl']['mac']==second['exact_kl']['gate']==0
    assert cv.verify(grand,host,n)==cv.verify(parent,host,n)+2


def test_reject_wrong_metadata_or_logp(work):
    d=four()
    p=cv.seed('soviet',4)
    r,file=synthetic(work,d,p)
    data=file.read_bytes()
    for offset,value in [(0,0x47594d34),(128,2),(132,0),(136+52*4,0x7fc00000)]:
        broken=bytearray(data)
        struct.pack_into('<I',broken,offset,value)
        with pytest.raises(ValueError):
            ppo.v6(broken,dict(r,traj_sha=cv.sha(broken)))
    with pytest.raises(ValueError):
        ppo.update(work/'bad','soviet',4,(3,3,3),p,[(r,file)])
    broken=bytearray(data)
    _,a,_,_=ppo.read_rows(broken)
    a['lp'][2]-=1
    file.write_bytes(broken)
    with pytest.raises(ValueError):
        ppo.update(work/'off','soviet',4,(3,3,2),p,[(dict(r,traj_sha=cv.sha(broken)),file)])
    assert cv.sha((work/'off/model.bin').read_bytes())==p.sha


class OfflinePool:
    """Deterministic outcomes for cursor tests. The PPO call still uses the C executable."""
    def __init__(self, root, stage, collapse=False):
        self.work=root/'work'
        self.log=root/'log'
        self.work.mkdir(parents=True)
        self.log.mkdir()
        self.versions=train.runtime()
        self.stage,self.collapse=stage,collapse
        self.roles=[]

    def run(self,entries):
        result=[]
        for d,policy,role in entries:
            assert d['active_per_team']==2 and d['host']=='soviet'
            self.roles.append(role)
            if role=='train':
                result.append(synthetic(self.work,d,policy,12))
                continue
            if role=='control':
                win=True
                delta=15.
            else:
                win=not (self.collapse and tuple(d['allies'])!=ro.ladder(2)[self.stage])
                delta=30. if win else -180.
            r=dict(roster=d,role=role,model_sha=policy.sha,explore=False,v6=dict(win=win,delta=delta))
            result.append((r,None))
        return result


def test_curriculum_commit_restart_and_rollback(work,monkeypatch):
    monkeypatch.setattr(cv,'BASE',work/'branches')
    monkeypatch.setattr(train,'BASE',cv.BASE)
    args=SimpleNamespace(batch=20,lr=.00004,epochs=2,seed=13)
    cur=train.Curriculum('soviet',2)
    assert cur.state['stage']==0
    isolated=OfflinePool(work/'isolated',3)
    diagnostic=cur.step(args,isolated,3)
    assert diagnostic['isolated'] and not diagnostic['advance'] and not cur.path.exists()
    assert (isolated.log/'model.bin').is_file() and (isolated.log/'state.opt').is_file()
    for i in range(4):
        if i==1:
            prev=cur.state['best'].copy()
            bad=OfflinePool(work/'regression',i,True)
            result=cur.step(args,bad)
            assert not result['passed'] and not result['advance']
            assert cur.state['best']==prev and cur.state['stage']==1
            assert bad.roles.count('confirm')==0
        pool=OfflinePool(work/f'step{i}',i)
        result=cur.step(args,pool)
        assert result['passed'] and result['advance']
        assert pool.roles.count('train')==20 and pool.roles.count('confirm')==32
        assert pool.roles.count('control')==16+12*i
        restart=train.Curriculum('soviet',2)
        assert restart.state==cur.state and restart.state['stage']==i+1
        assert len(set(cur.state['milestones']))==i+1
        cur=restart
    assert len(cur.state['best'])==4 and cur.state['step']==5
    champion=cur.load(cur.state['best'][0])
    champion.opt.write_bytes(b'broken')
    with pytest.raises(ValueError):
        train.Curriculum('soviet',2)


def test_significance_and_no_unintended_live_launch():
    def games(k,n=16):
        return [dict(win=i<k,delta=50) for i in range(n)]
    with pytest.raises(ValueError):
        train.confirmation(games(8,8))
    assert not train.confirmation(games(16)+games(10))['passed']
    assert not train.confirmation(games(12)+games(11))['passed']
    assert train.confirmation(games(12)+games(12))['passed']
    with pytest.raises(ValueError):
        train.main(['train','--size','4'])
    with pytest.raises(ValueError):
        train.main(['smoke','--size','4','--allies','3,3,2'])
    with pytest.raises(ValueError):
        train.plan('soviet',1,0,24,0,'train')


def test_log_proof_is_mandatory():
    d=four()
    r=dict(gen=1,explore=False,binding=ro.bind(d,players(d)))
    races=ro.validate(d)
    lines=['offline boundary sockets=1 http=1 extracted_entry=1','hot-loaded model=model.bin fac=0 gen=1',
           'GYM_TRAJ_COMMIT ep=1 gen=1','GYM_POLICY explore=0 temp=0.5',
           'P6 restore=1 chosen=fe accepted=fe sites=3',f'P6_BOUND own=1006 digest={d["digest"]}',
           'roster='+''.join(map(ro.CODES.get,races))+' digest='+d['digest'],
           'P6_WIRE frames=10 failed=0','P6_END frames=10 ally_cmd_blocked=0 captures=0']
    for i,name in enumerate(races[1:],1):
        lines.extend([f'P6 native slot={i} candidate={name} found=1 accepted=1',
                      f'P6_SET slot={i} race={name} requested={d["levels"][i]}'])
    with pytest.raises(ValueError):
        worker.proof(d,r,'\n'.join(lines),'model.bin')
    for pid,(slot,team,race,h,diff) in r['binding']['identities'].items():
        lines.append(f'P6_PLAYER slot={slot} pid={pid} team={team} race={race} human={str(h).lower()} '
                     f'ai={str(not h).lower()} enabled={str(not h).lower()} requested={diff} actualDiff={diff}')
    log='\n'.join(lines)
    worker.proof(d,r,log,'model.bin')
    with pytest.raises(ValueError):
        worker.proof(d,r,log.replace('actualDiff=2','actualDiff=3'),'model.bin')


def test_protection_and_version_pins():
    assert cv.guard()==126
    for host in ro.HOSTS:
        assert cv.source(host).model.parent.name==cv.PINS[host][0]
    assert worker.BRIDGE.is_file() and worker.BRIDGE.resolve()!=ro.gym.BRIDGE_DLL.resolve()
    assert ppo.UPDATE.is_file() and ppo.UPDATE.is_relative_to(cv.BUILD)


def test_oversized_kl_rolls_back_state_and_clocks(work):
    parent=cv.seed('german',4)
    games=train.plan('german',4,1,2,17,'train')
    records=[synthetic(work,d,parent,40) for d in games]
    _,result=ppo.update(work/'stress','german',4,(3,3,2),parent,records,lr=.006,epochs=3)
    assert '[KL_SHARED]' in result['native_log'] and 'rollback=1' in result['native_log']
    assert max(result['exact_kl'].values())<=.01
    assert result['steps'][1:3]==[0,0]
    assert result['changed']['mic']==result['changed']['pt']==0


def test_nonzero_new_inputs_cannot_change_initial_outputs():
    rng=np.random.default_rng(6)
    with probe.Forward(cv.seed('soviet',4)) as p:
        mx,sx,pts,mh,sh=[rng.uniform(-1,1,shape).astype('f') for shape in (116,64,(20,32),112,80)]
        expected=p.step(4,mx,sx,pts,mh.copy(),sh.copy())
        mx[52:]=0
        sx[48:]=0
        pts[:,16:]=0
        mh[64:]=0
        sh[44:]=0
        actual=p.step(4,mx,sx,pts,mh,sh)
        np.testing.assert_array_equal(actual,expected)
