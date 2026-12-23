"""Synthetic worlds only. The native test exe contains no game launcher."""
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest
from lupa.lua51 import LuaRuntime
from policy import BUILD, ROOT, PPO, HOSTS, warm, sha
import u_roster as ro
import u_worker
import u_scar
import scar
import tactical_v2_probe as probe

WORLD=ROOT/'hook/tactical_v2'
MATCHES=[(h,o) for h in HOSTS for o in ro.OPPONENTS[h]]


def fixture(host,opponent,folder,seed=42,explore=True,model=None,win=True,realtime=False):
    folder.mkdir()
    d=ro.make('fixture'+str(seed),[host,opponent],'crossroads',seed)
    path=folder/'duel.scar'
    u_scar.build(path,d)
    script=path.read_text('utf8')
    assert 'AI_Enable(' not in script and 'AI_SetDifficulty' not in script
    model=model or warm(host,folder/'warm.bin')
    env={k:v for k,v in os.environ.items() if not k.startswith('COH2_')}
    env.update(COH2_P5_DIGEST=d['digest'],COH2_P5_SLOTS=''.join(ro.CODES[r] for r in ro.validate(d)),
               COH2_GYM_EXPLORE=str(int(explore)),COH2_GYM_SEED=str(seed),COH2_GYM_FACTION=host,
               COH2_GYM_MAP_IDX='4',COH2_GYM_MODEL_PATH=str(model),COH2_GYM_DIFF='3',COH2_GYM_TRAJ_DIR=str(folder))
    for name,value in zip(('MAC','MIC','PT','GATE'),u_worker.TEMPS):
        env['COH2_GYM_TEMP_'+name]=str(value)
    vm=LuaRuntime()
    vm.execute('function Scar_AddInit() end\n'+script+'\n'+(WORLD/'test_world.lua').read_text('utf8'))
    world=(WORLD/'test_duel.lua').read_text('utf8')
    # Populate physical player/producer ownership in the mock. Keep the same
    # unit types across scenarios to exercise identification independently.
    world=world.replace('i==1 and side or other','i==1 and side or "'+opponent+'"')
    world=world.replace('function World_OwnsEntity(e) return e.owner==nil end',
        '''function World_OwnsEntity(e) return e.owner==nil and not e.bp:find("_mp") end''')
    world=world.replace('function Entity_GetPlayerOwner(e) return e.owner end',
                        'function Entity_GetPlayerOwner(e) return e.owner or 1 end')
    world=world.replace('Gym_Init()\n','''PROMOTER_CAPABILITY_SESSION_STARTING_RESOURCES="standard"
PROMOTER_CAPABILITY_SESSION_FOG_OF_WAR="standard"
function PromoterCapability_IsEmbeddedObserver() return false end
function World_IsInSupply() return true end
function Squad_GetPlayerOwner(s) if s.id>=52000 then return 2 else return 1 end end
Gym_Init()
''')
    world=world.replace('assert(#roster>=11 and builds>=2)','assert(#roster>1,table.concat(logs,"\\n"))')
    world=world.replace('and builds>0,log',',log')
    exe=(BUILD.parent/'realtime_unified_1v1' if realtime else BUILD)/'Release/joint_test.exe'
    frames=[]
    with subprocess.Popen([exe,'--wire'],env=env,cwd=folder,text=True,stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
        def send(s):
            proc.stdin.write(s+'\n')
            proc.stdin.flush()
            line=proc.stdout.readline()
            if not line:
                raise AssertionError(proc.stderr.read()+' for '+s[:260])
            return line.strip()
        def step(s):
            frames.append(s)
            return send(s+'\n')
        def tactic(s):
            assert s.startswith(str(HOSTS.index(host))+'|')
            return send(s[2:])
        def end(s):
            fields=s.split('|')
            return send('END|%d|%d|%d|%s'%(int(not win),500*win,500*(not win),'|'.join(fields[4:])))
        vm.globals().Gym_Step=step
        vm.globals().Gym_Tactical=tactic
        vm.globals().Gym_End=end
        try:
            log=vm.execute(world,host,False)
        finally:
            proc.stdin.close()
            proc.wait(timeout=10)
    assert len(frames)==57 and proc.returncode==0 and 'P5_END' in log and 'blocked=CAP' not in log
    file,=folder.glob('*.traj')
    info=subprocess.check_output([PPO,'--verify',model,file,str(int(explore))],text=True)
    counts=json.loads(info)['counts']
    assert counts[3]==57 and sum(counts)>57
    return file,counts,log


@pytest.mark.parametrize('host,opponent',MATCHES)
@pytest.mark.parametrize('explore,realtime',[(True,False),(False,True)])
def test_native_duel(tmp_path,host,opponent,explore,realtime):
    f,c,log=fixture(host,opponent,tmp_path/'match',explore=explore,realtime=realtime)
    assert f.read_bytes()[:4]==b'UJT1'
    assert bool(c[-1])==('TTC2_PICK' in log)


@pytest.mark.parametrize('action',range(1,8))
def test_effect(action):
    lua=LuaRuntime()
    lua.execute(scar.library()+'\n'+(WORLD/'test_world.lua').read_text('utf8'))
    _,script=probe.prepare('local enabled = requested.controller == "computer"',action)
    lua.execute(script)
    log=lua.execute((WORLD/'test_probe_world.lua').read_text('utf8'),action)
    assert 'PROBE_ERROR' not in log and 'status=2 ' in log,log
    assert probe.verify(log,action)['sid']==1


@pytest.mark.parametrize('action',[3,5])
def test_cap(action):
    vm=LuaRuntime()
    vm.execute(scar.library()+'\n'+(WORLD/'test_world.lua').read_text('utf8'))
    vm.execute('''
    local k=...
    setup(k); point(4); pts[40].progress=.25
    if k==3 then
        found=p(2); wall={id=66,bp="rough_m_01",p=p(3),h=p(1)}
        enemy("grenadier_squad_mp",22); a.hit=true
    else weapons={{id=80,bp="team_weapon",p=p(7),sync=true}} end
    local cap="CAP|1|40;"
    assert(tick(cap)==cap and #requests==0)
    branch.dispatched({"CAP","1","40"},true)
    a.moving=true; tick("",1.5); assert(#requests==0)
    a.moving=false; a.active=SQUADSTATEID_Capture
    tick("",51); assert(#requests==0)
    a.active=SQUADSTATEID_Idle
    assert(tick("",1.5)=="TTC2|1"); assertRead(1)
    assert(tick(cap,1.5)==cap); assertRead(1,5)
    assert(not string.find(table.concat(logs),"TTC2_LOCK",1,true))
    ''',action)
