"""Paid scripted preconditions for private integration probes only."""
from bridge import stage,local
from scar import once
import json

def setup(trial,observer,veh,prod,helpers,events):
    plan,limit,host=trial
    s=f'CM_DUAL=true\nCM_LIMIT={int(limit)}\nCM_PLAN={json.dumps(plan)}\nCM_HOST={json.dumps(host)}\n'
    if plan=='mines':
        s+='CM_LOCAL_PAIR=false\n'
    s+=observer[observer.index('local budget,latest'):observer.index('local function abilityEvent')]+events
    if plan=='armor':
        veh=once(veh,'if canOpt and not r.done.G4','if canOpt and not r.done.G4 and V2ScopeReady(p,sid)')
        s+=veh
    else: s+=veh[:veh.index('-- Vehicle effects')]
    s+=helpers[helpers.index('function CMorder('):helpers.index('local started=')]
    s+='''function V2Start(p,q)
    CMown,CMcpu=p,q
    Rule_AddGlobalEvent(CMcast,GE_AbilityExecuted)
    Rule_AddGlobalEvent(CMend,GE_AbilityComplete)
    Rule_AddGlobalEvent(CMready,GE_AbilityRecharged)
    CMlog("START mode=integration fixture="..CM_PLAN)
    Rule_AddInterval(CMtick,0.125)
end
function V2Authorize(p,k,sid)
    if p~=CMown then return true end
    return V2FixtureDecision(k,sid)
end
function V2FixtureOrders(raw)
    if CMcombatOrders then return CMcombatOrders(raw) end
    return ""
end
'''
    if plan=='battery':
        prod=once(prod,'order(p,key,function() Command_PlayerSquadConstructBuilding(p,builder,ebp,pos,face,false) end,',
                  '''local token
                        order(p,key,function() token=V2FixtureLaunch(p,14,sid,ebp,pos,face) end,''')
        prod=once(prod,'r.placement={builder=sid','r.placement={token=token,builder=sid')
        prod=once(prod,'Command_SquadPosAbility(p,group,pos,bp,false,false)','V2FixtureLaunch(p,22,r.battery,bp,pos)')
    else:
        prod=once(prod,'                        order(p,key,function() Command_PlayerSquadConstructBuilding','''                        local token
                        if key=="G2" then
                            if not V2Authorize(p,14,sid) then return end
                            token=V2Cash.begin(p,key,mp,0,fu,13)
                            if not token then return end
                        end
                        order(p,key,function() Command_PlayerSquadConstructBuilding''')
        prod=once(prod,'r.placement={builder=sid','r.placement={token=token,builder=sid')
        prod=once(prod,'        r.barrage=now','        if not V2Authorize(p,22,r.battery) then return end\n        r.barrage=now')
    s+=prod
    if plan=='armor':
        action=stage('actions')
        action=once(action,'    action()','''    local k=({S1=8,S2=9,S4=11,G1=13,G3=15,G4=16})[key]
    if k and p==CMown then
        local id=k==16 and tonumber(string.match(detail,"sid=(%d+)")) or nil
        V2FixtureLaunch(p,k,id)
    else action() end''')
        action=once(action,'function CMstep(now)','function CMarmor(now)')
        s+=action+'\nfunction CMbattle(now) CMarmor(now) end\n'
    elif plan=='mines':
        s+=stage('mine_cases')
    elif plan=='battery':
        s+=stage('battery')
    elif plan in ('cycle','focus'):
        s+=once(stage('cycle'),'        if not can then Command_SquadAbility(p,CMsg(s),ab,false,false) end','')
    elif plan=='combat':
        s+=local('combat_probe')
    else: raise ValueError(plan)
    s+=once(helpers[helpers.index('local started='):],'        AI_Enable(CMcpu,false)','        AI_Enable(CMcpu,false)\n        CM_TEST_DISABLED=true')
    if plan=='armor' and host=='german':
        # As in the other labs, keep both seats under script control. Avoid
        # taking VPs. Buy ordinary opposing infantry to exercise the CP gates.
        s=once(s,'if not taken[Entity_GetGameID(e)] and','if not Entity_IsVictoryPoint(e) and not taken[Entity_GetGameID(e)] and')
        s=once(s,'    local pts=EGroup_CreateIfNotFound("cm_points")',"""    if now>=390 then
        for _,u in ipairs(CMlist(p)) do
            local sid=Squad_GetGameID(u)
            if sid~=CM_BUILDER and not Squad_HasVehicle(u) and not Squad_IsMoving(u)
               and not Squad_IsAttacking(u,3) and not Squad_IsRetreating(u) then
                Cmd_Move(CMsg(u),World_Pos(0,0,0),false)
            end
        end
        return
    end
    local pts=EGroup_CreateIfNotFound("cm_points")""")
        s=once(s,'if CM_DUAL then side(CMcpu,now) end',"""if now>=(CM_NEXT_WAVE or 0) then
        CM_NEXT_WAVE=now+2
        local hq=CMbuildings(CMcpu).hq_mp
        if hq then CMtrain(CMcpu,hq,"combat_engineer_squad_mp",170,0,5) end
        for _,s in ipairs(CMlist(CMcpu)) do
            if not Squad_IsMoving(s) and not Squad_IsAttacking(s,4) then
                Cmd_Move(CMsg(s),World_Pos(0,0,0),false)
            end
        end
    end""")
    return s
