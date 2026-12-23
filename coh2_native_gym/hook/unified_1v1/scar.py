"""R1 observations plus candidate geometry, one final authorized dispatch."""
from tactical_v2_scar import library as source


def once(t,a,b):
    if t.count(a)!=1:
        raise ValueError('SCAR source changed: '+a)
    return t.replace(a,b)


def library():
    t=source()
    # Clear any helper reservation before letting a new capture pass. Don't
    # interrupt an existing CAP to take an optional action, including Merge.
    t=once(t,'row and row.capture and (r.act==3 or r.act==5)',
           '(row and row.capture) or (other and other.capture)')
    t=once(t,'..row.capture)', '..((row and row.capture) or other.capture))')
    t=once(t,'        local pid=point(a,cap)', '''        if capturing or (last and last.point and V.now-last.t<50 and a.moving) then return end
        local pid=point(a,cap)''')
    t=once(t,'        if not family then return end','''        if not family then return end
        local helper=c[family].lock
        local prev=helper and previous[helper]
        if helper and ((orders[helper] and (orders[helper].capture or orders[helper].special or
           orders[helper].emergency or orders[helper].busy)) or (prev and prev.point and V.now-prev.t<50 and
           V.own[helper] and V.own[helper].moving) or (V.own[helper] and
           (V.own[helper].active==SQUADSTATEID_Capture or
           TTC2_Read(Squad_IsCapturingStrategicPoint,V.own[helper].sq)))) then return end''')
    t=once(t,'(row.busy or row.emergency)', '(row.busy or row.emergency or row.special or row.capture)')
    # A SCAR role changes when an abandoned gun is recrewed. Check the real
    # current owner again before issuing movement to a second squad.
    t=once(t,'if not e or not TTC2_Members(e.sq) or not repair(e.sq)',
           'if not e or Player_GetID(Squad_GetPlayerOwner(e.sq))~=Player_GetID(V.player) or not TTC2_Members(e.sq) or not repair(e.sq)')
    t=once(t,'if not b or not TTC2_Members(b.sq) or not Squad_CanCastAbilityOnSquad',
           'if not b or Player_GetID(Squad_GetPlayerOwner(b.sq))~=Player_GetID(V.player) or not TTC2_Members(b.sq) or not Squad_CanCastAbilityOnSquad')
    return t


def instrument(t):
    t=once(t,'local function Gym_NewSlot(',library()+'\nlocal function Gym_NewSlot(')
    # Both entity maps come from the spawned EGroup, so validate identity
    # and owner without using squad-member life state on buildings or flags.
    t=once(t,'e~=nil and Entity_IsSpawned(e)==true and Entity_GetGameID(e)==id',
           'e~=nil and TTC2_Read(Entity_GetGameID,e)==id')
    t=once(t,'pts[target]~=nil and Entity_IsSpawned(pts[target]) and Entity_GetGameID(pts[target])==target',
           'TTC2_PointPosition(pts[target],target)~=nil')
    t=once(t,'    local pLines,ptEntMap=P5Points(own_p,ownSqMap)', '''    for _,p in ipairs(st.points) do
        if not TTC2_PointPosition(p.ent,p.eid) then Gym_CacheMapPoints(); break end
    end
    local pLines,ptEntMap=P5Points(own_p,ownSqMap)''')
    t=once(t,'local function Gym_ExecCommands(','''local joint=Gym_TTC2(GYM_OWN_FACTION,Gym_ShortBP,Gym_EmitLog,Gym_Split,Gym_RepairAbility,
    function(msg) return Gym_Tactical(msg) end)
local function Gym_ExecCommands(''')
    t=once(t,'return op=="BUILD" or op=="SQUPG"', 'return op=="TTC2" or op=="BUILD" or op=="SQUPG"')
    t=once(t,'            if op == "BUILD" then','''            if op=="TTC2" then ok=joint.execute(f)
            elseif op == "BUILD" then''')
    t=once(t,'            if ok then P5Confirm(f);','''            joint.dispatched(f,ok)
            if ok then P5Confirm(f);''')
    t=once(t,'        GYM_STATE.ended = true','        GYM_STATE.ended = true\n        joint.finish()')
    t=once(t,'    local opp_p=nil','    local _,opp_p=next(st.enemy_players)')
    t=once(t,'    local callOk, cmdStr = pcall(Gym_Step, obsStr)','''    joint.observe(own_p,opp_p,ownSqMap,enSqMap,ptEntMap,st.own_hq_pos,{},true)
    local callOk, cmdStr = pcall(Gym_Step, obsStr)''')
    t=once(t,'elseif cmdStr ~= nil and cmdStr ~= "" then','''elseif cmdStr ~= nil then
        cmdStr=joint.plan(cmdStr)''')
    t=once(t,'if uidx == nil then uidx = -1 end','''if uidx == nil then
                local sov=GYM_OWN_FACTION=="soviet"
                local role=(P5_SBP[short] or {}).role
                if role==4 then uidx=sov and 7 or 6
                elseif role==3 then uidx=sov and 6 or 3
                elseif role==2 then uidx=sov and 5 or 2
                else uidx=-1 end
            end''')
    return t
