"""R1 observations plus candidate geometry, one final authorized dispatch."""
from tactical_v2_scar import library as source
from bridge import local, instrument as attach
from weapons import priors
TRIAL=None


def once(t,a,b):
    if t.count(a)!=1:
        raise ValueError('SCAR source changed: '+a)
    return t.replace(a,b)


def terrain(t):
    # Read only visible armaments, including SMG upgrades on other squads.
    t=once(t,'if (not enemy and a.inf) or bp=="conscript_squad_mp" or bp=="stormtrooper_squad_mp" then',
           'if a.inf or enemy and not a.armor then')
    t=once(t,'local w=short(Entity_GetWeaponBlueprint(e,j))',
           'local w=TTC2_Read(short,TTC2_Read(Entity_GetWeaponBlueprint,e,j)) or ""')
    t=once(t,'if has("flame") then a.flame=true end','if has("flame") then a.flame=true if enemy then a.smg=true end end')
    t=once(t,'a.closeD<=12','a.close and not a.close.suppressed and (a.closeD<=10 or a.closeD<=(a.close.flame and 17 or 14) and (a.hit or a.close.moving))')
    t=once(t,'        local last=lastEscape[a.id]',"""        -- Keep separate cooldowns for A/B/A switches. Store IDs only.
        local last=lastEscape[a.id] and lastEscape[a.id][e.id]""")
    t=once(t,'if a.arc and (a.hit or a.suppressed or a.supp>=.50 or dist(a.p,a.arc.p)<=24) then',
           '''if a.arc and a.supp<.45 and dist(a.p,a.arc.p)<=30 and
           (a.suppressed or a.supp>=.12 or
           (a.cover<2 and (a.hit or a.moving and dist(a.p,a.arc.p)<=23))) then''')
    # A failed cone check must not re-enter as a generic push against the nearest unit.
    t=once(t,'if (a.suppressed or a.supp>=.50) and a.range<=45 then',
           'if not a.arc and a.suppressed and a.supp<.45 and a.hit and a.range<=30 then')
    t=once(t,'if futile then return a.fort,"fort" end',
           'if V.fortPressure(a) and (a.hit or a.moving or futile) then return a.fort,"fort" end')
    t=once(t,'if tank and a.heavyD<=18','if tank and a.hit and a.heavyD<=14')
    t=once(t,'if act==2 then lastEscape[sid]={target=r.target,untilTime=V.now+20} end',
           '''if family==2 then
            local recent=lastEscape[sid] or {}
            for key,item in pairs(recent) do if item.untilTime<=V.now then recent[key]=nil end end
            local id=c[2].target
            recent[id]={target=id,untilTime=V.now+(act==2 and 42 or 27)}
            lastEscape[sid]=recent
        end''')
    t=once(t,'for _,theta in ipairs({0,.78,-.78,1.35,-1.35}) do',
           'for _,theta in ipairs(reason=="arc" and {1.35,-1.35,.78,-.78,0} or {0,.78,-.78,1.35,-1.35}) do')
    t=once(t,'if not capturing and (pid>0 or a.range<50 or op=="AMOVE")',
           'if (not capturing or atFlag or threatened) and (atFlag or a.range<50 or op=="AMOVE")')
    t=once(t,'if c[3] and (not engaged(a) or dist(c[3].dest,a.near.p)>35) then c[3]=nil end',
           """if c[3] and (not atFlag and not engaged(a) or
                    capturing and not threatened and dist(c[3].dest,V.pointPos[pid])>7 or
                    a.close and not a.smg and dist(c[3].dest,a.close.p)<17 or
                    a.arc or V.fortPressure(a)) then c[3]=nil end""")
    t=once(t,'if trySand and (not f or op=="AMOVE") then',
           """if atFlag and not c[3] and (not f or op=="AMOVE" or op=="CAP") and
              (not a.eng or (not capturing and not a.moving and
                (book.st.v2Buildings.hintere_panzerwerk_mp or V.now>=650))) and
              (not a.eng or V.pointKind[pid]~=0 or a.range<65 or (V.risk[pid] or 0)>0) then""")
    t=once(t,'if V.now<35 or a.cover>0 or a.active~=SQUADSTATEID_Idle or a.range<=42 or a.hit',
           """if V.now<35 or a.cover>=2 or a.moving or
           (a.active~=SQUADSTATEID_Idle and a.active~=SQUADSTATEID_AttackMove) or a.range<=36 or a.hit""")
    t=once(t,'Squad_IsAttacking(a.sq,8) or Squad_IsUnderAttack(a.sq,8)',
           'Squad_IsAttacking(a.sq,4) or Squad_IsUnderAttack(a.sq,4)')
    t=once(t,'if V.now-(r.finished or r.start)>=12 then','if V.now-(r.finished or r.start)>=(r.act==4 and 18 or 12) then')
    t=once(t,'            local face=a.near and a.near.p or r.face',
           '            local face=a.near and a.range<=45 and a.near.p or r.face')
    t=once(t,'                c[7]=merge(a)','                if not capturing then c[7]=merge(a) end')
    t=once(t,'        local family\n        for i=1,7 do',
           """        local family
        if c[2] and threatened then family=2 end
        for i=1,7 do""")
    t=once(t,'if c[k] then family=k; break end','if not family and c[k] then family=k; break end')
    t=once(t,'        if #features~=72',"""        if family>=2 and family<=4 then
            features[67]=1
            features[68]=math.max((V.risk[cap or pid] or 0)/3,bit(threatened))
        end
        if #features~=72""")
    t=once(t,'if c[2] then nextEvade[sid]=V.now+10 end','if c[2] then nextEvade[sid]=V.now+16 end')
    t=once(t,'old.t+3>V.now','old.t+6>V.now')
    t=once(t,'local pathArc=goal and V.path(a.p,goal,V.sector)','local pathArc=goal and next(V.arcs) and V.path(a.p,goal,V.sector)')
    t=once(t,'if V.incomplete or a.busy or a.n<=0','if V.now<(cool[sid] or 0) or V.incomplete or a.busy or a.n<=0')
    t=once(t,'if a.hit or a.range<38 or age>=52','if a.suppressed or a.arc or a.hit or a.range<30 or age>=52')
    t=once(t,'if orders[r.sid] and not engaged(a) then','if age>=6 and orders[r.sid] and not engaged(a) and not green then')
    t=once(t,'(r.act~=1 and ((row and row.special) or (other and other.special)))',
           '(r.act~=1 and (row and row.special and row.f[1]~="SPRINT" or other and other.special))')
    t=once(t,'            if status then release(r,status,detail)',"""            if status then
                release(r,status,detail)
                if status==2 and r.act>=2 and r.act<=4 and not (row and (row.emergency or row.special)) then
                    book.edge[sid]=V.now+3
                end""")
    # Near a flag, restrict consecutive re-queries after a failed move.
    t=once(t,'if r.act==3 then cache[r.sid]=nil end',
           'if r.act==3 then cache[r.sid]=nil cool[r.sid]=V.now+12 end')
    return t


def library():
    t=source()
    # Protect a selected movement / construction until readback or danger.
    t=once(t,'row and row.capture and (r.act==3 or r.act==5)',
           '(row and row.capture and r.act~=2 and r.act~=3 and r.act~=4) or (other and other.capture)')
    t=once(t,'..row.capture)', '..((row and row.capture) or other.capture))')
    t=once(t,'        local pid=point(a,cap)', """        local pid=point(a,nil)
        local atFlag=pid>0 and dist(a.p,V.pointPos[pid])<=10
        local threatened=a.arc or a.outmatched or V.fortPressure(a)
        if capturing and not threatened and not (a.suppressed or a.supp>=.5) and
           (not atFlag or a.eng and not a.hit) and not (goal and V.sector(goal)) then return end""")
    t=once(t,'        if not family then return end','''        if not family then return end
        local helper=c[family].lock
        local prev=helper and previous[helper]
        if helper and ((orders[helper] and (orders[helper].capture or orders[helper].special or
           orders[helper].emergency or orders[helper].busy)) or (prev and prev.point and V.now-prev.t<50 and
           V.own[helper] and V.own[helper].moving) or (V.own[helper] and
           (V.own[helper].active==SQUADSTATEID_Capture or
           TTC2_Read(Squad_IsCapturingStrategicPoint,V.own[helper].sq)))) then return end''')
    t=once(t,'(row.busy or row.emergency)', '(row.busy or row.emergency or row.special)')
    # A SCAR role changes when an abandoned gun is recrewed. Check the real
    # current owner again before issuing movement to a second squad.
    t=once(t,'if not e or not TTC2_Members(e.sq) or not repair(e.sq)',
           'if not e or Player_GetID(Squad_GetPlayerOwner(e.sq))~=Player_GetID(V.player) or not TTC2_Members(e.sq) or not repair(e.sq)')
    t=once(t,'if not b or not TTC2_Members(b.sq) or not Squad_CanCastAbilityOnSquad',
           'if not b or Player_GetID(Squad_GetPlayerOwner(b.sq))~=Player_GetID(V.player) or not TTC2_Members(b.sq) or not Squad_CanCastAbilityOnSquad')
    t=once(t,'    local function candidate(',priors()+local('features')+'\n    local function candidate(')
    # Keep the dispatched opcode. A goal alone also describes ATK and AMOVE.
    # Log each visible enemy squad once for the German matchup audit. Only
    # consume snapshots already filtered by both squad and position visibility.
    t=once(t,'        V.observe(...)','''        V.observe(...)
        if side=="german" then
            book.sighted=book.sighted or {}
            for _,b in ipairs(V.enemies) do
                if b.sq and b.id and b.bp and not book.sighted[b.id] then
                    book.sighted[b.id]=true
                    emit(string.format("V2_VISIBLE t=%.3f sid=%d bp=%s",V.now,b.id,b.bp))
                end
            end
        end''')
    t=once(t,'previous[sid]={goal=q,','previous[sid]={op=f[1],goal=q,')
    t=once(t,'if #features~=48','local current=a.near\n        for _,b in ipairs(V.enemies) do if b.sq and TTC2_Read(targets,a.sq,b.id) then current=b break end end\n        extend(features,a,current)\n        if #features~=72')
    t=once(t,'    local function plan(raw)',local('joint')+local('service')+local('approach')+local('contact')+local('commerce')+local('clock')+'\n    local function plan(raw)\n        book.ready=true\n        if CM_DUAL and CM_PLAN~="combat" then return "" end')
    t=once(t,'return {observe=observe,plan=plan','return {assess=assess,start=start,observe=observe,plan=plan')
    t=once(t,'        if not enemy and a.inf then','''        if enemy then
            a.hp=Squad_GetHealthPercentage(sq)
            a.life=Squad_GetHealth(sq)
            a.moving=Squad_IsMoving(sq)
            a.cover=Squad_GetCoverLevel(sq) or 0
            a.suppressed=Squad_IsSuppressed(sq)
        end
        if a.n==1 and Squad_HasVehicle(sq) and not string.find(bp,"sturmovik") and not string.find(bp,"aircraft")
            and not string.find(bp,"plane") and not string.find(bp,"recon_flight") then a.armor=true end
        if not enemy and a.inf then''')
    t=once(t,'    local function inspect(player,sq,enemy)','    local function inspect(player,sq,enemy)\n'+local('battery_view'))
    t=once(t,'V.body,V.sector','V.inspect=inspect\n    V.body,V.sector')
    def remove(a,b):
        nonlocal t
        i=t.index(a)
        t=t[:i]+t[t.index(b,i+len(a)):]
    # Delete every alternate reservation, timeout or success rule for act 6.
    remove("    local function helper(a)","    local function observe(player")
    remove("        if a.armor and a.rally then","        if a.inf and not a.team")
    remove("        elseif r.act==6 then","        elseif r.act==7 then")
    remove("        elseif r.act==6 then","        elseif r.act==7 then")
    t=once(t,"            a.rally=rally(a)","            a.rally=nil")
    t=once(t,'        for _,sid in ipairs(V.idsOf(pending)) do',"""        if V2CombatIntent and V2CombatIntent(V,orders,pending,chosen,choose,execute,ack,group) then return "" end
        finishChoice(lines)
        for _,sid in ipairs(V.idsOf(pending)) do""")
    t=once(t,'        cursor=cursor or 0',"""        paidPlan(lines)
        if not V2CombatRepair or V2CombatRepair() then repairPlan(lines) end
        protect(lines)
        cursor=cursor or 0""")
    t=once(t,'            if not pending[sid] and not reserved[sid]','            if not book.locks[sid] and not V.own[sid].attackChosen and (book.edge[sid] or 0)<=V.now and not pending[sid] and not reserved[sid]')
    t=once(t,'        if not held and not next(chosen) then return raw end',"""        guardAdvance(lines)
        V2Budget(V.player,lines,split,function(id,op)
            -- A skipped upgrade/reinforce does not revoke a separate CAP.
            if side=="german" and op=="SNARE" then
                -- Only a ledger veto proves there was no native cast.
                ack(id,11,0)
                trace("FAUST_RELEASE",id,nil,"reason=ledger")
            end
            if V.own[id] and (op=="SNARE" or op=="ABIL") then forget(id) end
            trace("SERIALIZE",id,nil,"op="..op)
        end)""")
    t=once(t,'        settle(true)',"""        book.ready=false
        settle(true)
        for _,r in pairs(proofs) do result(r,5,"terminal") end
        for _,j in pairs(service) do if j.r then result(j.r,5,"terminal") end end
        for _,q in pairs(tx) do result(q.r,5,"terminal") end
        for _,r in ipairs(book.fixture or {}) do result(r,5,"external_validation") end""")
    t=terrain(t)
    if TRIAL and TRIAL[0]=='armor':
        # Scripted lab has no base intentions. Initialize the same empty map
        # the regular planner builds before evaluating a paid opportunity.
        t=once(t,'if CM_DUAL and CM_PLAN~="combat" then return "" end',
              'if CM_DUAL and CM_PLAN~="combat" then orders={} return "" end')
    if TRIAL and TRIAL[0] in ('armor','battery'):
        t=once(t,'local function paidPlan(lines)',local('fixture_launch')+'\nlocal function paidPlan(lines)')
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
    # Tier 1 can also run out of default sites during a base assault.
    # Try the existing denser, rotated search before failing a real order.
    t=once(t,'if pos == nil and GYM_OWN_FACTION == "german" and tier == 4 then',
           'if pos == nil then')
    t=once(t,'P5_T4_SPOT pos=', 'V2_BUILD_SPOT pos=')
    # Reuse this frame's completed-entity scan, never a cached producer handle.
    t=once(t,'    local ownEntMap = {}','    local ownEntMap = {}\n    st.v2Buildings={}')
    t=once(t,'            if not progOk or prog == nil then prog = 0 end',
           '''            if not progOk or prog == nil then prog = 0 end
            if prog>=1 then st.v2Buildings[short]=e end''')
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
    t=once(t,'    local body=table.concat(parts,',"""    joint.observe(own_p,opp_p,ownSqMap,enSqMap,ptEntMap,st.own_hq_pos,{},true)
    joint.assess(parts)
    local body=table.concat(parts,""")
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
    return attach(t,TRIAL)
