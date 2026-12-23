"""Compose only the verified tracks and paid executors. No pack selection."""
from pathlib import Path
from safety import CM, authorized, watch, require
HERE=Path(__file__).resolve().parent

def local(name):
    return (HERE/(name+'.scar')).read_text('utf8')+'\n'

def stage(name):
    return (CM/(name+'.scar')).read_text('utf8')+'\n'

def bridge(trial=None):
    authorized()
    s=stage('symmetric')
    # No off-faction track. Flag incomplete watch lists on cross matches.
    s=s.replace('if not CM_INTEL[faction] or check[faction]', '''if not CM_INTEL[faction] then
            CM_INTEL[faction]={}
            CM_WATCH[faction]={}
            CM_TECH[faction]={}
            CMlog("UNVERIFIED race="..faction.." reason=cross_faction_bulletins_and_doctrine")
        end
        if check[faction]''')
    s=s.replace('        CMobserve(p,true)','        if CM_DUAL then CMobserve(p,true) end')
    s=s.replace('    CM_READY=true','''    CMlog("COVERAGE soviet=14/83/129 german=119/20/100 global_equivalence=false residual=arpen_hmgs,dmg_t70,arpen_stug,panzerfaust_cost,su76_time")
    CM_READY=true''')
    observer=stage('observe')
    helpers=stage('laboratory')
    mark=stage('mark').replace('function CMmark(p,t,h)','function CMmark(p,t,h,checkOnly)')
    mark=mark.replace('    if not Entity_HasAbility(h,ab) then Entity_AddAbility', '''    if checkOnly then return true end
    if not V2Authorize(p,10,nil) then return false,"decision" end
    local token=V2Cash.begin(p,"mark",0,80)
    if not token then return false,"locked" end
    if not Entity_HasAbility(h,ab) then Entity_AddAbility''').replace('return false,"binding"','V2Cash.close(token) return false,"binding"')
    mark=mark.replace('m.pending={mu=mu','m.pending={token=token,mu=mu').replace('        m.pending=nil','        V2Cash.close(a.token)\n        m.pending=nil')
    mark=mark.replace('local paid=a.mu+(now-a.start)*Player_GetResourceRate(p,RT_Munition)-Player_GetResource(p,RT_Munition)',
        '''a.income=(a.income or 0)+(now-(a.last or a.start))*Player_GetResourceRate(p,RT_Munition)
    a.last=now
    local paid=a.mu+a.income-Player_GetResource(p,RT_Munition)''')
    veh=stage('vehicles').replace('function CMrepair(p,s,dispatch)','function CMrepair(p,s,dispatch,checkOnly)')
    # German emergency repair can emit EXECUTED without a debit exactly
    # at recharge_time. Exclude that tick in both offer and dispatch.
    boundary='if paidRepair[eid] and now-paidRepair[eid]<60 then'
    require(veh.count(boundary)==1,'unexpected repair clock')
    veh=veh.replace(boundary,'''local elapsed=paidRepair[eid] and now-paidRepair[eid]
    if elapsed and (elapsed<60 or (not sov and elapsed==60)) then''')
    veh=veh.replace('    local g=SGroup_CreateIfNotFound("cm_repair")','''    if checkOnly then return true,bp end
    if not V2Authorize(p,sov and 12 or 17,Squad_GetGameID(s)) then return false,"decision" end
    local token=V2Cash.begin(p,"repair",0,35)
    if not token then return false,"locked" end
    local g=SGroup_CreateIfNotFound("cm_repair")''').replace('    paidRepair[eid]=now','    V2Cash.close(token,true)\n    paidRepair[eid]=now')
    mines=stage('mines').replace('        a={sid=', '''        if not V2Authorize(p,({tm35=18,demo=19,teller=20,field=21})[kind],Squad_GetGameID(s)) then return false,"decision" end
        local token=V2Cash.begin(p,kind,0,spec[4])
        if not token then return false,"locked" end
        a={token=token,sid=''').replace('local out=a\n','local out=a\n                V2Cash.close(a.token)\n')
    # Reconcile a destroyed or cancelled site before returning the lock.
    # Retain the upstream charge checks and all normal completion checks.
    old="        if a and a.cancel and now-a.cancel>2 then"
    require(mines.count(old)==1 and mines.count('error("mine cancel unresolved")')==1,
            'unexpected mine cancellation logic')
    mines=mines.replace('        local complete=found and a.kind', 
        '        V2TrackMineBill(a,net,now)\n        local complete=found and a.kind')
    mines=mines.replace(old, '        if a and V2MineAbort(a,net,now,found or objects[a.eid],products) then')
    mines=mines.replace('            if math.abs(net)>0.12 or found then error("mine cancel unresolved") end',
                        '            -- The lock has closed after V2MineAbort validated the observed expense.')
    require('V2TrackMineBill(a,net,now)' in mines and 'error("mine cancel unresolved")' not in mines,
            'mine debit checks missing')
    prod=stage('production').replace('    r.placement=nil','    if a.token then V2Cash.close(a.token) end\n    r.placement=nil')
    # An accepted order is not a foundation. On a lost or stranded
    # pioneer, cancel the walk and prove no product or bill before release.
    guard='    if not found and dt<(a.key=="G2" and 65 or 18) then return end'
    require(prod.count(guard)==1,'gun placement clock')
    prod=prod.replace(guard,"""    if not found and a.key=="G2" and a.token then
        local worker=CMfind(p,a.builder)
        local fleeing=worker and Squad_IsRetreating(worker)
        if not a.abandon and (not worker or fleeing or dt>=math.min(24,6+(a.walk or 20)*.5)) then
            if worker and not fleeing then Cmd_Stop(CMsg(worker)) end
            a.abandon=now
        end
        if a.abandon and now-a.abandon>=2 and math.abs(mp)<.1 and math.abs(fu)<.1
           and not CMfind(p,"howitzer_105mm_le_fh18_artillery_mp")
           and not CMbuildings(p).howitzer_105mm_le_fh18_mp
           and not uncrewed
           and (not worker or fleeing or not Squad_IsMoving(worker) and
                not SGroup_IsConstructingBuilding(CMsg(worker),false)) then
            CMlog("GUN_NO_SITE "..CMv(p).." sid="..a.builder.." dt="..dt.." measured="..mp..","..fu)
            V2Cash.close(a.token)
            r.placement=nil
            r.noSite=true
            return
        end
    end
"""+guard)
    prod=prod.replace('        local squad,crew\n        found,squad,crew=battery(p,a.pos,nil)',
        '        local squad,crew\n        uncrewed=found\n        found,squad,crew=battery(p,a.pos,nil)')
    prod=prod.replace('    local found=nil\n    local eg=Player_GetEntities(p)',
                      '    local found,uncrewed=nil,nil\n    local eg=Player_GetEntities(p)')
    require(prod.count('uncrewed=found')==1 and prod.count('local found,uncrewed')==1,'gun site entity')
    # A damaged incomplete battery does not necessarily yield full price.
    cmd='        Command_Squad(p,g,SCMD_Destroy,false)'
    require(prod.count(cmd)==1,'gun cancellation dispatch')
    prod=prod.replace(cmd,cmd+"""
        q.creditMP=Player_GetResource(p,RT_Manpower)-q.mp
        q.creditFU=Player_GetResource(p,RT_Fuel)-q.fu""")
    start=prod.index('    -- SCMD_Destroy natively refunds')
    finish=prod.index('    r.cancelled=true',start)
    require('unexpected refund' in prod[start:finish] and 'a.refunded=true' in prod[start:finish],
            'gun cancellation settlement')
    prod=prod[:start]+'    V2GunRefund(a,q,nativeMP,nativeFuel)\n'+prod[finish:]
    boot=observer[:observer.index('local budget,latest')]
    events=observer[observer.index('local function abilityEvent'):observer.index('function Gym_Init()')]
    if not trial:
        events=events.replace('    CMlog(tag..', '''    if name~="il-2_sturmovik_attack_advanced" and name~="mark_vehicle" and
        not string.find(name,"howitzer_105mm") and not string.find(name,"vehicle_crew_repair") and
        not string.find(name,"vehicle_emergency_repair") then return end
    CMlog(tag..''')
    events=events.replace('    abilityEvent("EXECUTED",c,b)','    abilityEvent("EXECUTED",c,b)\n    if V2Event then V2Event(c,b,t) end')
    # Cache immutable blueprint lookups only. The 0.125 s ownership and
    # doctrine checks still read both live players on every tick.
    lookup="""do
local getUpgrade,upgrades=BP_GetUpgradeBlueprint,{}
local function BP_GetUpgradeBlueprint(name)
    local bp=upgrades[name]
    if not bp then bp=getUpgrade(name) upgrades[name]=bp end
    return bp
end
"""
    src='CM_RESTRICT=true\nCM_LOCAL_PAIR=true\nCM_WATCH='+watch()+'\n'+local('ledger')+boot+lookup+stage('pair')+s+'end\n'+mark+mines
    src+=helpers[:helpers.index('function CMorder(')]
    if trial:
        from fixture import setup
        src+=setup(trial,observer,veh,prod,helpers,events)
    else:
        src+=veh[:veh.index('-- Vehicle effects')]+prod[:prod.index('function CMgunProgress')]+events
        src+='''function V2Authorize(p,k,sid)
    if p~=CMown or not V2Ticket or V2Ticket.k~=k or (sid and V2Ticket.sid~=sid) then return false end
    V2Ticket=nil
    return true
end
function V2Start(p,q)
    CMown,CMcpu=p,q
    Rule_AddGlobalEvent(CMcast,GE_AbilityExecuted)
    Rule_AddGlobalEvent(CMend,GE_AbilityComplete)
    CMlog("START mode=bridgeB global_equivalence=false")
end
'''
    return src

def instrument(t,trial=None):
    from scar import once
    # Marker revocation must start before retail AI selection.
    t=once(t,'    PROMOTER_CAPABILITY_INITIALIZED = true','    CMstart()\n    PROMOTER_CAPABILITY_INITIALIZED = true')
    t=once(t,'local function Gym_TTC2(',bridge(trial)+'\nlocal function Gym_TTC2(')
    t=once(t,'    GYM_STATE.initialized = true','''    local _,other=next(st.enemy_players)
    V2Start(own_p,other)
    joint.start(own_p,other,st)
    GYM_STATE.initialized = true''')
    t=once(t,'local function Gym_ExecCommands(','''local function Gym_ExecCommands(''')
    t=once(t,'            joint.dispatched(f,ok)','            V2Dispatched(f,ok,ownSqMap,ownEntMap)\n            joint.dispatched(f,ok)')
    if trial:
        t=once(t,'or on~=(not h) or diff','or on~=(not h and not CM_TEST_DISABLED) or diff')
        t=once(t,'cmdStr=joint.plan(cmdStr)','cmdStr=joint.plan(V2FixtureOrders(cmdStr))')
    require(t.count('vehicle_crew_repair_toggle_mp')==(2 if trial and trial[0] in ('cycle','focus','armor') else 1),'unexpected crew repair path')
    return t
