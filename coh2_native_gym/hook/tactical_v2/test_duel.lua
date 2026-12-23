-- Synthetic 1v1 world for the complete generated gym. The flag geometry and
-- spawn are from Crossroads (PID 74228). Production time and income are mocked.
local faction,legacy=...
setup(0,faction)
local sov=side=="soviet"
local other=sov and "german" or "soviet"
home=p(102.5,3.5)
local hq={id=40254,bp=GYM_BLDGS[side][0].bp,p=home,static=true}
mine={hq}
theirs={{id=40255,bp=GYM_BLDGS[other][0].bp,p=p(-home.x,-home.z),static=true}}
local flags={
    {3,-1.1,-.8,10006},{3,14.2,90.9,26620},{0,-49.1,19.2,12482},{0,-21,59,12484},
    {0,27.2,-60.5,12485},{0,-60,-35.2,12486},{0,50.9,111.4,12487},{0,17.1,40.4,12488},
    {2,88.4,96.6,12497},{0,-22,-45.2,12490},{1,-.6,-109.8,12495},{0,43.8,-23.7,12493},
    {1,2.9,121.7,12496},{2,-82.3,-79,12498},{0,48.7,37.1,12500},{3,-18.7,-88.4,13642},
    {0,-52.9,-113.9,13323},{0,65.6,-72.9,36578},{0,-58.2,69.3,36579}}
local kinds={[0]="territory","fuel","munition","victory"}
local scans,staticChecks=0,0
function World_GetStrategyPoints(g)
    scans=scans+1
    for _,f in ipairs(flags) do
        local pt={id=f[4],bp=kinds[f[1]],p=p(f[2],f[3]),progress=0,static=true}
        pts[pt.id]=pt
        EGroup_Add(g,pt)
    end
end
-- A usable EGroup entry may not support a squad member's state queries.
-- The old shared life-state filter reproducibly lost every flag and producer.
function Entity_IsSpawned(e)
    if sov and e.static then staticChecks=staticChecks+1; error("no member state") end
    if e.scenery then error("no member state on neutral objects") end
    return true
end
function Entity_IsAlive(e)
    if e.static then staticChecks=staticChecks+1; return false end
    return true
end
function Entity_GetHealth(e) return 3000 end
function Entity_GetBuildingProgress(e) return e.progress or 1 end
function Entity_GetProductionQueueSize(e) return e.queue and #e.queue or 0 end
local upgrades={}
function Player_HasUpgrade(pl,bp) return upgrades[bp]==true end
function Cmd_Upgrade(g,bp) upgrades[bp]=true end
function World_GetPlayerCount() return 2 end
World_GetPlayerAt=identity
function Player_GetRaceName(i) return i==1 and side or other end
function Player_GetTeam(i) return i-1 end
function Player_IsHuman(i) return i==1 end
function AI_IsAIPlayer(i) return i==2 end
AI_IsEnabled=AI_IsAIPlayer
function AI_GetDifficulty(i) return i==1 and 0 or 3 end
RT_Manpower=2; RT_Fuel=3
local bank,rate={0,sov and 403 or 433,20},{6,292.5,4}
function Player_GetResourceRate(_,r) return rate[r]/60 end
function Player_GetResource(_,r) return bank[r] end
function Player_AddResource(_,r,n) bank[r]=bank[r]+n end
local roster={}
own={}
local function recruit(bp)
    local id=50001+#roster
    local s=unit(id,bp,105.5,4)
    s.hp,s.p.z=1,-.5
    own[id],roster[#roster+1]=s,s
end
recruit(GYM_UNITS[side][0])
function Player_GetCurrentPopulation() return 5*#roster end
function Player_GetMaxPopulation() return 100 end
function Player_GetSquads(i) return i==1 and roster or foes end
function World_OwnsEntity(e) return e.owner==nil end
function Entity_GetPlayerOwner(e) return e.owner end
SGroup_CountSpawned=EGroup_CountSpawned
SGroup_GetSpawnedSquadAt=EGroup_GetSpawnedEntityAt
Rule_AddInterval=identity; Gym_Log=echo; BP_GetSquadBlueprint=identity
local step,builds,caps,production=0,0,0,0
function Command_EntityBuildSquad(pl,g,bp)
    local producer=g[1]
    assert(pl==1 and producer.static and bp)
    producer.queue=producer.queue or {}
    table.insert(producer.queue,{bp=bp,due=step+3})
    bank[2]=bank[2]-200
    production=production+1
end
function Command_PlayerSquadConstructBuilding(pl,g,bp,q)
    assert(pl==1 and own[g[1].id])
    builds=builds+1
    mine[#mine+1]={id=40300+builds,bp=bp,p=q,static=true,progress=.4,due=step+2}
end
function Command_SquadEntity(pl,sg,cmd,eg)
    assert(pl==1 and pts[eg[1].id]==eg[1])
    caps=caps+1
end
Cmd_AttackMove=identity
function Cmd_Attack(sg,target,queued)
    assert(own[sg[1].id] and target[1]==foes[1] and queued==false)
end
function VPTicker_GetTeamTickers(i) return PROMOTER_CAPABILITY_SESSION_WINNER and i==1 and 0 or 500 end
Gym_Init()
for i=1,40 do
    step,t=i,2.875+1.5*(i-1)
    if i==2 then bank[2]=sov and 170 or 240 end
    if i>=3 then bank={0,#roster<15 and 900 or 0,250} end
    for _,e in ipairs(mine) do
        if e.due==i then e.progress=1 end
        if e.queue and e.queue[1] and e.queue[1].due==i then recruit(table.remove(e.queue,1).bp) end
    end
    -- Simulate a recycled handle. Re-fetch the map before serialization.
    if i==12 and not legacy then pts[12500].id=-1 end
    Gym_TickSafe()
end
-- Continue with controlled opportunities on this map. No forced actions or
-- injected masks: the frozen policy still supplies every base order.
assert(#roster>=11 and builds>=2)
bank={0,0,0}
local infantry=unit(51001,GYM_UNITS[side][sov and 1 or 0],0,6)
local crew=unit(51002,GYM_UNITS[side][sov and 5 or 2],5,6)
crew.n,crew.team=5,true
function Command_SquadSquadAbility(pl,g,target,ab,skip,queued)
    assert(sov and pl==1 and g[1]==infantry and target[1]==crew)
    assert(ab=="merge_ability_mp" and not skip and not queued)
end
local helper=unit(51003,GYM_UNITS[side][0],30,4)
local vehicle=unit(51004,GYM_UNITS[side][sov and 10 or 9],0,1,
                   sov and "t_34_76_mp" or "panzer_iv_sdkfz_161_mp")
vehicle.hp=.62
local function scene(squads,count)
    roster,own=squads,{}
    for _,s in ipairs(squads) do own[s.id]=s end
    for i=1,count do t=t+1.5; Gym_TickSafe() end
end
pts[10006].owner,pts[10006].progress=1,1
weapons={{id=80,bp="team_weapon",p=p(-4),sync=true,scenery=true}}
found=p(-2); wall={id=66,bp="rough_m_01",p=p(-3),h=p(-1),scenery=true}
foes={unit(52002,GYM_UNITS[other][1],-24,4)}
infantry.attacking=true
scene({infantry,crew},1)
foes,infantry.attacking={},false
scene({infantry,crew},2)
wall,found,weapons=nil,nil,{}
scene({infantry,crew},5)
scene({vehicle,helper},5)
local foe=unit(52001,GYM_UNITS[other][sov and 0 or 1],10,4)
foe.e.weapon="ppsh_41_mp"
foes={foe}
vehicle.hp,vehicle.hit=.75,true
if not sov then infantry=unit(51005,GYM_UNITS[side][1],0,4) end
scene({vehicle,infantry},4)
t=t+1.5
PROMOTER_CAPABILITY_SESSION_WINNER=0
Gym_CheckAndNotifyEnd()
local log=table.concat(logs,"\n")
assert(not string.find(log," ERR:",1,true) and not string.find(log,"FATAL_",1,true),log)
assert(staticChecks==0 and scans==(legacy and 1 or 2),log)
assert(caps>0 and production>0 and builds>0,log)
return log
