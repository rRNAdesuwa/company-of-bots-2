-- Run the exact Lua probe loop under Lua 5.1. State changes here are synthetic.
local action=...
setup(action)
own={}
t=0
local hq={id=999,bp="buildings/soviet/hq_mp.rgd",p=p(157.5,-103.5)}
mine={hq}
local slot=0
local squads={}
local timer
Gym_Log=echo
function World_GetPlayerCount() return 2 end
World_GetPlayerAt=identity
function Player_GetRaceName(id) return id==1 and "soviet" or "german" end
function AI_Enable(pl,value) assert(not value) end
function AI_IsEnabled() return false end
BP_GetSquadBlueprint=identity
function Player_GetSquads(pl) assert(pl==1); return squads end
SGroup_CountSpawned=EGroup_CountSpawned
SGroup_GetSpawnedSquadAt=EGroup_GetSpawnedEntityAt
function Util_CreateSquads(owner,g,bp,q)
    slot=slot+1
    local isMG=string.find(bp,"maxim",1,true)
    local body=(isMG and "m1910_maxim_heavy_machine_gun_mp") or (bp=="t_34_76_squad_mp" and "t_34_76_mp")
    local s=unit(slot,bp,q.x,body and not isMG and 1 or 6,body)
    s.team,s.owner=isMG,owner
    if owner==1 then own[slot]=s; squads[#squads+1]=s end
    if slot==1 then a=s else b=s end
    SGroup_Add(g,s)
end
function Squad_SetPosition(s,q,face)
    s.p,s.e.p=q,q
    s.e.h=p(face.x>q.x and 1 or -1)
    if action==3 then
        if s.owner==1 then s.e.canFire=true end
        wall={id=100557,bp="rough_m_01",p=p(60.69,91.90),h=p(-.35,.94)}
        found=p(62,90.8)
    end
end
function Squad_SetHealth(s,hp) s.hp=hp end
function Squad_SetInvulnerable() end
function World_GetStrategyPoints(g)
    -- The nearest strategic point is 59 m from the original probe seed.
    EGroup_Add(g,{id=11368,p=p(84.55,-42.94),strategic=true})
    EGroup_Add(g,{id=11332,p=p(65.22,-118.96),strategic=true})
end
function Entity_InstantCaptureStrategicPoint(e,pl)
    assert(pl==1 and e.id==11332)
    e.progress,e.owner=1,pl
end
function Cmd_AbandonTeamWeapon(g,keep,queued)
    assert(g[1]==b and keep and not queued)
    b.team=false
    weapons={b.e}
    b.e={id=234,bp="soldier",p=b.p}
end
local memberAt=Squad_EntityAt
function Squad_EntityAt(s,i)
    if i==1 and s.team then return {id=888,bp="soldier",p=s.p} end
    return memberAt(s,i)
end
function Entity_Kill(e) assert(e.id==888); b.n=b.n-1 end
function Cmd_Ability(g,ab,target,last,skip,q)
    assert(g[1]==b and ab=="soviet_repair_ability_mp" and target[1]==a and not skip and not q)
    call="repair"
end
function Command_SquadSquadAbility(pl,g,z,ab,skip,q)
    assert(g[1]==a and z[1]==b and ab=="merge_ability_mp" and not skip and not q)
    call="merge"
end
function Rule_AddInterval(fn,d) assert(d==1.5); timer=fn end
function Rule_RemoveMe() timer=nil end
Gym_Init()
local moved=0
for i=1,96 do
    if not timer then break end
    t=t+1.5
    timer()
    if call=="reverse" then
        moved=moved+1
        local q=moved==1 and p(a.p.x-3,a.p.z) or dest
        a.p,a.e.p=q,q
    elseif call=="bag" then
        if mine[2] then
            mine={hq}
            products={{id=91,bp="sand_bag_soviet_mp",p=left,h=p((right.x-left.x)/8,(right.z-left.z)/8)}}
        else
            mine[2]={id=90,bp="sand_bag_soviet__construction__mp",p=left}
        end
    elseif call=="face" then
        a.p=dest
        if action~=2 then a.cover=2 end
    elseif call=="recrew" then
        b.team,b.e,weapons=true,weapons[1],{}
        call=nil
    elseif call=="move" then
        a.p,b.p=dest,dest
    elseif call=="repair" then
        a.hp=math.min(1,a.hp+.12)
    elseif call=="merge" then
        a.n,b.n=5,6
    end
end
assert(not timer,table.concat(logs,"\n"))
return table.concat(logs,"\n")
