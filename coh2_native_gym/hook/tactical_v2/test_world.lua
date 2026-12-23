-- Only used by lupa.lua51. Assertions deliberately distinguish sending and observing.
SQUADSTATEID_Idle=1; SQUADSTATEID_Ability=2; SQUADSTATEID_Construction=3; SQUADSTATEID_Capture=4
OT_Neutral=7; ANY=1; RT_Munition=1
function World_Pos(x,y,z) return {x=x,z=z} end
function p(x,z) return World_Pos(x,0,z or 0) end
function unit(id,bp,x,n,ebp)
    local q=p(x)
    return {id=id,bp=bp,n=n or 6,max=n or 6,hp=.9,p=q,
        e={bp=ebp or bp,id=100+id,p=q,h=p(1),sync=ebp~=nil}}
end
function identity(a) return a end
BP_GetName=identity; BP_GetAbilityBlueprint=identity; BP_GetUpgradeBlueprint=identity
BP_GetEntityBlueprint=identity; Player_GetID=identity; PromoterCapability_NormalizeRace=identity
function Player_GetRaceName() return side end
function Player_GetResource() return 100 end
function Player_CanConstructOnPosition() return true end
function Player_HasUpgrade() return false end
function Player_CanSeeSquad(_,s) return not s.hidden end
function Player_CanSeeEntity(_,e) return not e.hidden end
function Player_CanSeePosition(_,q) return not q.hidden end
function Player_GetEntities(id) if id==1 then return mine else return theirs end end
function Player_GetStrategicPointCaptureProgress(_,pt) return pt.progress end
function Entity_IsStrategicPoint(e) return e.strategic end
function Entity_IsStrategicPointCapturedBy(e,pl) return e.owner==pl end
function SGroup_CreateIfNotFound() return {} end
function SGroup_Clear(g) for i=#g,1,-1 do g[i]=nil end end
function SGroup_Add(g,s) g[#g+1]=s end
function SGroup_CountSpawned(g) return #g end
function SGroup_GetSpawnedSquadAt(g,i) return g[i] end
function Squad_GetAttackTargets(s,g) if s.target then SGroup_Add(g,s.target) end end
EGroup_CreateIfNotFound=SGroup_CreateIfNotFound; EGroup_Add=SGroup_Add; EGroup_Clear=SGroup_Clear
function EGroup_CountSpawned(g) return #g end
function EGroup_GetSpawnedEntityAt(g,i) return g[i] end
function World_GetGameTime() return t end
function World_OwnsSquad() return false end
function World_OwnsEntity() return true end
function World_GetNumEntities() return #products end
function World_GetEntity(i) return products[i+1] end
function World_GetEntitiesNearPoint(pl,g,q,d,filter)
    assert(filter==OT_Neutral and pl==1)
    for _,w in ipairs(weapons) do EGroup_Add(g,w) end
end
function World_GetNeutralEntitiesNearPoint(g,q,d)
    if wall then EGroup_Add(g,wall) end
end
function Squad_GetPlayerOwner(s) return s.owner or 1 end
function Squad_GetGameID(s) return s.id end
function Squad_GetBlueprint(s) assert(not s.hidden); return s.bp end
function Squad_Count(s) return s.n end
function Squad_GetMax(s) return s.max end
function Squad_GetPosition(s) assert(not s.hidden); return s.p end
function Squad_EntityAt(s,j)
    if j==0 then return s.e end
    if j<s.n then return {id=s.id*1000+j,bp="soldier",p=s.p} end
end
function Squad_IsValid(sid) return own[sid]~=nil end
function Squad_GetSuppression(s) return s.supp or 0 end
function Squad_IsSuppressed(s) return s.suppressed end
function Squad_IsPinned(s) return s.pinned end
function Squad_IsRetreating(s) return s.ret end
function Squad_IsUnderAttack(s) return s.hit end
function Squad_IsAttacking(s) return s.attacking end
function Squad_IsMoving(s) return s.moving end
function Squad_IsInHoldEntity() return false end
function Squad_IsInHoldSquad() return false end
function Squad_IsReinforcing() return false end
function Squad_IsUpgradingAny() return false end
function Squad_GetHealthPercentage(s) return s.hp end
function Squad_GetCoverLevel(s) return s.cover or 0 end
function Squad_GetActiveCommand(s) return s.active or SQUADSTATEID_Idle end
function Squad_GetSlotItemCount() return 0 end
function Entity_IsOfType() return false end
function Entity_IsPartOfSquad(e) return e.occupied end
function Squad_HasTeamWeapon(s) return s.team end
function Squad_HasAbility(s,ab) return ab=="merge_ability_mp" end
function Squad_CanCastAbilityOnSquad(s,ab,b) return not b.illegal end
function Squad_CanCaptureTeamWeapon(s,e) assert(not e.hidden); return not e.illegal end
function Squad_FindCover(s,seed,r)
    assert(r>=3 and r<=6); searches=searches+1; return found or seed
end
function Entity_GetWeaponHardpointCount(e) return e.weapon and 1 or 0 end
function Entity_GetWeaponBlueprint(e,j) return e.weapon end
function Entity_HasUpgrade(e) return e.armed end
function Entity_IsEBPObjCover(bp) return bp=="rough_m_01" or bp=="fieldfence_01" end
function Entity_GetBuildingProgress(e) return 1 end
function Entity_IsSpawned(e) return true end
function Entity_IsSyncWeapon(e) assert(not e.hidden); return e.sync end
function Entity_IsValid(id) return id>0 end
function Entity_GetHeading(e) assert(not e.hidden); return e.h end
function Entity_IsMoving(e) return e.moving end
function Entity_CanAttackNow(e,q) return e.canFire end
Entity_GetPosition=Squad_GetPosition; Entity_GetGameID=Squad_GetGameID; Entity_GetBlueprint=Squad_GetBlueprint
function Command_SquadMovePos(pl,g,d,q,reverse)
    assert(reverse and q==false); call="reverse"; dest=d
end
function Command_SquadMovePosFacing(pl,g,d,f,q,reverse)
    assert(not q and f); call=reverse and "gun" or "face"; dest=d
end
function Command_PlayerSquadConstructBuilding(pl,g,bp,a,b,q) call="bag"; left=a; right=b end
function Command_PlayerSquadConstructFence(pl,g,bp,a,b,q) call="fence"; left=a; right=b end
function Cmd_CaptureTeamWeapon(g,e,q) assert(not q and e[1]==weapons[1]); call="recrew" end
function Cmd_Move(g,d,q) assert(not q); call="move"; dest=d end
function Cmd_Ability(g,ab,target,last,skip,q)
    assert(g[1]==own[3] and target[1]==a and not skip and not q and ab=="repair"); call="repair"
end
function Command_SquadSquadAbility(pl,g,b,ab,skip,q)
    assert(not skip and not q and ab=="merge_ability_mp" and g[1]==a and b[1]==own[3]); call="merge"
end
function Cmd_Stop() call="stop" end
function Cmd_Attack(g,e,q,stationary) assert(stationary and not q); call="attack" end
function split(s,sep)
    local out={}
    for x in string.gmatch(s,"[^"..sep.."]+") do out[#out+1]=x end
    return out
end
function wire(s)
    local f=split(s,"|")
    if f[2]=="D" then
        assert(#f==54,"dimensions "..#f)
        for i=7,54 do assert(tonumber(f[i])) end
        requests[#requests+1]=f
        local mask=tonumber(f[4])
        local act=(f[3]=="1" and math.floor(mask/2^take)%2==1) and take or 0
        return #requests.."|"..act.."|-0.5"
    end
    if f[2]=="R" then reads[#reads+1]=tonumber(f[5])
    elseif f[2]=="W" then outcomes[#outcomes+1]=f
    elseif f[2]=="A" then acks[#acks+1]=f else error(s) end
    return "OK"
end
function echo(s) logs[#logs+1]=s end
function setup(k,faction)
    t=40; take=k; searches=0; side=faction or "soviet"
    requests={}; reads={}; outcomes={}; acks={}; logs={}
    call=nil; dest=nil; wall=nil; found=nil
    mine={}; theirs={}; products={}; weapons={}; pts={}; foes={}
    home=p(-100)
    a=unit(1,"conscript_squad_mp",0)
    own={[1]=a}
    if Gym_TTC2 then branch=Gym_TTC2(side,identity,echo,split,function(s) return "repair" end,wire) end
end
function tick(raw,dt)
    t=t+(dt or 0)
    parts={}
    branch.observe(1,2,own,foes,pts,home,parts)
    local lines=branch.plan(raw or "")
    for _,line in ipairs(split(lines,";")) do
        local f=split(line,"|")
        if f[1]=="TTC2" then
            local ok=branch.execute(f)
            branch.dispatched(f,ok)
        end
    end
    return lines
end
function tank()
    a=unit(1,"t_34_76_squad_mp",0,1,"t_34_76_mp")
    a.hp=.62; own[1]=a
end
function point(x,z) pts[40]={id=40,p=p(x,z),progress=1,owner=1,strategic=true} end
function enemy(bp,x,ebp)
    b=unit(2,bp,x,4,ebp); b.e.h=p(-1); foes[2]=b
end
function team()
    c=unit(3,"m1910_maxim_heavy_machine_gun_squad_mp",7,6,"m1910_maxim_heavy_machine_gun_mp")
    c.team=true; c.n=4; c.hp=.65; own[3]=c
end
function assertRead(...)
    local expected={...}
    assert(#reads==#expected,"readback size: "..table.concat(reads,",").." logs "..table.concat(logs,"\n"))
    for i,x in ipairs(expected) do assert(reads[i]==x,table.concat(logs,"\n")) end
end
