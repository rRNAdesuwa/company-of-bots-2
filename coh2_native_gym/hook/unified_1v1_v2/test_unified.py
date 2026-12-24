"""Offline tests of the production generators and actual embedded Lua functions."""
from collections import Counter
from pathlib import Path
import tempfile
import math
import unittest
from unittest.mock import patch

import safety
from bridge import _components, local
from episodes import log_counts
import guard
from lupa.lua51 import LuaRuntime, LuaError
from policy import calibration,ACTIONS,PRIORS,BUILD,PARENTS,HOSTS,SOURCES,N,DIM,warm,weights,sha
from schedule import smoke_plan,train_plan,paired_plan,health_plan
import u_scar
from offline_inputs import generate


def bridge():
    return _components("{}")


def priors():
    # Synthetic curves with a near/far crossover, no game data.
    return '''local profiles={
        eg_pioneer_mp40_smg_mp={0,15,35,35,12,5,1,10,4,0.5},
        mosin_nagant_rifle_conscript_mp={0,15,35,35,6,5,4,5,4,3}}
    '''

BASIC="""
RT_Manpower=1 RT_Munition=2 RT_Fuel=3 RT_Command=4 CT_Personnel=0
now=0 p={500,200,150,8,pid=1000,race='soviet',pop=75}
q={500,200,150,8,pid=1001,race='german',pop=75}
function World_GetGameTime() return now end
function Player_GetID(x) return x.pid end
function Player_GetRaceName(x) return x.race end
function Player_GetResource(x,r) return x[r] end
function Player_GetMaxPopulation(x) return 100 end
function Player_GetCurrentPopulation(x) return x.pop end
function yes() return true end
function no() return false end
function same(x) return x end
function bit(x) return x and 1 or 0 end
"""

class Accounting(unittest.TestCase):
    def setUp(self):
        self.L=LuaRuntime()
        self.runlua=self.L.execute
        self.runlua(BASIC+local('ledger'))

    def test_racing_mark_construction_and_native_commands(self):
        self.runlua("""
        local cash=V2Cash
        local requests={{'mark',0,80},{'tm35',0,30},{'demo',0,65},{'teller',0,50},
                        {'field',0,15},{'repair',0,35},{'gun',400,0,50,13}}
        for _,a in ipairs(requests) do
            local t=assert(cash.begin(p,unpack(a)))
            local other=assert(cash.begin(q,'field',0,15))
            assert(not cash.begin(p,'mark',0,80))
            now=now+12.125
            for _,b in ipairs(requests) do assert(not cash.begin(p,unpack(b))) end
            local lines={'SQUPG|8','PROD|9','CAP|4'}
            local function split(x) return {string.match(x,'(%u+)|(%d+)')} end
            V2Budget(p,lines,split,no)
            assert(lines[1]=='' and lines[2]=='' and lines[3]=='CAP|4')
            q[2]=q[2]-15 cash.close(other,true)
            for i=1,3 do p[i]=p[i]-t.want[i] end
            cash.close(t,true)
            assert(not cash.begin(p,'repair',0,35))
            assert(not pcall(cash.close,t,true))
            now=now+.125
            for i=1,3 do p[i]=p[i]+t.want[i] end
            lines={'REINF|1','ABIL|2','REP|3'}
            V2Budget(p,lines,split,no)
            assert(lines[1]=='REINF|1' and lines[2]=='ABIL|2' and lines[3]=='REP|3')
            V2Dispatched(split(lines[1]))
            V2Dispatched(split(lines[2]))
            assert(not cash.available(p))
            now=now+.125
        end
        """)

    def test_native_debit_after_next_macro_frame(self):
        self.runlua("""
        CMlog=no TTC2_Read=function(f,...) return f(...) end
        Squad_IsValid=yes SQUADSTATEID_Ability=1 SQUADSTATEID_Move=2
        local active=1
        Squad_GetActiveCommand=function() return active end
        Player_GetResourceRate=function() return .70 end
        local function split(s) return {string.match(s,"(%u+)|(%d+)")} end
        local function start()
            local lines={"SNARE|50011|50043"}
            V2Budget(p,lines,split,no)
            V2Dispatched(split(lines[1]),true,{[50011]=11})
        end
        start()
        for i=1,12 do
            now=now+.125 p[2]=p[2]+.70*.125 V2NativeTick(now)
            assert(not V2Cash.begin(p,"mark",0,80))
            assert(not V2Cash.begin(p,"tm35",0,30))
        end
        now=1.625 p[2]=p[2]+.70*.125-25 V2NativeTick(now)
        assert(not V2Cash.available(p))
        now=2.125 p[2]=p[2]+.70*.5 V2NativeTick(now)
        now=2.25
        assert(V2Cash.available(p,0,80))
        start()
        now=10 V2NativeTick(now)
        assert(not V2Cash.available(p))
        active=0 now=10.125 V2NativeTick(now)
        now=11.625 V2NativeTick(now)
        now=11.75 assert(V2Cash.available(p))
        """)

    def test_german_mine_after_native_debit(self):
        self.runlua("""
        CMlog=no TTC2_Read=function(f,...) return f(...) end
        Squad_IsValid=yes SQUADSTATEID_Ability=1 SQUADSTATEID_Move=2
        Squad_GetActiveCommand=function() return 1 end
        Player_GetResourceRate=function() return 0 end
        local function split(s) return {string.match(s,"(%u+)|(%d+)")} end
        local other={500,200,150,8,pid=1002,race='german',pop=75}
        for _,event in ipairs({{"ABIL",30,2},{"SNARE",25,2.5},{"SNARE",25,2.25},
                               {"SNARE",25,.75}}) do
            local lines={event[1].."|50011|50043"}
            V2Budget(q,lines,split,no)
            V2Dispatched(split(lines[1]),true,{[50011]=11})
            local paid=now+.5
            now=paid q[2]=q[2]-event[2] V2NativeTick(now)
            now=paid+.5 V2NativeTick(now)
            for _,dt in ipairs({event[3],3.875}) do
                now=paid+dt
                assert(not V2Mask(q,20,0,0,50,0,0))
                assert(not V2Mask(q,21,0,0,15,0,0))
                assert(not V2Cash.begin(q,"teller",0,50))
                assert(not V2Cash.begin(q,"field",0,15))
                assert(V2Mask(other,21,0,0,15,0,0) and V2Mask(p,18,0,0,30,0,0))
                assert(V2Mask(q,17,4,0,35,0,0) and V2Mask(q,13,0,360,0,100,12))
                assert(q[2]==200-event[2])
            end
            -- Simulate the native engine returning the previous debit.
            q[2]=q[2]+event[2]
            now=paid+4
            assert(V2Mask(q,20,0,0,50,0,0) and V2Mask(q,21,0,0,15,0,0))
            local token=assert(V2Cash.begin(q,"field",0,15))
            assert(token.initial[2]==200)
            q[2]=q[2]-15 V2Cash.close(token,true)
            now=now+.125 q[2]=200
        end
        """)

    def test_interrupted_mine_real_balances_and_strict_accounting(self):
        self.runlua("""
        CMlog=no
        local function replay(kind,id,price,residual)
            local token=assert(V2Cash.begin(p,kind,0,price))
            local a={token=token,kind=kind,cost=price,eid=id,paid="scar",cancel=now+7}
            p[2]=p[2]-price
            V2TrackMineBill(a,price,now+.25)
            V2TrackMineBill(a,residual,now+7)
            p[2]=p[2]+price-residual
            assert(not V2MineAbort(a,residual,now+8,false,0))
            assert(not V2Cash.available(p))
            assert(not V2MineAbort(a,residual,now+9.125,true,0))
            assert(not pcall(V2MineAbort,a,residual,now+20,true,0))
            assert(not pcall(V2MineAbort,a,residual,now+20,false,1))
            assert(not pcall(V2MineAbort,{cancel=now},price,now+3,false,0))
            assert(not pcall(V2TrackMineBill,a,price+4,now+10))
            assert(not pcall(V2TrackMineBill,a,-1,now+10))
            local balance=p[2]
            assert(V2MineAbort(a,residual,now+9.125,false,0))
            V2Cash.close(token)
            assert(p[2]==balance and not V2Cash.available(p))
            now=now+10
        end
        replay("tm35",36093,30,16.958350241184)
        replay("field",36511,15,15.000033676624)
        replay("teller",20,50,0)
        """)
        src=bridge()
        self.assertIn('if a and V2MineAbort(a,net,now,found or objects[a.eid],products) then',src)
        self.assertEqual(src.count('V2TrackMineBill(a,net,now)'),2)

    def test_zero_bill_missing_foundation_is_an_interruption(self):
        src=bridge()
        self.runlua("""
        local live=true
        CMfind=function(p,id) if id==50002 and live then return 50002 end end
        CMbuildings=function() return {} end
        CMv=tostring CMlog=no CMsg=same Squad_IsRetreating=no
        local stops=0
        Cmd_Stop=function() stops=stops+1 end
        local function zero() return 0 end
        Player_GetResourceRate=zero Player_GetEntities=same EGroup_CountSpawned=zero
        Player_GetSquads=same SGroup_CountSpawned=zero
        SGroup_IsConstructingBuilding=no Squad_IsMoving=no
        """+src[src.index('local prices='):src.index('local function gunCancel')]+"""
        local function start()
            local token=assert(V2Cash.begin(q,'head14',400,0,50,13))
            return {placement={token=token,builder=50002,walk=18,start=now,key='G2',
                money=q[1],fuel=q[3],bp='howitzer_105mm_le_fh18_mp'}}
        end
        local r=start()
        now=15 CMsettle(q,r,now)
        assert(stops==1 and not r.noSite and not V2Cash.available(q))
        now=17 q[1]=q[1]-.002179 q[3]=q[3]-.0000739
        CMsettle(q,r,now)
        assert(r.noSite and not r.placement and not r.gun and not V2Cash.available(q))
        now=18 live=false
        local s=start()
        q[1]=q[1]-120
        now=19 CMsettle(q,s,now)
        now=85 assert(not pcall(CMsettle,q,s,now))
        assert(not s.noSite and not V2Cash.available(q))
        """)

    def test_production_during_ammo_settlement_keeps_exclusion(self):
        self.runlua("""
        local function split(s) return {string.match(s,"(%u+)|(%d+)")} end
        local t=assert(V2Cash.begin(p,"tm35",0,30))
        p[2]=p[2]-30
        V2TrackMineBill({paid="scar",cost=30,token=t},30,.25)
        now=1.5
        local lines={"PROD|8","PHASE|1","SQUPG|2","REINF|2"}
        V2Budget(p,lines,split,no)
        assert(lines[1]~="" and lines[2]=="" and lines[3]=="" and lines[4]~="")
        p[1]=p[1]-240
        V2Dispatched(split(lines[1]),true)
        assert(not V2Cash.begin(p,"mark",0,80))
        V2Cash.close(t)
        assert(p[2]==170)
        """)

    def test_damaged_battery_native_refund(self):
        src=bridge()
        self.runlua("""
        CMlog=no CMv=tostring
        Entity_GetBuildingProgress=function() return .34 end
        SGroup_CreateIfNotFound=yes SGroup_Clear=no SGroup_Add=no
        Squad_IsValid=no Entity_IsValid=no
        Player_GetResourceRate=function(p,k) return k==1 and 3.5 or .1167 end
        """+src[src.index('local function gunCancel'):src.index('local function abilityEvent')]+"""
        local function test(m,f,drift,live)
            local a={manual=true,price={400,50}}
            local r={crewCost=a,gun=45,battery=68,done={}}
            local calls=0
            q[1],q[3]=36,31
            Command_Squad=function(p)
                calls=calls+1 p[1],p[3]=p[1]+m,p[3]+f
            end
            gunCancel(q,r,now,68,45)
            local old=r.refund
            now=now+2
            q[1],q[3]=q[1]+7+(drift or 0),q[3]+.2334
            gunCancel(q,r,now,live,live)
            assert(calls==1 and r.cancelled and a.refunded)
            assert(math.abs(q[1]-43-m)<.001 and math.abs(q[3]-31.2334-f)<.001)
            assert(not pcall(V2GunRefund,a,old,m,f))
        end
        test(172.75494384766,21.594310998917)
        test(364.59011268616,45.573677301407)
        test(400,50) test(0,0)
        assert(not pcall(test,400,25))
        assert(not pcall(test,408,51))
        assert(not pcall(test,200,25,1))
        assert(not pcall(test,-8,-1))
        """)

    def test_upgrade_cancellation_cannot_credit_another_purchase(self):
        self.runlua("""
        CMlog=no TTC2_Read=function(f,...) if f then return f(...) end end
        Player_GetResourceRate=function() return 0 end
        Squad_IsValid=yes Squad_IsUpgradingAny=yes Squad_GetProductionQueueSize=no
        local function split(s) return {string.match(s,"(%u+)|(%d+)")} end
        local cash=V2Cash
        local t=assert(cash.begin(p,"head16",0,30))
        p[2]=p[2]-30
        cash.close(t,true)
        V2WatchUpgrade(p,50024,24,"optics",30,false)
        now=3 V2NativeTick(now)
        assert(not cash.begin(p,"field",0,15))
        assert(not cash.begin(p,"mark",0,80))
        local orders={"SQUPG|2","PROD|1","REINF|7","CAP|2"}
        V2Budget(p,orders,split,no)
        assert(orders[1]=="" and orders[2]~="" and orders[3]~="" and orders[4]~="")
        V2Dispatched(split(orders[2]),true)
        now=7.5 p[2]=p[2]+30 Squad_IsValid=no V2NativeTick(now)
        assert(not cash.available(p,0,15))
        now=8.5 V2NativeTick(now)
        local mine=assert(cash.begin(p,"field",0,15))
        assert(mine.initial[2]==200)
        p[2]=p[2]-15 cash.close(mine,true)
        now=10
        local q={"SQUPG|3"} V2Budget(p,q,split,no)
        p[2]=p[2]-60 V2Dispatched(split(q[1]),true,{[3]=3})
        Squad_IsValid=yes
        now=22 V2NativeTick(now)
        assert(not cash.available(p,0,30))
        Squad_IsUpgradingAny=no
        now=30 V2NativeTick(now)
        now=31 V2NativeTick(now)
        assert(cash.available(p,0,30))
        """)

    def test_wrong_balance_stale_token_and_insufficient(self):
        self.runlua("""
        p[2]=79.9
        assert(not V2Cash.begin(p,'mark',0,80))
        p[2]=90
        local t=V2Cash.begin(p,'mark',0,80)
        assert(not pcall(V2Cash.close,{pid=p.pid},true))
        p[2]=11
        assert(not pcall(V2Cash.close,t,true))
        p[2]=-1
        assert(not pcall(V2Cash.close,t,false))
        now=15
        assert(not V2Cash.begin(p,'mine'))
        """)

    def test_masks_for_every_commander_mine_and_barrage(self):
        src=local('commerce')
        self.runlua(src[src.index('local purchases='):src.index('local function settlePaid')]+"""
        for k=8,22 do
            local c=purchases[k]
            local s=k<=12 or k==18 or k==19
            local x,y=s and p or q,s and q or p
            local function ok(z,t) return V2Mask(z,k,c[2],c[3],c[4],c[5],c[6],t) end
            now=100
            assert(ok(x,100) and not ok(y) and not ok(x,100.125))
            for i,j in ipairs({3,4,5,2}) do
                if c[j]>0 then
                    local prev=x[i]
                    x[i]=c[j]-.1 assert(not ok(x))
                    x[i]=c[j] assert(ok(x))
                    x[i]=prev
                end
            end
            if c[6]>0 then
                x.pop=101-c[6] assert(not ok(x))
                x.pop=100-c[6] assert(ok(x))
                x.pop=75
            end
        end
        """)

    def test_crew_60_seconds_per_entity_and_one_shot_permission(self):
        src=bridge()
        self.runlua("""
        CMown=p
        World_OwnsSquad=no
        function Squad_GetPlayerOwner(s) return p end
        function Squad_Count() return 1 end
        Squad_HasVehicle=yes CMgate=yes Squad_EntityAt=same Entity_GetGameID=same
        Squad_GetGameID=same BP_GetAbilityBlueprint=same Squad_HasAbility=yes
        function Entity_GetHealth() return 70 end
        function Entity_GetHealthMax() return 100 end
        Squad_IsMoving=no Squad_IsUnderAttack=no Squad_IsAttacking=no Squad_IsUpgradingAny=no
        Squad_IsDoingAbility=no Squad_CanCastAbilityOnPosition=yes Squad_GetPosition=same
        SGroup_CreateIfNotFound=yes SGroup_Clear=no SGroup_Add=no
        sent=0
        function Command_SquadAbility(x,g,bp)
           assert(bp=='vehicle_crew_repair_toggle_mp')
           sent=sent+1 x[2]=x[2]-35
        end
        """+src[src.index('local paidRepair'):src.index('local prices')]+
        src[src.index('function V2Authorize'):src.index('function V2Start')]+"""
        local function ticket(id) V2Ticket={k=12,sid=id} end
        assert(not CMrepair(p,1))
        ticket(1)
        assert(not CMrepair(p,2))
        assert(CMrepair(p,1,nil,true) and sent==0)
        assert(CMrepair(p,1) and sent==1 and not V2Ticket)
        now=59.999
        ticket(1)
        local ok,why=CMrepair(p,1)
        assert(not ok and why=='cooldown' and not CMrepair(p,1,nil,true))
        ticket(2)
        assert(CMrepair(p,2))
        now=60
        ticket(1)
        assert(CMrepair(p,1) and sent==3 and p[2]==95)
        assert(not CMrepair(p,2))
        """)

class Production(unittest.TestCase):
    def setUp(self):
        self.vm=LuaRuntime()
        self.vm.execute(BASIC+local('ledger')+"""
        local bld={hq_mp=1,tank_depot_mp=2}
        local V={player=p,now=0,ids={31},enemies={},own={[31]={id=31,sq=31,n=4,hp=1}}}
        local book={st={v2Buildings=bld},locks={},edge={}}
        local side="soviet"
        local orders,pending,reserved={},{},{}
        local calls,alive={},{}
        local queue=0
        BP_GetSquadBlueprint=same BP_GetAbilityBlueprint=same BP_GetUpgradeBlueprint=same
        CM_CLEAN=true CMgate=yes CMlog=no CMv=tostring CMhq=yes CMMines=yes
        Player_HasAbility=yes Player_CanCastAbilityOnPosition=yes
        function Player_HasUpgrade(z,key) return key=="battle_phase_2_mp" end
        function CMfind(z,bp) return alive[bp] end
        function Player_GetResourceRate(z,r) return r==1 and 4 or .4 end
        function Entity_GetProductionQueueSize(h) return queue end
        function choose(k,a,b,why,preview) if preview then return not decline end calls[#calls+1]=k return {act=0,id=#calls,sid=a.id} end
        """+local('commerce')+"""
        B=bld Alive=alive Calls=calls Delay=delay Tx=tx
        _G.V=V _G.deployed=deployed _G.roomForMine=roomForMine
        function enableMines() mine={check=yes} end
        function tick(time,mp,fu,op)
            V.now,now=time,time
            V.player[1],V.player[3]=mp,fu
            local lines={op or "PROD|1|1","CAP|31|77"}
            paidPlan(lines)
            assert(lines[2]=="CAP|31|77")
            return lines[1]
        end
        function german()
            V.player,side=q,"german"
            bld.hq_mp,bld.tank_depot_mp=nil,nil
            bld.german_hq_mp,bld.hintere_panzerwerk_mp=1,2
        end
        function setQueue(n) queue=n end
        function eligible(k) return offer(q,k,bld) end
        function room(k) return surplus(q,k,bld) end
        function setTrucks(n) trucks=n end
        """)

    def test_no_reservation_for_declined_preview(self):
        self.vm.execute("""
        decline=true p[4]=2
        assert(tick(1,240,30)~="" and #Calls==0)
        p[4]=9
        assert(tick(3,300,90)~="" and #Calls==0)
        assert(tick(5,380,130)~="" and Calls[1]==11)
        """)

    def test_engineering_poll_and_gun_follow_through(self):
        # Exercise the actual scheduler every 1.5s, not just V2Mask.
        self.vm.execute("""
        freeEngineer=yes
        TTC2_Read=function(f,...) if f then return f(...) end end
        Squad_IsCapturingStrategicPoint=no
        SQUADSTATEID_Idle=1 SQUADSTATEID_Capture=2
        World_Pos=function(x,y,z) return {x=x,z=z} end
        dist=function() return 50 end
        local a={id=31,eng=true,sq=31,p={x=0,z=0},n=4,active=1,hp=1}
        V.own[31]=a V.home=a.p
        V.danger=no
        enableMines()
        p[4]=0 p[2]=0
        for i=1,24 do tick(1.5*i,50,20) end
        assert(#Calls==0)
        p[2]=80
        for i=25,34 do tick(1.5*i,50,20) end
        assert(Calls[1]==18 and Calls[2]==19 and #Calls==2)
        deployed[10]={k=18} deployed[11]={k=18} deployed[12]={k=18}
        Entity_IsValid=yes
        assert(not roomForMine(18))
        Entity_IsValid=function(id) return id~=11 end
        assert(roomForMine(18))
        german()
        q[4]=7 q[2]=50
        for i=35,44 do tick(1.5*i,50,20) end
        assert(Calls[3]==20 and Calls[4]==21)
        BP_GetEntityBlueprint=same CMsg=same World_IsInSupply=yes
        Player_CanConstructOnPosition=yes
        Alive.panzer_iv_squad_mp=true
        for i=45,56 do tick(1.5*i,400,50) end
        for _,v in ipairs(Calls) do assert(v~=14) end
        q[4]=8
        a.active=2 a.moving=true V.pointPos={}
        Squad_IsCapturingStrategicPoint=yes
        assert(not eligible(14))
        Squad_IsCapturingStrategicPoint=no
        assert(tick(85.5,300,50)~="")
        B.schweres_kriegswerk_mp=3
        Delay[13]=500
        assert(tick(102,400,110,"AMOVE|31|1|2")~="" and Calls[#Calls]==14)
        local found=false
        for _,v in ipairs(Calls) do if v==14 then found=true end end
        assert(found)
        Alive.howitzer_105mm_le_fh18_artillery_mp=true
        Delay[14]=0
        assert(not eligible(14))
        a.bp="howitzer_105mm_le_fh18_artillery_mp"
        a.members={"howitzer_105mm_le_fh18_mp"} a.eng=false
        short=same Entity_GetBlueprint=same Entity_GetGameID=same
        Entity_HasUpgrade=yes Entity_HasAbility=yes
        Squad_GetVeterancyRank=function() return 1 end
        Entity_GetBuildingProgress=function() return 1 end
        Player_CanSeeSquad=yes Squad_CanCastAbilityOnPosition=yes
        V.enemies={{sq=42,id=42,p={x=100,z=0}}}
        assert(eligible(22).b.id==42)
        Player_CanSeeSquad=no
        assert(not eligible(22))
        """)
    
    def test_battery_budget_does_not_restart_or_steal_busy_engineer(self):
        self.vm.execute("""
        german()
        local a={id=31,eng=true,sq=31,p={x=0,z=0},n=4,active=1,hp=1}
        V.own[31]=a V.home=a.p V.danger=no V.path=no
        freeEngineer=yes TTC2_Read=function(f,...) if f then return f(...) end end
        Squad_IsCapturingStrategicPoint=no SQUADSTATEID_Capture=2
        BP_GetEntityBlueprint=same CMsg=same World_IsInSupply=yes
        World_Pos=function(x,y,z) return {x=x,z=z} end
        dist=function() return 35 end
        Player_CanConstructOnPosition=function(p,g,b,pos) return pos.x>30 end
        q[4]=8 q[2]=0
        assert(tick(1,260,65)~="" and not room(14))
        Delay[13]=500
        a.busy=true
        assert(tick(21,320,110)~="" and #Calls==0)
        assert(tick(42,400,121)~="" and #Calls==0 and not room(14))
        B.schweres_kriegswerk_mp=3
        assert(not room(14))
        Alive.panzer_iv_squad_mp=true
        assert(room(14))
        assert(tick(45,410,121,"AMOVE|31|1|2")~="" and #Calls==0)
        a.busy=false
        assert(tick(54,410,109.99)~="" and not eligible(14))
        q.pop=76
        assert(tick(56,410,110)~="" and not eligible(14))
        q.pop=75
        assert(tick(58,410,110)~="" and #Calls==0)
        assert(tick(60,410,110,"AMOVE|31|1|2")~="" and Calls[1]==14)
        Delay[14]=0
        for i=1,40 do assert(tick(99+i*1.5,330,110)~="") end
        assert(#Calls==1)
        """)

    def test_infantry_window_and_decline(self):
        self.vm.execute("""
        p[4]=1 assert(tick(1,240,30)~="" and #Calls==0)
        p[4]=2 assert(tick(2,240,30)=="" and #Calls==0)
        assert(tick(27,340,30)=="" and #Calls==0)
        assert(tick(32,360,30)~="" and Calls[1]==8 and Calls[2]==9)
        assert(tick(34,360,30)~="" and #Calls==2)
        """)

    def test_tank_wait_full_price_and_loss_of_prerequisites(self):
        self.vm.execute("""
        p[4]=8 assert(tick(0,300,90)~="" and #Calls==0)
        p[4]=9 assert(tick(1,300,90)=="" and #Calls==0)
        assert(tick(20,380,100)=="" and #Calls==0)
        assert(tick(100,390,129.99)=="" and #Calls==0)
        assert(tick(102,391,130)~="" and #Calls==1 and Calls[1]==11)
        assert(tick(105,390,130)~="" and #Calls==1)
        assert(tick(180,300,90)=="")
        setQueue(1) assert(tick(182,300,90)~="")
        setQueue(0) p.pop=87 assert(tick(184,390,130)~="" and #Calls==1)
        p.pop=86 assert(tick(186,300,90)=="")
        assert(tick(322,300,90)~="" and #Calls==1)
        """)

    def test_german_live_queue_limit_and_surplus(self):
        self.vm.execute("""
        german()
        B.hintere_panzerwerk_mp=nil
        assert(not eligible(13) and not room(15))
        B.hintere_panzerwerk_mp=2
        assert(eligible(13).h==1 and not room(15))
        assert(tick(0,350,120,"PROD|2|9")=="")
        assert(tick(4,360,121,"PROD|2|9")~="" and Calls[1]==13)
        Delay[13]=0
        setQueue(1) assert(not eligible(13) and not eligible(15))
        setQueue(0) Tx[13]={} assert(not eligible(13)) Tx[13]=nil
        Alive.panzer_iv_command_squad_mp=true
        assert(not eligible(13) and not room(15))
        q[3]=175 assert(room(15) and eligible(15))
        Alive.infantry_250_halftrack_mp=true assert(not eligible(15))
        Alive.infantry_250_halftrack_mp=nil setTrucks(2) assert(not eligible(15))
        Alive.howitzer_105mm_le_fh18_artillery_mp=true assert(not eligible(14))
        """)

    def test_optics_wait_for_close_armor_before_sampling(self):
        self.vm.execute("""
        german()
        q[4]=6
        V.own[31]={id=31,sq=31,hp=1,bp="panzer_iv_squad_mp",members={42}}
        World_IsInSupply=yes Squad_HasUpgrade=no Squad_IsUpgradingAny=no Entity_HasUpgrade=no
        local held=true
        local count=0
        function send(k) assert(k=="F") return held and "1" or "0" end
        function trace(k,id) assert(k=="FAUST_HOLD" and id==31) count=count+1 end
        assert(not eligible(16) and count==1 and #Calls==0)
        held=false
        assert(eligible(16).a.id==31 and #Calls==0)
        """)

    def test_command_alternative_only_after_screen_and_full_payment(self):
        self.vm.execute("""
        german()
        q[4]=8 q[2]=0
        BP_GetEntityBlueprint=same CMsg=same World_IsInSupply=yes
        freeEngineer=yes TTC2_Read=function(f,...) if f then return f(...) end end
        Squad_IsCapturingStrategicPoint=no SQUADSTATEID_Capture=2
        World_Pos=function(x,y,z) return {x=x,z=z} end
        dist=function() return 8 end
        Player_CanConstructOnPosition=yes
        local a={id=31,eng=true,sq=31,p={x=0,z=0},n=4,active=1,hp=1}
        V.own[31]=a V.home=a.p V.danger=no V.path=no
        Alive.panzer_iv_squad_mp=true B.schweres_kriegswerk_mp=3
        assert(tick(0,265,105)=="" and #Calls==0)
        assert(tick(30,361,113)=="" and #Calls==0)
        assert(tick(40,401,118)~="" and Calls[1]==14)
        Delay[13]=0 Delay[14]=0
        assert(tick(100,270,110)=="")
        assert(tick(130,360,116)=="")
        assert(tick(146,385,119)~="" and Calls[2]==13)
        Delay[13]=0
        assert(tick(180,270,110)=="")
        Alive.panzer_iv_squad_mp=nil
        assert(tick(212,370,110)~="" and Calls[3]==13)
        Delay[13]=0 Alive.panzer_iv_squad_mp=true
        assert(tick(260,270,110)=="")
        assert(tick(291,380,115,"PHASE|4")=="PHASE|4" and #Calls==3)
        """)

    def test_first_medium_cannot_be_held_for_unfunded_85(self):
        self.vm.execute("""
        p[4]=9 decline=false
        assert(tick(0,300,90,"PROD|2|10")=="PROD|2|10")
        assert(tick(5,340,115,"PROD|2|10")=="PROD|2|10" and #Calls==0)
        assert(tick(12,380,130,"PROD|2|10")~="" and Calls[1]==11)
        """)

    def test_fuel_shortfall_near_timeout_spares_infantry_budget(self):
        self.vm.execute("""
        V.own[31].bp="t_34_76_squad_mp"
        p[4]=9
        assert(tick(0,300,90,"PROD|2|10")=="")
        assert(tick(100,620,116,"PROD|1|1")~="")
        assert(tick(136,620,125,"PROD|2|10")=="" and #Calls==0)
        assert(tick(150,620,130,"PROD|2|10")~="" and Calls[1]==11)
        assert(tick(230,300,90,"PROD|2|10")=="")
        assert(tick(366,620,125,"PROD|2|10")=="")
        assert(tick(412,620,125,"PROD|2|10")~="" and #Calls==1)
        """)

class Combat(unittest.TestCase):
    def setUp(self):
        self.vm=LuaRuntime()
        self.vm.execute(BASIC+"""
        function TTC2_Read(fn,...) if fn then return fn(...) end end
        function dist(a,b) return math.abs(a-b) end
        function Entity_CanAttackNow() return geometry end
        function Squad_HasAnyCritical() return any end
        BP_GetCriticalBlueprint=same
        function Entity_HasCritical(e,bp) if not unknown then return damage==bp end end
        V={player=p}
        """+priors()+local('features')+"""
        Full=full Features=combatFeatures Profiles=profiles
        a={id=33,bp='t_34_76_squad_mp',sq=33,armor=true,hp=.995,members={11},p=0}
        b={id=44,sq=44,armor=true,hp=.23333,life=56,members={22},p=19}
        B={shots={},locks={}}
        """)

    def test_contact_consumes_edges_and_decline_keeps_order(self):
        self.vm.execute("""
        SQUADSTATEID_Move=1 SQUADSTATEID_Capture=2
        SQUADSTATEID_Combat=3 SQUADSTATEID_AttackMove=4
        local previous={[7]={op="CAP"}}
        local pending,reserved={},{}
        local book={ready=true,st={},p=p,q=q,locks={}}
        local gunsV2={}
        local a={p=0,sq=7,id=7,bp="grenadier_squad_mp",inf=true,hit=true,members={1},hp=1,n=4,active=2}
        Squad_IsCapturingStrategicPoint=no
        local b={p=20,sq=8,id=8,bp="conscript_squad_mp",inf=true,members={2},hp=1,n=6,life=480}
        local V={ids={7},own={[7]=a},enemies={b},inspect=function(_,s) return s==7 and a or b end}
        Player_GetSquads=same Player_CanSeeSquad=yes Player_CanSeePosition=yes
        SGroup_CountSpawned=function() return 1 end
        SGroup_GetSpawnedSquadAt=function() return 8 end
        Squad_GetGameID=same Squad_IsValid=yes Squad_GetPlayerOwner=function() return p end
        Squad_GetPosition=function(s) return s==7 and a.p or b.p end
        Squad_GetActiveCommand=function() return a.active end
        lethal=no trace=no result=no group=same
        local draws,attacks,forgot=0,0,0
        local function forget() forgot=forgot+1 previous[7]=nil end
        local function choose(k)
            assert(k==23)
            draws=draws+1
            return {act=draws==2 and 23 or 0,id=draws,start=now,target=8}
        end
        function Cmd_Attack(me,other) assert(me==7 and other==8) attacks=attacks+1 end
        """+local('contact')+"""
        scan(0)
        assert(draws==1 and previous[7] and not book.edge[7] and forgot==0)
        for i=1,96 do
            b.hp=1-i/120 b.p=i<8 and 20 or 7
            scan(i*.25)
        end
        assert(draws==1) -- cooldown crossing was consumed, no stale edge
        a.active=3 b.p=16 scan(25) b.p=7 scan(26)
        a.active=4 b.p=16 scan(27) b.p=7 scan(28)
        a.active=1 previous[7].op="ATK" b.p=16 scan(29) b.p=7 scan(30)
        assert(draws==1)
        previous[7].op="MOVE" b.p=16 scan(31) b.p=8 scan(31.25)
        assert(draws==2 and attacks==1 and forgot==1 and book.edge[7]>31)
        """)

    def test_visible_threat_and_range_guard(self):
        self.vm.execute("""
        local book={}
        local function emit() end
        local function dist(a,b) return math.abs(a.x-b.x) end
        local function unit(a,b) return b.x>a.x and 1 or -1,0 end
        local function pos(x,z) return {x=x,z=z} end
        local q=pos(1,0)
        local a={id=9,inf=true,p=pos(20,0),close={p=q},closeD=19}
        local V={pointPos={[42]=q},ids={9},own={[9]=a},
            sector=no,enemies={{inf=true,smg=true,p=q}},path=no,visible=yes,now=0}
        """+local('approach')+"""
        local function level()
            local parts={"P|3|1|1.0|0.0|42|0|0"}
            assess(parts)
            assert(string.sub(parts[1],-1)==tostring(V.risk[42]))
            return V.risk[42]
        end
        assert(level()==2)
        assert(unsafeAdvance(a,q,42)=="smg")
        assert(not unsafeAdvance(a,pos(40,0),nil))
        a.close=nil
        V.sector=yes
        assert(level()==3)
        assert(unsafeAdvance(a,q,42)=="isolated")
        V.visible=no V.sector=no V.enemies={}
        V.now=4 assert(level()==3)
        V.now=10 assert(level()==0)
        V.enemies={{p=q,inf=true},{p=q,inf=true}}
        assert(level()==2)
        """)
    
    def test_point_threat_includes_visible_us_and_british_infantry_only(self):
        self.vm.execute("""
        local V={enemies={},sector=no}
        local function dist(a,b) return math.abs(a-b) end
        """+local('approach')+"""
        for _,bp in ipairs({"riflemen_squad_mp","rear_echelon_squad_mp","tommy_squad_mp",
                           "sapper_squad_mp","tommy_squad_raid_mp"}) do
            V.enemies={{bp=bp,p=25}}
            assert(pointRisk(0)==1 and not V.enemies[1].inf)
            V.enemies[2]={bp=bp,p=24}
            assert(pointRisk(0)==2)
            V.enemies[2].suppressed=true
            assert(pointRisk(0)==1)
            V.enemies[1].p=26
            assert(pointRisk(0)==0)
        end
        V.enemies={{bp="m4a3_sherman_squad_mp",p=4},{bp="brit_medic_squad_mp",p=4}}
        assert(pointRisk(0)==0)
        V.enemies={{bp="guards_troops_mp",inf=true,p=4},{bp="penal_battalion_mp",inf=true,p=4}}
        assert(pointRisk(0)==2)
        """)

    def test_rotated_placement_after_saturated_default_grid(self):
        with tempfile.TemporaryDirectory(dir=BUILD) as td:
            file=Path(td)/'placement.scar'
            src=u_scar.syntax_preview(health_plan(42,1)[1])
        self.assertIn('if pos == nil then\n                                pos, facing = P5FindT4Spot',src)
        dense=src[src.index("local function P5FindT4Spot"):src.index("local function P5ReadVisible")]
        default=src[src.index("local function Gym_FindBuildSpot"):src.index("local function Gym_Split")]
        self.vm.execute("""
        local hq={x=0,z=0}
        local function World_Pos(x,y,z) return {x=x,z=z} end
        local function Gym_EmitLog() end
        local function Player_CanConstructOnPosition(p,sg,bp,q,h)
            return bp=="bereich_festung_mp" and h.z-q.z>9
        end
        """+dense+default+"""
        local name="bereich_festung_mp"
        assert(Gym_FindBuildSpot(p,{},name,hq)==nil)
        local pos,face=P5FindT4Spot(p,{},name,hq)
        assert(pos and face and Player_CanConstructOnPosition(p,{},name,pos,face))
        assert(not P5FindT4Spot(p,{},"forbidden",hq))
        """)

    def test_blocked_cap_cancels_unsafe_walk_and_excludes_only_this_route(self):
        self.vm.execute("""
        local function pos(x,z) return {x=x,z=z} end
        local function dist(a,b) return math.abs(a.x-b.x) end
        local function unit(a,b) return b.x>a.x and 1 or -1,0 end
        local q=pos(1,0)
        local a={id=9,inf=true,p=pos(20,0),moving=true,close={p=q},closeD=19}
        local V={ids={9},own={[9]=a},pointPos={[42]=q},now=12,path=no,risk={[42]=2}}
        local orders={[9]={capture=42,indices={1,2,3}}}
        local previous={[9]={op="CAP",point=42,goal=q}}
        local book={locks={},edge={}}
        local pending,reserved,chosen={},{},{}
        local calls={}
        local function goalOf(f) return V.pointPos[f[3]] end
        local function group() return 9 end
        local function Cmd_Stop() table.insert(calls,"STOP") end
        local function ack(sid,op,id) assert(sid==9 and op==10 and id==42) table.insert(calls,"ROUTE") end
        local function forget(sid) assert(sid==9) table.insert(calls,"CLEAR") end
        local function trace(event) assert(event=="AVOID") end
        """+local('approach')+"""
        local lines={"CAP|9|42","SPRINT|9","REINF|9"}
        guardAdvance(lines)
        assert(table.concat(calls,",")=="STOP,ROUTE,CLEAR")
        assert(lines[1]=="" and lines[2]=="" and lines[3]=="REINF|9")
        orders[9].emergency=true
        calls={}
        lines[1]="RET|9"
        guardAdvance(lines)
        assert(#calls==0 and lines[1]=="RET|9")
        """)

    def test_fort_front_and_flank_are_different(self):
        self.vm.execute("""
        local book={}
        local function emit() end
        local function pos(x,z) return {x=x,z=z} end
        local function dist(a,b) return math.sqrt((a.x-b.x)^2+(a.z-b.z)^2) end
        local function unit(a,b) return (b.x-a.x)/dist(a,b),(b.z-a.z)/dist(a,b) end
        local f={fort=true,armed=true,id=53,p=pos(0,0)}
        local a={id=9,inf=true,p=pos(-32,0),fort=f,rifleRisk=true,fortD=32,moving=true}
        local V={enemies={f},risk={},ids={9},own={[9]=a}}
        function V.sector(q) if q.x>=math.abs(q.z) and q.x<=45 then return f end end
        function V.path(a,b,check) return check(b) end
        """+local('approach')+"""
        -- A side/rear flag at 18 is clear, even though 18 < 37.
        assert(pointRisk(pos(-18,0))==0 and not V.fortPressure(a))
        assert(not unsafeAdvance(a,pos(-18,0),nil))
        a.hit=true
        assert(unsafeAdvance(a,pos(-18,0),nil)=="fort")
        a.p=pos(-22,0) a.fortD=22
        assert(V.fortPressure(a))
        a.hit=false
        a.p=pos(-15,0) a.fortD=15
        assert(unsafeAdvance(a,pos(-5,0),nil)=="fort")
        a.p=pos(32,0) a.fortD=32 a.arc=V.sector(a.p)
        assert(pointRisk(pos(18,0))==3 and V.fortPressure(a))
        assert(unsafeAdvance(a,pos(18,0),nil)=="arc")
        assert(not unsafeAdvance(a,pos(32,20),nil))
        a.arc=nil a.p=pos(15,18) a.fortD=dist(a.p,f.p)
        assert(unsafeAdvance(a,pos(15,9),nil)=="approach")
        """)

    def test_full_and_known_clear_required(self):
        self.vm.execute("""
        any=false
        for _,hp in ipairs({.85,.88,.90,.92,.994999}) do a.hp=hp assert(not Full(a)) end
        a.hp=.995 assert(Full(a))
        any=true a.hp=1
        for _,name in ipairs({'vehicle_damage_engine','vehicle_destroy_engine_rear','vehicle_damage_engine_snare',
                               'vehicle_destroy_maingun','vehicle_lose_treads_or_wheels'}) do
            damage=name
            local f=Features(a,b,B)
            assert(not Full(a) and f[7]==1 and f[8]==1)
        end
        damage=nil unknown=true
        assert(not Full(a) and Features(a,b,B)[8]==0)
        unknown=false assert(Full(a))
        """)

    def test_kill_threshold_reload_geometry_and_missing_data(self):
        self.vm.execute("""
        geometry=true any=false
        a.hp=.92 B.locks[a.id]=true
        local f=Features(a,b,B)
        assert(#f==24 and f[9]==1 and f[10]==1 and f[11]==b.hp and f[12]==1)
        assert(f[13]==1 and f[14]==1 and f[15]>0 and f[16]==1)
        assert(f[17]==1 and f[18]==0 and f[19]==0)
        B.shots[33]=0 now=6.09
        f=Features(a,b,B) assert(f[18]==0 and f[19]==1 and f[20]<1)
        now=6.1 f=Features(a,b,B) assert(f[18]==1 and f[20]==1)
        geometry=false assert(Features(a,b,B)[18]==0)
        b.hp=.31 b.life=192 f=Features(a,b,B)
        assert(f[13]==0 and f[14]==0 and f[15]<0)
        f=Features(a,nil,B) assert(f[11]==0 and f[12]==0 and f[16]==0 and f[18]==0)
        """)

    def test_static_gun_and_crew_require_live_owner(self):
        self.vm.execute("""
        short=same Squad_GetBlueprint=function(s) return s.name end
        Squad_GetGameID=function(s) return s.sid end
        Squad_GetPlayerOwner=function(s) return s.owner end
        Entity_GetPlayerOwner=Squad_GetPlayerOwner
        World_OwnsSquad=no Squad_Count=function(s) return #s end
        Squad_EntityAt=function(s,i) return s[i+1] end
        Entity_GetHealth=function(e) return e.hp end
        Entity_GetHealthMax=function(e) return 400 end
        Entity_GetBuildingProgress=function(e) return e.progress end
        Entity_GetBlueprint=Squad_GetBlueprint
        Entity_GetPosition=function(e) return e.pos end
        Squad_IsUnderAttack=no vector=yes
        function view(player,sq,enemy)
        """+local('battery_view')+"""
        end
        gun={name='howitzer_105mm_le_fh18_mp',hp=400,owner=p,progress=.41,pos={x=0,z=0}}
        crew={name='howitzer_crew_mp',hp=80,owner=p}
        s={name='howitzer_105mm_le_fh18_artillery_mp',owner=p,sid=44,crew,gun,crew,crew,crew}
        assert(view(p,s,false).busy and not view(p,s,true) and not view(q,s,false))
        gun.progress=1
        local a=view(p,s,false)
        assert(a.n==5 and a.id==44 and not a.busy and a.team and a.members[1]==gun)
        gun.owner=q assert(not view(p,s,false))
        gun.owner=p crew.hp=0 assert(not view(p,s,false))
        crew.hp=80 gun.hp=0 assert(not view(p,s,false))
        """)

    def test_pioneer_and_conscript_at_two_distances(self):
        self.vm.execute("""
        a.armor=false b.armor=false
        a.weapons={Profiles.eg_pioneer_mp40_smg_mp}
        b.weapons={Profiles.mosin_nagant_rifle_conscript_mp}
        b.p=7 local near=Features(a,b,B)
        b.p=34 local far=Features(a,b,B)
        assert(near[6]==1 and near[1]==1 and far[1]==0)
        assert(near[2]>0 and near[3]>0 and far[3]<0)
        """)

class Integration(unittest.TestCase):
    def test_group_is_closed_before_launch_and_after_exit(self):
        from concurrent.futures import ThreadPoolExecutor
        import time
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            peers=['h0001s00_train_0','h0001g00_train_0']
            dirs=[Path(tmp)/p for p in peers]
            for d in dirs: d.mkdir()
            task=dict(peers=peers,deadline=time.time()+5,hard=4)
            with patch.object(safety,'no_games',return_value={}) as idle, ThreadPoolExecutor(2) as pool:
                first=pool.submit(safety.before_launch,dirs[0],task)
                for _ in range(50):
                    if (dirs[0]/'ready').exists(): break
                    time.sleep(.01)
                self.assertTrue((dirs[0]/'ready').exists())
                self.assertFalse(first.done())
                safety.before_launch(dirs[1],task)
                first.result(timeout=2)
                self.assertEqual(idle.call_count,2)
                end=pool.submit(safety.rendezvous,dirs[1],task,'done')
                safety.rendezvous(dirs[0],task,'done')
                end.result(timeout=2)
            for bad in (['../outside_0',peers[1]],peers*2,peers[:1]):
                with self.assertRaisesRegex(ValueError,'unsafe private'):
                    safety.rendezvous(dirs[1],dict(task,peers=bad),'ready')

    def test_group_retries_only_failed_slot_in_isolation(self):
        import time,episodes as ep
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            folder=Path(tmp)
            work=folder/'scratch'
            work.mkdir()
            jobs=[(d,'train','initial',BUILD/'offline'/(d['host']+'.bin')) for d in health_plan(42)]
            seen=[]
            def attempt(out,dest,task,model):
                seen.append((out.name,len(task.get('peers',[]))))
                if out.name=='h0001s00_train_0': raise ValueError('timeout')
                (out/'game.traj').touch()
                return dict(explore=True)
            from types import SimpleNamespace
            with patch.object(safety,'no_games'),patch.object(ep,'free_space'), \
                 patch.object(ep.psutil,'virtual_memory',return_value=SimpleNamespace(available=36*1024**3)), \
                 patch.object(ep,'run_attempt',side_effect=attempt):
                rows=ep.Pool(4,'dll').series(folder,work,jobs,'train',time.time()+20)
            self.assertEqual(len(rows),8)
            self.assertEqual(Counter(p for _,p in seen),{4:8,0:1})
            self.assertEqual(seen[4],('h0001s00_train_1',0))
            self.assertEqual(sum(len(r['attempts']) for r in rows),1)

    def test_parent_bytes_and_trainable_priors(self):
        self.assertEqual(N,102377)
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            for host,(version,gen,digest) in zip(HOSTS,SOURCES):
                src=BUILD/'offline'/(host+'.v1')
                path=Path(tmp)/(host+'.bin')
                path.write_bytes((BUILD/'offline'/(host+'.bin')).read_bytes())
                self.assertEqual(weights(path,host,sha(path)),gen)
                x,y=src.read_bytes(),path.read_bytes()
                i=16+4*97961
                self.assertEqual(x[16:i],y[16:i])
                for k in range(7):
                    j=i+4*DIM*k
                    self.assertEqual(x[i+640*k:i+640*(k+1)],y[j:j+640])
                    tail=memoryview(y)[j+640:j+DIM*4].cast('f')
                    expected={6:.65,8:.55} if k==5 else {}
                    for n in (*range(18),*range(20,24)):
                        self.assertAlmostEqual(tail[n],expected.get(n,0.),places=6)
                    for v,w in zip(tail[18:20],calibration(HOSTS.index(host),k+1)):
                        self.assertAlmostEqual(v,w,places=6)
                for k,name in enumerate(ACTIONS[7:],8):
                    j=i+4*DIM*(k-1)
                    row=list(memoryview(y)[j:j+4*DIM].cast('f'))
                    self.assertLess(row[159],0)
                    self.assertAlmostEqual(1/(1+math.exp(-row[159])),PRIORS[name])
                    row[159]=0
                    extras={14:{119:.75,156:.30},23:{119:.55,160:.65,176:.55},24:{176:.8},22:{119:.90,160:.5}}
                    extras.update({i:{119:.84} for i in (11,13)})
                    extras.update({i:{119:1.2} for i in (10,12,16,17)})
                    extras.update({i:{119:1.48} for i in (8,9,15,18,19,20,21)})
                    for idx,value in extras.get(k,{}).items():
                        self.assertAlmostEqual(row[idx],value)
                        row[idx]=0
                    self.assertFalse(any(row))
                path.write_bytes(y[:-1])
                with self.assertRaises(ValueError):
                    weights(path,host,sha(path))

    def test_distribution_and_expert_only(self):
        games=train_plan(42,1)+train_plan(42,2)
        for h,want in zip(HOSTS,({'german':14,'west_german':6},{'soviet':14,'aef':3,'british':3})):
            rows=[d for d in games if d['host']==h]
            self.assertEqual(Counter(d['slots'][1]['race'] for d in rows),want)
            for i in (0,10):
                self.assertEqual(len({d['map_id'] for d in rows[i:i+10]}),8)
        self.assertEqual(len(paired_plan(42)),32)
        health=health_plan(42)
        short=[health_plan(42,i) for i in (1,2,3)]
        self.assertEqual(len({d['map_id'] for g in short[:2] for d in g}),8)
        self.assertEqual(len({d['episode_id'] for g in short for d in g}),24)
        self.assertEqual(short[2],health_plan(42,3))
        for row in short:
            self.assertEqual(Counter(d['host'] for d in row),dict(soviet=4,german=4))
            self.assertEqual(len({d['map_id'] for d in row}),4)
        self.assertEqual(Counter(d['host'] for d in health),dict(soviet=4,german=4))
        self.assertEqual(len({d['map_id'] for d in health}),4)
        self.assertTrue(all(d['slots'][1]['difficulty']==3 and
                            {d['host'],d['slots'][1]['race']}==set(HOSTS) for d in health))
        for d in games+smoke_plan(42)+[d for d,_ in paired_plan(42)]:
            self.assertEqual(d['slots'][1]['difficulty'],3)

    def test_production_scar_all_factions(self):
        vm=LuaRuntime()
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            for d in smoke_plan(42):
                f=Path(tmp)/(d['episode_id']+'.scar')
                src=u_scar.syntax_preview(d)
                self.assertTrue(src.startswith('error("offline syntax check")'))
                vm.compile(src)
                self.assertEqual(src.count('vehicle_crew_repair_toggle_mp'),1)
                for bad in ('V2FixtureOrders','CM_TEST_DISABLED','SessionSetup','AI_Enable('):
                    self.assertNotIn(bad,src,bad)
                for required in ('V2Budget(','V2Dispatched(','V2Authorize(','V2Cash.begin','GE_ProjectileFired'):
                    self.assertIn(required,src,required)

    def test_receipts_and_malformed_feedback(self):
        pick='TTC2_PICK side=german t=4.0 id=4 sid=900 act=20 mask=1048577\n'
        feedback='TTC2_READ side=german t=4.0 id=4 sid=900 act=20 status='
        self.assertEqual(log_counts(pick+feedback+'1')['teller']['effective'],0)
        self.assertEqual(log_counts(pick+feedback+'1\n'+feedback+'2')['teller']['effective'],1)
        self.assertEqual(log_counts(pick+feedback+'5')['teller']['interrupted'],1)
        for bad in (pick+pick,feedback+'2',pick.replace('1048577','13'),pick+feedback.replace('900','800')+'2'):
            with self.assertRaises(ValueError):
                log_counts(bad)

    def test_isolation_and_fairness_are_independent(self):
        # Ingest a minimal recorded worker result without invoking a game.
        import episodes as ep
        from types import SimpleNamespace
        import time
        with tempfile.TemporaryDirectory(dir=BUILD) as td:
            root=Path(td)
            out,dest=root/'out',root/'dest'
            out.mkdir()
            dest.mkdir()
            model=BUILD/'offline/soviet.bin'
            d=smoke_plan(42)[0]
            receipt=dict(prelaunch={'Coh2Battle.exe':0,'RelicCoH2.exe':0},
                         finish={'Coh2Battle.exe':0,'RelicCoH2.exe':0},source_scar='script',
                         roster=d['digest'],bridge='lib')
            task=dict(roster=d,sha=sha(model),dll='lib',explore=True,purpose='smoke',
                      hard=60,deadline=time.time()+120)
            ep.save(out/'isolation.json',receipt)
            ep.save(out/'result.json',dict(passed=True,roster=d,explore=True,model_sha=sha(model),gen=1639,
                 bridge='lib',clean=True,isolated=True,exited=True,auth=3,observations=50,blocker=True,
                 rec=0,players=[],pid=1,seconds=30,prefix=False,traj_sha='traj'))
            (out/'native.log').write_text('CM 0.125 INIT race=soviet intel_now= lock=true\n'
                                        'CM 0.125 INIT race=german intel_now= lock=true\n','utf8')
            with patch.object(ep.subprocess,'run',return_value=SimpleNamespace(returncode=0)), \
                 patch.object(ep.ro,'bind'),patch.object(ep,'inspect_episode',return_value={}):
                got=ep.run_attempt(out,dest,task,model)
                self.assertTrue(got['fairness']['markers_cleared'])
                self.assertEqual(got['isolation'],receipt)
                self.assertEqual(got['isolation'],ep.load(dest/'isolation.json'))
                receipt['finish']['Coh2Battle.exe']=1
                ep.save(out/'isolation.json',receipt)
                with self.assertRaisesRegex(ValueError,'isolation check'):
                    ep.run_attempt(out,dest,task,model)

    def test_protected(self):
        report, snapshot = guard.verify()
        self.assertFalse(report["changed"])
        self.assertIn("coh2_native_gym/config/policy.json", snapshot)
        with self.assertRaisesRegex(ValueError, "runtime changed"):
            guard.verify(dict(snapshot, unknown="modified"))

    def test_production_rejects_unavailable_entitlement(self):
        with tempfile.TemporaryDirectory(dir=BUILD) as td:
            path = Path(td) / "seat.scar"
            with patch("bridge.authorized", side_effect=ValueError("denied")):
                with self.assertRaisesRegex(ValueError, "denied"):
                    u_scar.build(path, smoke_plan(42)[0])
            self.assertFalse(path.exists())


if __name__=='__main__':
    unittest.main()
