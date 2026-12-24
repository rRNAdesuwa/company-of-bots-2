"""Execute the generated SCAR branches in isolation. No game, command or policy writes."""
import unittest
import safety
from lupa.lua51 import LuaRuntime
from scar import library
from bridge import local

class Threat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src=library("local profiles={}\n")

    def setUp(self):
        self.lua=LuaRuntime()
        s=self.src
        prefix=s[s.index('    local function threat('):s.index('    local function recrew(')]
        after=s[s.index('        if family==2 then\n            local recent'):s.index('        r.id,r.act,r.sid,r.start,r.origin,r.hp=')]
        cooldown=next(x for x in s.splitlines() if 'if c[2] then nextEvade' in x)
        matched=next(x for x in s.splitlines() if 'a.outmatched=a.inf' in x)
        self.lua.execute('''
            local nextEvade,lastEscape={},{}
            V={now=0,visible=function()return true end,sector=function() return false end,
               fortPressure=function(a) return a.armed end,path=function()return false end}
            function pos(x,z) return {x=x,z=z} end
            function dist(a,b) return math.sqrt((a.x-b.x)^2+(a.z-b.z)^2) end
            function unit(a,b) return 1,0 end
            function canSnare() return false end
            function targets() return true end
            a={id=9,p=pos(0,0),inf=true,supp=0,cover=0,range=25,closeD=18,hit=true,
               close={smg=true,p=pos(-18,0),id=43}}
            function evaluate()
        '''+matched+'''
            end
        '''+prefix+'''
            risk=threat
            function try(t,act)
                V.now=t
                evaluate()
                local c={[2]=evade(a,false)}
                if not c[2] then return false end
                local sid,family=a.id,2
        '''+cooldown+after+'''
                return true
            end''')

    def test_close_only_and_per_enemy_hysteresis(self):
        self.lua.execute('''
            assert(not try(0,0))
            a.close.p=pos(-12,0) a.closeD=12
            a.cover=2 assert(not try(0,0))
            a.cover=0 assert(try(0,2))
            a.close.id=44
            assert(not try(15,2) and try(16,0))
            a.close.id=43
            assert(not try(32,2) and try(42,2))
            a.close.id=44 a.close.suppressed=true
            assert(not try(59,0))
        ''')

    def test_machine_gun_bunker_armor(self):
        self.lua.execute('''
            a.hit=false a.moving=true a.arc={id=51,p=pos(-36,0)}
            assert(not try(0,2))
            a.supp=.2 a.suppressed=true a.hit=true a.near={id=39,p=pos(15,0)}
            assert(not try(0,2))
            a.arc.p=pos(-28,0) a.supp=.55 assert(not try(0,2))
            a.supp=.2 assert(try(0,2))
            a.suppressed=false a.hit=false
            a.arc=nil a.supp=0 a.fort={id=66,p=pos(-10,0)}
            assert(not risk(a,true))
            a.armed=true assert(try(18,2))
            a.armed=false a.heavyTank={id=90,p=pos(-12,0),sq=90} a.heavyD=12
            assert(not risk(a,false))
            a.hit=true assert(try(36,2))
        ''')

    def test_reinforcement_features_require_actual_pressure(self):
        src=local('joint')
        self.lua.execute('''
            function bit(v) return v and 1 or 0 end
            function dist(a,b) return math.abs(a-b) end
            local member={hp=1,n=4,max=4,supp=0,cover=0,range=60,id=42,inf=true,p=80}
            local V={player=1,own={member},home=0}
            local V2Cash={available=function()return funds end}
            local book={st={v2Buildings={}}}
            function CMfind() return duplicate end
            function Player_GetCurrentPopulation() return 39 end
            function World_GetGameTime() return 500 end
            function extend(x) status=x[12] end
            function send() return "0" end
        '''+src[:src.index('local function forget')]+'''
            local function check(k) choose(k,member,nil,"preview",true) return status end
            assert(check(8)==0 and check(9)==0 and check(15)==0)
            member.heavyTank={} member.heavyD=40
            assert(check(8)==0)
            book.mediumSeen=true
            assert(check(8)==1 and check(9)==0)
            member.arc={} member.suppressed=true
            assert(check(9)==1)
            duplicate=true assert(check(8)==0 and check(9)==0)
            member.n=3 assert(check(15)==0)
            funds=true assert(check(15)==1)
        ''')

    def test_field_repair_can_reach_free_traveller(self):
        self.lua.execute('''
            local pio={id=7,sq=7,p=18,active=3,n=4,eng=true}
            local spare={id=8,sq=8,p=200,n=4,eng=true}
            local tank={id=1,sq=1,p=0,hp=.70,armor=true}
            local book={locks={},edge={},st={}}
            local pending,reserved={},{}
            local orders={[7]={capture=13}}
            local V={ids={1,7,8},own={[1]=tank,[7]=pio,[8]=spare},now=5,home=-90,
               pointPos={[13]=50},path=function()return false end,danger=function()return false end}
            function emit() end
            function dist(a,b) return math.abs(a-b) end
            function bit(x) return x and 1 or 0 end
            function lethal() return false end
            function repair() return true end
            function TTC2_Read(f,...) return f(...) end
            SQUADSTATEID_Capture=3
            function Squad_IsCapturingStrategicPoint() return cap end
            function result() end
            function forget() end
            local draws=0
            function choose(k,a,e)
                assert(k==6 and e==pio)
                draws=draws+1
                return {act=draws==1 and 0 or 6}
            end
        '''+local('service')+'''
            assert(not findEngineer(tank,0))
            assert(reliefEngineer(tank,0)==pio)
            cap=true assert(not reliefEngineer(tank,0))
            cap=false pio.p=40 assert(not reliefEngineer(tank,0))
            pio.p=18 spare.retreating=true assert(not reliefEngineer(tank,0))
            spare.retreating=false book.st.pending_build={sid=8}
            assert(not reliefEngineer(tank,0))
            book.st.pending_build=nil
            assert(not requestService(tank,pio,0))
            assert(not book.locks[1] and not book.locks[7])
            V.now=13 assert(not requestService(tank,pio,0))
            V.now=14 assert(requestService(tank,pio,0))
            assert(draws==2 and book.locks[1] and book.locks[1]==book.locks[7])
        ''')

    def test_no_retarget_during_a_confirmed_shot(self):
        self.lua.execute('''
            local book={locks={},edge={},st={}}
            local pending,reserved,previous={},{},{}
            local a={id=1,sq=1,p=0,hp=.8,armor=true,active=4,bp="tank"}
            local b={id=2,sq=2,p=16,armor=true,hp=.23,life=92}
            local gunsV2={tank={0,5,160,40}}
            function TTC2_Read(f,...) return f(...) end
            function targets() return true end
            function Squad_IsAttacking() return firing end
            function lethal() return false end
            function bit(x) return x and 1 or 0 end
            function trace() end
            function dist(a,b) return math.abs(a-b) end
            function choose() return {act=0,id=100} end
        '''+local('contact')+'''
            assert(criticalTarget(a,b))
            firing=true assert(not engage(a,b,0,true))
            firing=false assert(engage(a,b,1,true))
            assert(not engage(a,b,6,true))
            assert(engage(a,b,9,true))
            a.hit=true a.hp=.36 b.life=210 assert(not engage(a,b,18,true))
        ''')

    def test_contact_preserves_uncontested_cap(self):
        self.lua.execute('''
            SQUADSTATEID_Capture=1
            local book={st={},locks={}}
            local pending,reserved,previous={},{},{}
            local V={}
            local a={id=15,sq=15,active=1,bp="pioneer_squad_mp",inf=true,hp=.85,n=4,p=0,eng=true}
            local b={id=18,sq=18,inf=true,hp=1,life=480,p=32}
            function dist(a,b) return math.abs(a-b) end
            function lethal() return false end
            function bit(x) return x and 1 or 0 end
            function trace() end
            function TTC2_Read(f,x) return f(x) end
            function Squad_IsCapturingStrategicPoint() return true end
            local n=0
            function choose() n=n+1 return {id=n,act=0} end
        '''+local('contact')+'''
            assert(not engage(a,b,1,false,"sight"))
            b.p=10 a.hit=true assert(not engage(a,b,2,false,"sight"))
            b.p=7 b.armor=true assert(not engage(a,b,3,false,"close"))
            b.armor=false assert(engage(a,b,4,false,"close") and n==1)
            assert(not book.edge[15])
        ''')

if __name__=='__main__':
    unittest.main()
