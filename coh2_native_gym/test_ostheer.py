"""Ostheer expert production reservations, cutoff memory and role isolation."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parent


@unittest.skipUnless(sys.platform=="win32" and shutil.which("g++"),"Windows and WinLibs")
class OstheerTests(unittest.TestCase):
    def test_expert_budget_and_cutoff(self):
        source=r"""
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "gym_engine.h"
#include <cassert>
using namespace gym_engine;
int main() {
    g_faction=1;
    g_diff=3;
    ResetEpisode();
    GymObs o{};
    HomeStatus h{};
    o.t_sec=330;
    o.fuel_rate=20;
    o.pts={{0,0,80,0,101,1},{1,0,134,0,102,1},{3,0,80,80,103,1}};
    OstheerBudget b;
    b.Update(o,h);
    assert(!g_ost.cutUntil[0]);
    o.t_sec=331.5f;
    o.fuel_rate=4;
    o.pts[0].owner=1;
    o.pts[0].in_supply=o.pts[1].in_supply=0;
    g_ost.Observe(o);
    assert(g_ost.cutUntil[0]>o.t_sec && !g_ost.cutUntil[1]);
    assert(g_ost.trunk==0 && g_ost.junction[0]>=5.f);
    GymPoint distant={0,1,220,150,105,0};
    assert(b.Reconnect(o,o.pts[0])>b.Reconnect(o,distant));
    assert(!b.AllowTech(o,4));
    assert(b.AllowTech(o,3));
    assert(b.AllowUnit(o,6));
    g_ost.produced[6]=2;
    g_ost.last[6]=o.t_sec;
    o.t_sec+=30;
    OstheerBudget c;
    c.Update(o,h);
    assert(!c.AllowUnit(o,6));
    o.t_sec=600;
    assert(!c.AllowUnit(o,7));
    // Even with ample personnel and a long idle period, no third crew.
    o.own.resize(5);
    for (int i=0;i<4;++i) {
        o.own[i].uidx=i%2;
        o.own[i].sq_id=i+1;
    }
    o.own[4].uidx=6;
    o.t_sec=1700;
    OstheerBudget d;
    d.Update(o,h);
    assert(!d.AllowUnit(o,6));
    assert(d.saveMedium && !d.AllowUnit(o,8));
    o.own[4].uidx=9;
    g_mtDone=1;
    o.fuel=128;
    o.fuel_rate=32;
    OstheerBudget e;
    e.Update(o,h);
    assert(!e.AllowUnit(o,6) && !e.AllowTech(o,4));
    assert(!e.saveMedium);
    o.own[3].uidx=8;
    OstheerBudget armor;
    armor.Update(o,h);
    assert(armor.AllowTech(o,4));
    // Loss cooldown is additional to the time since production.
    g_ost.produced[6]=1;
    g_ost.produced[2]=1;
    g_ost.hadGun=true;
    h.hit=true;
    OstheerBudget lost;
    lost.Update(o,h);
    assert(!lost.AllowUnit(o,6) && !lost.AllowUnit(o,2));
    o.t_sec+=74;
    OstheerBudget early;
    early.Update(o,h);
    assert(!early.AllowUnit(o,6));
    o.t_sec+=2;
    OstheerBudget allowed;
    allowed.Update(o,h);
    assert(allowed.AllowUnit(o,6) && !allowed.AllowUnit(o,2));
    g_ost.produced[7]=2;
    o.t_sec=380;
    assert(!e.AllowUnit(o,7));
    ResetEpisode();
    assert(!g_ost.produced[6] && !g_ost.cutUntil[0] && !g_ost.previousRate);
    assert(!g_ost.lastGunOut && g_ost.trunk==-1 && !g_ost.junction[0]);
    // The nearest ordinary point on this spawn often fails to supply.
    GymObs map{};
    map.t_sec=50;
    map.own_hq_x=147.5f;map.own_hq_z=-50.5f;
    map.opp_hq_x=-153.5f;map.opp_hq_z=24.5f;
    map.pts={{0,-1,155.4f,6.4f,101,0},{0,-1,36.9f,-47.5f,102,0},{0,-1,22.7f,-94.6f,103,0}};
    g_ost.Observe(map);
    assert(!g_ost.junction[0] && g_ost.trunk==1);
    map.pts[1].owner=0;
    g_ost.Observe(map);
    assert(!g_ost.junction[1] && g_ost.trunk==2);
    map.pts[2].x=81.f;
    map.pts[2].eid=201;
    g_ost.Observe(map);
    assert(!g_ost.junction[2]);
    map.own_hq_x=0;
    assert(!SupplyPrior(map,map.pts[1]));
    // Two home engineers, two vehicles. Do not disrupt the first assignment.
    GymObs base{};
    base.own.resize(5);
    base.t_sec=640;
    for (int i=0;i<5;++i) {
        auto &s=base.own[i];
        s.sq_id=10+i; s.models=4; s.hp_frac=.8f;
        s.uidx=i<2 ? 0 : i==4 ? 1 : 9;
    }
    HomeStatus home{};
    home.repairer=10;
    home.vehicleRepair=12;
    base.pts={{3,0,60,0,11,1},{3,0,90,80,12,1}};
    base.own[4].x=55;
    base.fuel_rate=18;
    OstheerBudget reserve;
    reserve.Assign(base,home,0,0,2);
    assert(reserve.relief==11 && reserve.secondVehicle==13);
    assert(reserve.flag==0 && reserve.keeper==14);
    base.own[1].x=85;
    base.own[4].retreating=1;
    OstheerBudget field;
    field.Assign(base,home,0,0,2);
    assert(!field.relief && !field.keeper);
    base.own[1].x=1;
    OstheerBudget busy;
    busy.Assign(base,home,11,0,2);
    assert(!busy.relief);
}
"""
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            exe=Path(td)/"test.exe"
            subprocess.run(["g++","-std=c++20","-O1","-I",str(ROOT/"hook/src"),"-x","c++","-","-o",exe],
                           cwd=td, input=source, text=True, check=True, env=dict(os.environ,TEMP=td,TMP=td))
            subprocess.run([exe],cwd=td,check=True)


if __name__=="__main__":
    unittest.main()
