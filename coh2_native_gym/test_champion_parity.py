"""Read-only parity check using the two native policy specializations and the real MJA queue."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import realtime_duel as rt
import duplex_live


CPP = r"""
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "gym_engine.h"
#include <cassert>
#include <fstream>
#include <iostream>
using namespace gym_engine;
int main(int argc,char** argv) {
    assert(argc==2 && ResetEpisode() && g_model.generation==atoi(argv[1]));
    g_rngState=42;
    char name[128]{};
    bool shadow=GetEnvironmentVariableA("COH2_GYM_SHADOW_QUEUE",name,sizeof(name))>0;
    assert(!shadow || Shadow::Open(name));
    std::ofstream state("state",std::ios::binary),traj("traj",std::ios::binary);
    std::string obs,line;
    while (std::getline(std::cin,line)) {
        if (!line.empty()) {obs+=line+"\n";continue;}
        assert(!obs.empty());
        auto cmd=shadow ? RunGymStep<false,Shadow>(obs.c_str()) : RunGymStep<>(obs.c_str());
        std::cout<<cmd<<"\n";
        state.write((char*)&g_macState,sizeof(g_macState));
        state.write((char*)&g_rngState,sizeof(g_rngState));
        std::vector<int> ids;
        for(auto& kv:g_micStates) ids.push_back(kv.first);
        std::sort(ids.begin(),ids.end());
        for(int id:ids) {
            state.write((char*)&id,sizeof(id));
            state.write((char*)&g_micStates.at(id),sizeof(Coh2MicroState));
        }
        obs.clear();
    }
    assert(!g_macSteps.empty() && !g_micSteps.empty() && !g_ptSteps.empty());
    traj.write((char*)g_macSteps.data(),g_macSteps.size()*sizeof(GymMacStep));
    traj.write((char*)g_micSteps.data(),g_micSteps.size()*sizeof(GymMicStep));
    traj.write((char*)g_ptSteps.data(),g_ptSteps.size()*sizeof(GymPtStep));
}
"""


def inputs(side):
    # Retain only complete model ticks. A short shutdown may leave a partial trace tail.
    paths=list((rt.GYM/"realtime_tactics_audit/phase2_evidence/demo"/f"rt_{side}_d3").glob("*.trace"))
    frames,commands=[],[]
    if paths:
        for line in paths[0].read_text("ascii").splitlines():
            if line.startswith("H|"):
                obs=[line]
            elif line.startswith(("X|","P|","S|","E|")):
                obs.append(line)
            elif line.startswith("C|"):
                frames.append("\n".join(obs))
                commands.append(line.split("|",2)[2])
    if not frames:
        # Portable fixture if the audit evidence is archived elsewhere.
        for i in range(16):
            frames.append(f"H|{2.9+1.5*i:.1f}|403|20|0|292|4|6|5|100|500|500|3000|150|-103|-150|103|1|0|91|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0\n"
                "X|0|0|0|0|0\nP|3|-1|0|0|10|0\nP|1|-1|80|-94|15|0\n"
                "S|50001|0|159|-100|1|4|4|0|0|0|0|0|0|0|0|0|0|1|0|0|0|0\n")
    return frames,commands


class ChampionParity(unittest.TestCase):
    def test_shadow_matches_champions_byte_for_byte(self):
        with tempfile.TemporaryDirectory(dir=rt.GYM) as tmp,patch.dict(os.environ):
            root=Path(tmp)
            exe=root/"check.exe"
            subprocess.run(["g++","-std=c++20","-O1","-I",rt.GYM/"hook/src","-x","c++","-","-o",exe],
                           input=CPP,text=True,cwd=root,check=True)
            for k in list(os.environ):
                if k.startswith("COH2_GYM_"):
                    del os.environ[k]
            for side,gen in (("german",1595),("soviet",1587)):
                frames,expected=inputs(side)
                os.environ.update(COH2_GYM_MODEL_PATH=str(rt.CHAMPIONS[side]),COH2_GYM_FACTION=side,
                                  COH2_GYM_DIFF="3",COH2_GYM_EXPLORE="0")
                def run():
                    cmd=subprocess.check_output([exe,str(gen)],input=("\n\n".join(frames)+"\n\n").encode(),cwd=root)
                    return cmd,(root/"state").read_bytes(),(root/"traj").read_bytes()
                original=run()
                if expected:
                    self.assertEqual(original[0].decode().splitlines(),expected)
                os.environ.update(COH2_GYM_SAFE_REVERSE="0",COH2_GYM_AT_AUDIT="0",COH2_GYM_SAFE_ANTI_ARMOR="0")
                self.assertEqual(run(),original)
                output=root/(side+".jsonl")
                reader=duplex_live.Shadow(rt.DUPLEX,output,group_text=True)
                try:
                    self.assertEqual(run(),original)
                finally:
                    count=reader.close()
                rows=[json.loads(s) for s in output.read_text("utf8").splitlines()]
                observed=[r for r in rows if r["event"]=="obs"]
                self.assertEqual(count["consumed"],len(observed))
                self.assertEqual({r["frame"] for r in observed},set(range(1,len(frames)+1)))
                self.assertTrue(all(duplex_live.CHINESE.fullmatch(r["text"]) for r in rows if r["event"]=="text"))
                print("PARITY",side,gen,"real_commands",len(expected),"frames",len(frames),
                      "commands/state/trajectory",[(len(b),hashlib.sha256(b).hexdigest()) for b in original])
