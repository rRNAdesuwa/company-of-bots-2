"""Offline differential replay of complete frame streams against unmodified P4."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "hook/build/tactical_v2"
# GymTrajHeader followed by GymMacStep, GymMicStep and GymPtStep.
LAYOUT = (("mac",660,468), ("mic",444,376), ("pt",1556,176))
CASES = (
    ("soviet","eval_realtime_soviet_d3_audio_*/rt_soviet_d3/*_p11488_e1.trace"),
    ("soviet","eval_realtime_soviet_p4r3_r06_*/rt_soviet_d3/*_p74228_e1.trace"),
    ("german","realtime_tactics_audit/smoke/rt_german_d3/*_p25244_e1.trace"),
    ("german","base_audit/german/traces/*.trace"),
    ("german","base_audit/ostheer/traces/*.trace"),
    ("german","vp_audit/germanSmoke/traces/*.trace"),
    ("soviet","base_audit/final1/traces/*.trace"),
    ("soviet","base_audit/final2/traces/*.trace"),
)


def observations(path):
    """Read only original observations. A/D/T/C are outputs, not action receipts."""
    frames, recorded = [], []
    frame = None
    for line in path.read_text("ascii").splitlines():
        if line.startswith("H|"):
            assert frame is None
            frame = []
        if line.startswith(("H|","X|","B|","P|","S|","E|")):
            frame.append(line)
        if line.startswith("C|"):
            assert frame and len(frame[0].split("|")) == 41
            frames.append("\n".join(frame))
            recorded.append(line.split("|",2)[2])
            frame = None
    # Some realtime captures end halfway through a row. Only C closes a frame.
    assert frames, path
    return frames, recorded


def extend(frame):
    # Historical captures lack the TTC2 view. Never invent Q, sightings or replies.
    return frame + "".join(f"\nV|{sid}|0|0|0|0|0|0|0|0|0"
                           for sid in re.findall(r"^S\|(\d+)\|", frame, re.M))


def environment(side, folder, p4):
    control = ROOT / f"eval_p4_r3_{side}_B_16_20261217_035337_292"
    frozen = json.loads((control/"frozen.json").read_text("utf8"))[side]
    model = Path(frozen["path"])
    actor = control/"initial"/side/"tactical_branch_v1.bin"
    assert hashlib.sha256(model.read_bytes()).hexdigest() == frozen["sha256"]
    assert hashlib.sha256(actor.read_bytes()).hexdigest() == frozen["initial_sidecar"]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("COH2_","PROMOTER_"))}
    env.update(COH2_GYM_MODEL_PATH=str(model), COH2_GYM_TRAJ_DIR=str(folder),
               COH2_GYM_DIFF="3", COH2_GYM_FACTION=side, COH2_GYM_EXPLORE="0",
               COH2_GYM_TEMP_MAC=".65", COH2_GYM_TEMP_MIC=".5", COH2_GYM_TEMP_PT=".6",
               COH2_GYM_TEMP_GATE=".35", COH2_TACTICAL_TEMP="1", COH2_TACTICAL_SAMPLE="0",
               COH2_TACTICAL_SEED="42")
    env["COH2_TACTICAL_"+side.upper()] = str(actor) if p4 else ":all-KEEP:"
    return env


def replay(exe, side, frames, p4=False):
    h = frames[-1].split("\n",1)[0].split("|")
    # Flush V4 to an isolated temp folder. No outcome is inferred from playback.
    end = "END|-1|-1|"+"|".join(h[i] for i in (10,11,1,37,38,39,40))
    payload = "\n\n".join(frames)+"\n\n"+end+"\n"
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        proc = subprocess.run([exe,"--wire"],cwd=tmp,env=environment(side,tmp,p4),
                              input=payload,capture_output=True,text=True,timeout=60)
        assert proc.returncode == 0, proc.stderr[-1500:]
        orders = proc.stdout.splitlines()
        assert orders.pop() == "OK" and len(orders) == len(frames)
        file, = Path(tmp).glob("*.traj")
        raw = file.read_bytes()
    assert struct.unpack_from("<Iii",raw)==(0x47594D34,int(side=="german"),3)
    counts = struct.unpack_from("<3i",raw,28)
    assert counts[0] == len(frames)
    result = dict(commands=orders)
    offset = 128
    for (name,size,time_offset), count in zip(LAYOUT,counts):
        rows = defaultdict(list)
        for _ in range(count):
            t, = struct.unpack_from("<f",raw,offset+time_offset)
            # Ignore only reward, which can be backfilled after a later capture.
            rows[t].append(raw[offset:offset+size-4])
            offset += size
        result[name] = rows
    assert offset == len(raw) and len(result["mac"]) == len(frames)
    assert set(result["mic"]) | set(result["pt"]) <= set(result["mac"])
    return result


def compare(ref, test):
    a,b = ref["commands"], test["commands"]
    diff = [i+1 for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
    def economy(x):
        return re.findall(r"(?:BUILD|PROD|PHASE|HQUPG)\|[^;]*;",x)
    rows = dict(frames=len(a), different=len(diff), first=diff[:1],
                economy_diff=sum(economy(x)!=economy(y) for x,y in zip(a,b)),
                cmd=[sum(x.count(";") for x in orders) for orders in (a,b)])
    for name,_,_ in LAYOUT:
        rows[name] = [sum(map(len,r[name].values())) for r in (ref,test)]
        rows[name+"_diff"] = sum(ref[name].get(t)!=test[name].get(t) for t in ref["mac"])
    return rows


def verify(path, ref, test):
    """No tolerance for unrelated drift, even on frames without commands."""
    assert test["mac"] == ref["mac"], path
    expected = ref["commands"].copy()
    pressure = path.name == "w00_p11488_e1.trace"
    if pressure:
        # M1128. The priority ATK used to hide a legal RET at suppression .67.
        assert expected[1285:1287] == ["ATK|50009|50044|-0.2|41.6;", "RET|50009;"]
        expected[1285:1287] = ["RET|50009;", ""]
    assert test["commands"] == expected, path
    for number,t in enumerate(ref["mac"],1):
        a,b = (r["mic"].get(t,[]) for r in (ref,test))
        p,q = (r["pt"].get(t,[]) for r in (ref,test))
        if pressure and number==1286:
            assert len(a)==len(b)==1 and a[0][:380]==b[0][:380]
            assert a[0][384:432]==b[0][384:432]
            assert [struct.unpack_from("<I",r,380)[0] for r in (a[0],b[0])] == [16,1040]
            assert [struct.unpack_from("<i",r,432)[0] for r in (a[0],b[0])] == [4,10]
        elif pressure and number==1287:
            assert len(a)==1 and not b and struct.unpack_from("<i",a[0])[0]==50009
        elif pressure and number==1315:
            # Next call for the same squad has one fewer recurrent update.
            assert len(a)==len(b)==len(p)==len(q)==1
            assert a[0][:196]==b[0][:196] and a[0][372:436]==b[0][372:436]
            assert p[0][176:-4]==q[0][176:-4]
            continue
        else:
            assert a==b, (path,number,"mic")
        assert p==q, (path,number,"pt")


def run(variant="tactical_v2", exe=None):
    release = ROOT/"hook/build"/variant/"Release"
    for side,pattern in CASES:
        files = sorted(ROOT.glob(pattern))
        if not files:
            raise FileNotFoundError(pattern)
        for path in files:
            frames, _ = observations(path)
            ref = replay(release/"p4_reference.exe",side,frames,True)
            test = replay(exe or release/"ttc2_test.exe",side,list(map(extend,frames)))
            if exe is None:
                verify(path,ref,test)
            yield dict(side=side,trace=str(path.relative_to(ROOT)),**compare(ref,test))


if __name__ == "__main__":
    print(json.dumps(list(run()),indent=2))
