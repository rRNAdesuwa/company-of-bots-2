"""Certify observed outcomes only. No engine launch and no inference in this reader."""
from collections import defaultdict
import json
from p2_p3_metrics import ROOT, evidence, fields, require


def read(run,side,mode="field"):
    folder=ROOT/run/f"{side}_0_{mode}"
    r,log,path=evidence(folder)
    require(f"PROBE_DONE {side}" in log and "AI=false,false" in log and
            "GYM_STEP #" not in log and "GYM_TRAJ_COMMIT" not in log and r["arm"]==mode,folder)
    out=defaultdict(lambda: defaultdict(list))
    for i,line in enumerate(log.splitlines(),1):
        if "GYM_LUA: FC " not in line:
            continue
        kind=line.split("GYM_LUA: FC ")[1].split()[0]
        f=fields(line)
        out[int(f["i"])][kind].append(dict(f,line=i))
    return out,path.relative_to(ROOT).as_posix()


def funds(row):
    ledger=row["fund"]
    start,end=ledger[0],ledger[-1]
    require(start["tag"]=="pre" and end["tag"]=="post" and
            len({x["rate"] for x in ledger})==1,ledger)
    income=float(start["rate"])*(float(end["t"])-float(start["t"]))
    net=float(start["mu"])+income-float(end["mu"])
    require(abs(net-float(end["net"]))<0.00005,ledger)
    return dict(start=start["mu"],end=end["mu"],income=round(income,6),net=round(net,6),
                samples=[(f["t"],f["net"]) for f in ledger])


def products(row,name):
    def select(tag):
        return {r["id"]:r for r in row["world"] if r["tag"]==tag and r["bp"]==name}
    a,b=select("persist"),select("post")
    require(all(any(r["tag"]==tag for r in row["scan"]) for tag in ("pre","persist","post")),name)
    require(not select("pre") and set(a)==set(b),name)
    for identity,obj in b.items():
        require(float(obj["t"])-float(a[identity]["t"])>=8 and
                all(a[identity][k]==obj[k] for k in ("x","z","hx","hz","owner")),obj)
    return b


def cover(row,idle,old,new,n):
    req=row["request"][0]
    require(req["ok"]=="true" and idle["request"][0]["why"]=="matched_idle" and
            row["same_tick"][0]["why"]=="pending",req)
    def balances(case):
        return [tuple(x[k] for k in ("t","mu","rate","mp","fuel")) for x in case["fund"]]
    require(balances(row)==balances(idle),req)
    before={e["id"]:e for e in row["entity"] if e["bp"]==old}
    built=products(row,new)
    require(len(before)==len(built)==n and not products(idle,new),req)
    pairs=[]
    for identity,e in before.items():
        require(any(r["id"]==identity for r in row["gone"]) and e["owner"]==req["owner"]
                and float(e["prog"])>0.5 and identity not in built,e)
        matches=[f for f in built.values() if all(e[k]==f[k] for k in ("x","z","hx","hz"))]
        require(len(matches)==1 and matches[0]["owner"]=="-1" and float(matches[0]["prog"])==1,e)
        pairs.append([identity,matches[0]["id"]])
    def readings(case,tag):
        return [(r["dir"],r["x"],r["z"],int(r["level"])) for r in case["cover"] if r["tag"]==tag]
    pre,post=readings(row,"pre"),readings(row,"post")
    require(len(pre)==len(post)==4 and pre==readings(idle,"pre")==readings(idle,"post")
            and all(x[:3]==y[:3] for x,y in zip(pre,post))
            and any(x[-1]<2 and y[-1]==2 for x,y in zip(pre,post)),post)
    return dict(replaced=pairs,objects=built,pre=pre,post=post,net_against_idle=0,balances=balances(row))


def main():
    result={}
    for side,old,new,count in (
        ("soviet","sand_bag_soviet__construction__mp","sand_bag_soviet_mp",1),
        ("german","german_sandbag_fence__construction__","german_sandbag_fence",2)):
        rows,path=read("f07",side)
        idle,control=read("f07",side,"idle")
        for i,row in rows.items():
            if i:
                kind=row["request"][0]["kind"]
                expected={"bag":"ready","fence":"ready","demo":"native_ability_only"}.get(kind,"unverified_cost")
                require(row["gate"][0]["why"]==expected,kind)
        rejected=rows[0]["reject"]
        require(all(x["ok"]=="false" and x["expect"]==x["why"] for x in rejected),rejected)
        require({"ammo","site"}.issubset(x["why"] for x in rejected),rejected)
        mine="soviet_mine_mp" if side=="soviet" else "teller_mine_mp"
        actual=products(rows[2],mine)
        history=[x for x in rows[2]["entity"] if x["bp"]==mine]
        require(history and {x["id"] for x in history}==set(actual)
                and float(history[0]["prog"])==0 and float(history[-1]["prog"])==1
                and all(x["owner"]==rows[2]["request"][0]["owner"] for x in history),mine)
        cancel=rows[5 if side=="soviet" else 9]
        price=30 if side=="soviet" else 50
        require(len(actual)==1 and float(next(iter(actual.values()))["prog"])==1
                and rows[2]["gate"][0]["why"]=="unverified_cost",mine)
        require(len(cancel["cancel"])==1 and any(e["id"]==cancel["cancel"][0]["id"]
                for e in cancel["gone"]) and abs(funds(cancel)["net"]+price)<.01,cancel)
        require(abs(funds(rows[2])["net"])<.01,rows[2])
        data=dict(log=path,control=control,rejected=rejected,gates=[r["gate"][0] for i,r in rows.items() if i],
                  cover=cover(rows[1],idle[1],old,new,count),
                  mine=dict(objects=actual,history=history,ledger=funds(rows[2]),cancel=funds(cancel),accepted=False))
        if side=="soviet":
            require(any(x["why"]=="builder" for x in rejected),rejected)
            demo=products(rows[3],"demo_charge_mp")
            refund=rows[4]
            require(len(demo)==1 and abs(funds(rows[3])["net"]-65)<.01 and
                    rows[3]["same_tick"][0]["why"]=="pending",demo)
            require(refund["request"][0]["ok"]=="true" and len(refund["cancel"])==1 and
                    any(abs(float(x["net"])-65)<.01 for x in refund["fund"])
                    and abs(funds(refund)["net"])<.01 and
                    not any(x["bp"]=="demo_charge_mp" for x in refund["world"]+refund["entity"]),refund)
            data["demo"]=dict(objects=demo,ledger=funds(rows[3]),cancel=funds(refund),native_ability=True,
                              request=rows[3]["request"][0],replacement_observed=False)
        result[side]=data
    tests=[]
    for run in ("f01","f02","f03","f04","f05","f07"):
        rows,path=read(run,"german")
        for i,row in rows.items():
            if not row["request"] or row["request"][0]["kind"]!="field":
                continue
            request=row["request"][0]
            objects=[r for r in row["world"]+row["entity"] if r["bp"].startswith("mine_field")]
            require(request["ok"]=="true" and not objects and abs(funds(row)["net"])<.01,request)
            tests.append(dict(log=path,request=request,net=funds(row)["net"],objects=objects))
    require(len(tests)==29,"incomplete construction probe")
    result["field"]=dict(trials=tests,accepted=False,minimum=None)
    (ROOT/"field.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print("cover and ability checks passed; both single mines and field quarantined",len(tests))


if __name__=="__main__":
    main()
