"""Closed-loop synthetic gradient stress test. Outcomes alternate by design."""
import sys
import json
import tempfile
from pathlib import Path
from policy import ROOT, BUILD, HOSTS, sha
sys.path[:0]=[str(BUILD/'python'),str(ROOT),str(ROOT/'hook/build/p5/pytest_deps')]
from test_pipeline import synthetic_episode
from run import initialize, policy, optimize
from u_roster import OPPONENTS
from offline import guard


def run(host,count):
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        root=Path(temp)
        initialize(root/'initial')
        source=policy(root,'initial',host)
        parent=source
        for step in range(count):
            rows=[]
            dest=root/f'r{step}'
            dest.mkdir()
            for j in range(10):
                seed=50+step*10+j
                opp=OPPONENTS[host][0 if j<7 else 1+j%(len(OPPONENTS[host])-1)]
                f,r=synthetic_episode(dest/f'fixture{seed}',host,opp,seed,parent,j%2==0)
                f.rename(root/(r['key']+'.traj'))
                rows.append(r)
            audit=optimize(parent,source,dest,rows,root)
            if audit['epochs']:
                parent=policy(root,dest.name,host)
            assert not list(root.rglob('*.traj'))
            print(json.dumps(dict(host=host,step=step,source=sha(source),**audit)),flush=True)


if __name__=='__main__':
    sys.addaudithook(guard)
    for h in HOSTS:
        run(h,int(sys.argv[1]) if len(sys.argv)>1 else 10)
