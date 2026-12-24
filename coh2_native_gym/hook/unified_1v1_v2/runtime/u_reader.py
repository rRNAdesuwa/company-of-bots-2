"""Strict V4 ingestion, outer policy checks and a fenced native PPO step."""
import struct

import numpy as np

from u_roster import HOSTS, MAPS, hashed, need, validate
from u_worker import TEMPS

GROUPS=('mac','mic','pt','gate','shared','unused')
HEADER=struct.Struct('<4i3f13i3f4i5f')


def _check_metadata(h,r):
    d=r['roster']
    tag=f'V4 metadata/command {d["episode_id"]} map={d["map_id"]}'
    need(r['winner'] in (0,1),f'{tag} observer winner={r["winner"]} expected=0 or 1')
    for name,actual,expected in (
        ('magic',h[0],0x32544a55),('faction',h[1],HOSTS.index(d['host'])),('diff',h[2],3),
        ('winner',h[3],1 if r['winner']==0 else -1),('vp',h[4:6],tuple(r['vp'])),
        ('map_idx',h[23],MAPS.index(d['map_id'])),('worker_id',h[24],0),
        ('episode_id',h[25],1),('gen',h[26],r['gen'])):
        need(actual==expected,f'{tag} {name}={actual} expected={expected}')
    need(all(0<=x<=500 for x in h[4:6]),f'{tag} vp={h[4:6]} outside [0,500]')
    need(h[6]>0,f'{tag} game_sec={h[6]} expected >0')
    if h[18]<=0 or h[19]<0:
        checked='' if d['legacy'] else f' P5_END.checked={r.get("P5_END",{}).get("checked")}'
        raise ValueError(f'{tag} cmd_ok={h[18]} cmd_fail={h[19]}{checked} expected cmd_ok>0 cmd_fail=0')
    for name,actual,expected in zip(GROUPS[:4],h[27:31],TEMPS,strict=True):
        need(abs(actual-expected)<=1e-6,f'{tag} temp_{name}={actual} expected={expected}')
    # VP and temperatures are already bounded. Name the remaining float fields.
    bad=np.flatnonzero(~np.isfinite(h))
    if bad.size:
        i=bad[0]
        fields={6:'game_sec',20:'t3_sec',21:'t4_sec',22:'fuel_earned',31:'total_reward'}
        field=fields.get(i,f'header[{i}]')
        raise ValueError(f'{tag} {field}={h[i]} expected finite')


def v4(data,r):
    d=r['roster']
    validate(d)
    need(r['passed'] and r['clean'] and r['exited'] and r['isolated'] and r['auth']>=3
         and r['blocker'] and not r['rec'] and hashed(data)==r['traj_sha'],'episode evidence')
    h=HEADER.unpack_from(data)
    _check_metadata(h,r)
    m,i,p=h[7:10]
    need(0<m<=20000 and 0<=i<=100000 and 0<=p<=40000 and len(data)==128+660*m+444*i+1556*p,
         'V4 bounds or tail')
    if not d['legacy']:
        wire,end=r['P5_WIRE'],r['P5_END']
        for name,actual,expected in (
            ('P5_WIRE.frames',wire['frames'],m),('P5_END.frames',end['frames'],m),
            ('P5_END.checked',end['checked'],h[18]+h[19]),('P5_WIRE.failed',wire['failed'],0),
            ('P5_END.ally_cmd_blocked',end['ally_cmd_blocked'],0),('units_seen',r['units_seen'],h[14])):
            need(actual==expected,f'wire/receipt disagreement {d["episode_id"]} {name}={actual} expected={expected}')
    def rows(offset,count,width,timecol):
        floats=np.frombuffer(data,'<f4',count*width,offset).reshape(count,width)
        ints=floats.view('<i4')
        t=floats[:,timecol]
        # Signed -1 index sentinels are NaN bit patterns, so check only actual float fields.
        need(np.isfinite(t).all() and (t>0).all() and (t<=h[6]+.15).all()
             and (np.diff(t)>=(.01 if timecol==117 else 0)).all(),'time order')
        return floats,ints
    a,b=rows(128,m,165,117)
    u,v=rows(128+660*m,i,111,94)
    q,w=rows(128+660*m+444*i,p,389,44)
    need(all(np.isfinite(z).all() for z in (a[:,:118],a[:,139:159],a[:,160],a[:,163:],
         u[:,1:95],u[:,96:108],u[:,109:],q[:,:45],q[:,46:386],q[:,387:])),'nonfinite V4')
    n,choice,mask,taken=b[:,118],b[:,159],b[:,161],b[:,162]
    need(((n>=0)&(n<=20)&(choice<n)&(choice>=np.where(n==0,-1,0))).all()
         and not ((mask&~7)|(taken&~mask)).any() and (a[:,116]>0).all(),'macro mask')
    legal=b[:,119:139][np.arange(20)<n[:,None]]
    need(((legal>=0)&(legal<19)).all(),'macro index')
    order,action=v[:,95],v[:,108]
    need(((v[:,0]>0)&(u[:,93]>0)&(order>0)&(order<4096)&(action>=0)&(action<12)).all()
         and ((order & (1<<action))!=0).all(),'micro mask')
    pn,pc=w[:,45],w[:,386]
    need(((pn>=1)&(pn<=20)&(pc>=0)&(pc<pn)).all(),'point index')
    counts=[int(np.count_nonzero(z)) for z in (n>1,order&(order-1),pn>1,mask)]
    return dict(bytes=len(data),frames=[m,i,p],decisions=counts,cmd_ok=h[18],cmd_fail=h[19],
                units=h[14],seconds=h[6],reward=h[31],delta=h[4]-h[5],win=h[3]==1)
