"""UNRELEASED V23 spool: retain canonical player-view context and target bindings."""
"""Bounded resident storage for a complete episode; no decision/time limit.

SQLite is an exclusive private spool, not an eligible trajectory. Only a
finished ZIP/NPY archive plus the caller's qualified metadata can train.
"""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import zipfile

BLOCK_ROWS = 128


def specs(np, production_count):
    return [('render_semantic_context',np.float32,(192,)),('public_point_target',np.bool_,(192,)),
            ('features',np.float32,(192,24)),('blueprints',np.int64,(192,)),
            ('present',np.bool_,(192,)),('actor_types',np.int64,(192,)),
            ('scalar',np.float32,(16,)),('construction_actor',np.bool_,(192,)),
            ('reserved_actor',np.bool_,(192,)),('retreat_actor',np.bool_,(192,)),
            ('opcode_index',np.int64,()),('actor',np.int64,()),
            ('old_log_probability',np.float32,()),('value',np.float32,()),
            ('production_actor',np.bool_,(192,)),('production_support',np.bool_,(production_count,)),
            ('production_index',np.int64,()),('production_weights',np.float32,(production_count,))]


class EventTail:
    def __init__(self,path,limit=16*2**20):
        self.path=Path(path); self.stream=self.path.open('xb')
        self.items=deque(); self.bytes=0; self.limit=limit; self.total=0
        self.digest=hashlib.sha256(); self.closed=False
    def append(self,item):
        raw=(json.dumps(item,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
        if len(raw)>1024*1024: raise ValueError('single reward event exceeds storage contract')
        self.stream.write(raw); self.stream.flush(); self.digest.update(raw)
        self.total+=1; self.items.append((item,len(raw))); self.bytes+=len(raw)
        while self.bytes>self.limit:
            _,size=self.items.popleft(); self.bytes-=size
    def __len__(self): return len(self.items)
    def __iter__(self): return (item for item,size in self.items)
    def __reversed__(self): return (item for item,size in reversed(self.items))
    def finish(self):
        if not self.closed:
            self.stream.flush(); os.fsync(self.stream.fileno()); self.stream.close(); self.closed=True
        return dict(path=str(self.path),sha256=self.digest.hexdigest(),total_events=self.total,
                    retained_events=len(self.items),omitted_from_canonical_json=self.total-len(self.items),
                    earlier_event_coverage='UNKNOWN' if self.total>len(self.items) else 'COMPLETE')


class Store:
    def __init__(self,output,np,production_count):
        self.production_count=production_count
        self.np=np; self.path=Path(output)/'trajectory_spool.sqlite'
        with self.path.open('xb'): pass
        self.db=sqlite3.connect(self.path)
        self.db.execute('PRAGMA cache_size=-4096'); self.db.execute('PRAGMA journal_mode=DELETE')
        self.db.execute('PRAGMA synchronous=FULL'); self.db.execute('PRAGMA temp_store=FILE')
        self.db.execute('CREATE TABLE decisions(id INTEGER PRIMARY KEY, record BLOB NOT NULL, reward REAL NOT NULL, dt REAL NOT NULL, outcome TEXT NOT NULL)')
        self.dtype=np.dtype([(k,d,s) if s else (k,d) for k,d,s in specs(np,self.production_count)])
        self.count=0; self.closed=False
    def __len__(self): return self.count
    def add(self,copied,outcome):
        record=self.np.zeros(1,dtype=self.dtype)
        for key in self.dtype.names: record[key][0]=copied[key]
        self.db.execute('INSERT INTO decisions VALUES(?,?,?,?,?)',(self.count,record.tobytes(),0.,0.,json.dumps(outcome,allow_nan=False)))
        self.count+=1
        if self.count%16==0: self.db.commit()
    def credit(self,reward,dt):
        if self.count: self.db.execute('UPDATE decisions SET reward=reward+?,dt=dt+? WHERE id=?',(reward,dt,self.count-1))
    def outcome(self,index,name,fields):
        row=self.db.execute('SELECT outcome FROM decisions WHERE id=?',(index,)).fetchone()
        if row is None: raise ValueError('unknown decision outcome')
        item=json.loads(row[0]); item.update(outcome=name,**fields)
        self.db.execute('UPDATE decisions SET outcome=? WHERE id=?',(json.dumps(item,allow_nan=False),index))
    def outcome_tail(self):
        # Outcomes remain fully in the private spool; canonical JSON has an
        # explicit bounded tail, rather than cancelling a long game.
        items=[]; size=0
        for row in self.db.execute('SELECT outcome FROM decisions ORDER BY id DESC LIMIT 1024'):
            raw=row[0].encode(); size+=len(raw)
            if size>4*2**20: break
            items.append(json.loads(row[0]))
        return list(reversed(items))
    def write_npz(self,path,qualified,guard):
        np=self.np; self.db.commit(); contract={}
        keys=specs(np,self.production_count)+[('reward',np.float32,()),('dt',np.float32,()),('terminated',np.bool_,())]
        with Path(path).open('xb') as raw:
            with zipfile.ZipFile(raw,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
                for key,dtype,tail in keys:
                    shape=(self.count,*tail); dtype=np.dtype(dtype)
                    contract[key]=dict(shape=list(shape),dtype=str(dtype))
                    with archive.open(key+'.npy','w',force_zip64=True) as member:
                        np.lib.format.write_array_header_2_0(member,dict(descr=np.lib.format.dtype_to_descr(dtype),fortran_order=False,shape=shape))
                        for first in range(0,self.count,BLOCK_ROWS):
                            guard()
                            rows=self.db.execute('SELECT id,record,reward,dt FROM decisions WHERE id>=? AND id<? ORDER BY id',(first,min(first+BLOCK_ROWS,self.count))).fetchall()
                            if len(rows)!=min(BLOCK_ROWS,self.count-first): raise ValueError('spool row gap')
                            if key in self.dtype.names:
                                records=np.frombuffer(b''.join(row[1] for row in rows),dtype=self.dtype)
                                block=np.ascontiguousarray(records[key],dtype=dtype)
                            elif key=='terminated':
                                block=np.array([bool(qualified and row[0]==self.count-1) for row in rows],dtype=dtype)
                            else: block=np.array([row[2 if key=='reward' else 3] for row in rows],dtype=dtype)
                            if block.dtype.kind=='f' and not np.isfinite(block).all(): raise ValueError('trajectory f32 overflow')
                            member.write(block.tobytes(order='C'))
            raw.flush(); os.fsync(raw.fileno())
        return contract
    def close(self):
        if not self.closed:
            self.db.commit(); self.db.close(); self.closed=True
