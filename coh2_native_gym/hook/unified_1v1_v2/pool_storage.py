"""Owned scratch only. Never follow an Archives junction during recovery."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import psutil

from policy import BUILD, require

PREFIX = '.gym_pool_p5_u1_'


def checked(path):
    require(path.parent==BUILD==BUILD.resolve() and path.resolve()==path and
            not path.is_symlink() and not path.is_junction() and
            re.fullmatch(re.escape(PREFIX)+r'[a-z0-9_]+',path.name), 'unsafe private pool')
    return path


def job_path(out):
    checked(out.parent)
    require(out.resolve()==out and re.fullmatch(r'\w+_[0-2]',out.name),'unsafe private dispatch')
    key = hashlib.sha256(str(out).lower().encode()).hexdigest()[:16]
    return checked(BUILD/(PREFIX+key))


def make_job(out):
    job = job_path(out)
    require(not job.exists(),'private job collision')
    # Publish the cleanup receipt *before* creating the directory. There
    # is no untracked stage, even if the worker dies during initialization.
    tmp = out/'scratch.partial'
    tmp.write_text(json.dumps(dict(job=str(job))),'utf8')
    tmp.replace(out/'scratch.json')
    job.mkdir()
    return job


def remove_pool(path):
    checked(path)
    for attempt in range(7):
        try:
            if not path.exists():
                return
            checked(path)
            # Check all ancestors before detaching either known junction.
            for link in [path/'Archives', *path.glob('stage_*/engine/CoH2/Archives')]:
                require(link.parent.resolve()==link.parent,'unsafe junction parent')
                if link.is_junction():
                    link.rmdir()
            # Python 3.12 rmtree does not descend into directory junctions.
            shutil.rmtree(checked(path))
            return
        except OSError:
            if attempt==6:
                raise
            time.sleep(.1*2**attempt)


def clean_orphan(out):
    receipt = out/'scratch.json'
    if receipt.is_file():
        job = job_path(out)
        require(json.loads(receipt.read_text('utf8'))['job']==str(job),'unsafe private scratch')
        remove_pool(job)


def cleanup(work):
    checked(work)
    for f in work.glob('*/scratch.json'):
        clean_orphan(f.parent)
    remove_pool(work)


def active(work):
    # A killed supervisor can leave independent dispatchers finishing a
    # group. They own the private desktops until they exit.
    for p in psutil.process_iter(['name','cmdline']):
        if (p.info['name'] or '').lower() in ('coh2battle.exe','reliccoh2.exe'):
            return True
        args = p.info['cmdline'] or []
        if '--dispatch' in args and any(work.name in a for a in args):
            return True
    return False


def recover_stale():
    # Called under run.exclusive(). Only this version's marked scratch is
    # recoverable. Leave unknown or active directories untouched.
    for f in BUILD.glob(PREFIX+'*/owner.json'):
        work = checked(f.parent)
        owner = json.loads(f.read_text('utf8'))
        require(owner['path']==str(work),'unsafe pool owner')
        require(not psutil.pid_exists(owner['pid']) and not active(work),'private pool still active')
        cleanup(work)


@contextmanager
def scratch():
    work = checked(Path(tempfile.mkdtemp(prefix=PREFIX,dir=BUILD)))
    watcher = None
    try:
        (work/'owner.json').write_text(json.dumps(dict(path=str(work),pid=os.getpid())),'utf8')
        # EOF also arrives on hard process termination, when Python cannot
        # run finally. No wildcard cleanup, user desktop or game termination.
        watcher = subprocess.Popen([sys.executable,'-B',__file__,'--watch',str(work)],
                                   stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
        yield work
    finally:
        try:
            cleanup(work)
        finally:
            if watcher is not None:
                watcher.stdin.close()
                require(watcher.wait(timeout=15)==0,'private scratch watcher failed')


if __name__=='__main__':
    require(len(sys.argv)==3 and sys.argv[1]=='--watch','private watcher')
    pool = checked(Path(sys.argv[2]))
    sys.stdin.buffer.read()
    if pool.exists():
        owner = json.loads((pool/'owner.json').read_text('utf8'))
        # Windows can close the pipe just before retiring the process ID.
        for _ in range(50):
            if not psutil.pid_exists(owner['pid']):
                break
            time.sleep(.1)
        require(owner['path']==str(pool) and not psutil.pid_exists(owner['pid']),'active owner')
        for _ in range(900):
            if not pool.exists() or not active(pool):
                break
            time.sleep(1)
        if pool.exists() and not active(pool):
            cleanup(pool)
