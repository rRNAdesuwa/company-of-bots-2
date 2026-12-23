"""Reproduce the historical P6 tests in a separate temporary checkout.
Never substituted for the full, unmodified current-tree regression.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from policy import ROOT, BUILD, sha, require
sys.path.insert(0,str(ROOT))
import p6_convert as cv


def main():
    report=cv.protection_report()
    (BUILD/'p6_current.json').write_text(json.dumps(report,indent=2),'utf8')
    manifest=ROOT/'multi_faction_team_audit/protected.json'
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        prefix=Path(tmp)
        copy=prefix/ROOT.name
        for rel,meta in json.loads(manifest.read_bytes()).items():
            original=ROOT.parent/rel
            dst=prefix/rel
            require(dst.resolve().is_relative_to(prefix),'snapshot path')
            dst.parent.mkdir(exist_ok=True,parents=True)
            if rel in report['differences']:
                raw=subprocess.check_output(['git','show','c4d8747:'+Path(rel).as_posix()],cwd=ROOT)
                if dst.name=='smoke_gym.py':
                    raw=raw.replace(b'\n',b'\r\n')
                dst.write_bytes(raw)
                require(sha(dst)==meta['sha256'],'missing authentic historical bytes')
                os.utime(dst,ns=(meta['mtime_ns'],meta['mtime_ns']))
            else:
                shutil.copy2(original,dst)
            require(sha(dst)==meta['sha256'] and dst.stat().st_mtime_ns==meta['mtime_ns'],'snapshot metadata')
        resources=[manifest,ROOT/'test_p6.py',*ROOT.glob('p6_*.py'),
                   ROOT/'hook/build/p5/bin/Release/coh2_fastsim_bridge.dll',
                   ROOT/'hook/build/p6/bin/Release/coh2_fastsim_bridge.dll']
        import p6_ppo
        resources.extend([p6_ppo.UPDATE,*cv.BUILD.glob('Release/*.exe'),*cv.BUILD.glob('Release/*.dll')])
        resources.extend([ROOT/'p5_roster.py', ROOT/'isolated_stage.py', ROOT/'hook/p6/catalog.csv',
                          *(ROOT/'hook/p6').glob('*.scar')])
        for host in cv.HOSTS:
            model=cv.source(host).model
            resources.extend([model,model.with_name('state.opt'),model.with_name('manifest.json'),
                              model.parents[2]/'accepted.json'])
        for src in resources:
            dst=copy/src.relative_to(ROOT)
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():
                shutil.copy2(src,dst)
        py=os.pathsep.join(map(str,[copy,ROOT,ROOT/'hook/build/p5/pytest_deps',ROOT.parent/'coh2_ai_lab/src']))
        result=subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',
            '--basetemp',str(prefix/'pytest'),'test_p6.py'],
            env=dict(os.environ,PYTHONPATH=py,COH2_GYM_EXT_SCAR=str(copy/'rl_gym_ext.scar')),
            cwd=copy,capture_output=True,text=True)
        (BUILD/'p6_historical.log').write_text(result.stdout+result.stderr,'utf8')
        print(result.stdout,result.stderr)
        return result.returncode


if __name__=='__main__':
    sys.exit(main())
