"""Full project regression. All child game and speech dispatches are forbidden."""
import os
from pathlib import Path
import sys
import tempfile
from policy import ROOT,BUILD


def guard(event,args):
    if event in ('subprocess.Popen','os.system','os.spawn','os.startfile'):
        if event=='subprocess.Popen' and args[1]=='git show c4d8747:coh2_native_gym/worker_loop.py':
            return  # read the historical Git blob, never execute that file
        cmd=str(args[:2]).lower()
        if any(k in cmd for k in ('coh2battle.exe','reliccoh2.exe','read_reply.py',
                   'worker_loop.py','p5_worker.py','p6_worker.py','--live','--dispatch')):
            raise PermissionError('offline tests only')


if __name__=='__main__':
    sys.addaudithook(guard)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.chdir(ROOT)
    sys.path[:0]=[str(BUILD/'python'),str(ROOT),str(ROOT/'hook/build/p5/pytest_deps')]
    import pytest
    tests=sorted(f.name for f in ROOT.glob('test_*.py'))
    versioned=sys.argv[1:]==['--versioned']
    if versioned:
        # The historical pin is immutable. Run that entire suite in
        # its exact archived environment. No xfails or assertion changes.
        import historical_p6
        code=historical_p6.main()
        if code:
            raise SystemExit(code)
        tests.remove('test_p6.py')
    tests+=['commander_audit','hook/unified_1v1',
            '../coh2_multimodal_jepa/test_duplex.py','../coh2_multimodal_jepa/test_multimodal.py',
            '../coh2_multimodal_jepa/test_stream.py']
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--basetemp',str(Path(tmp)/'test'),
                                      *(tests if versioned else sys.argv[1:] or tests)]))
