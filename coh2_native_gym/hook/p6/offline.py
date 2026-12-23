"""Run the gym's offline tests only. Deny accidental dispatch from test code."""
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'hook/build/p5/pytest_deps')]
os.chdir(ROOT)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def guard(event, args):
    if event in ('subprocess.Popen', 'os.system', 'os.startfile', 'os.spawn'):
        command = str(args[:2]).lower()
        if any(name in command for name in ('coh2battle.exe', 'reliccoh2.exe', 'p6_worker.py', 'p5_worker.py')):
            raise PermissionError('game launch denied in offline tests')


if __name__ == '__main__':
    sys.addaudithook(guard)
    import pytest
    with tempfile.TemporaryDirectory(dir=ROOT/'hook/build/p6') as work:
        args = sys.argv[1:] or sorted(file.name for file in ROOT.glob('test_*.py'))
        raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider',
                                      '--basetemp', str(Path(work)/'cases'), *args]))
