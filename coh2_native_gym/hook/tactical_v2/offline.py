"""Run just the requested offline suites with a guard against accidental dispatch."""
from pathlib import Path
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def guard(event, args):
    if event in ("subprocess.Popen","os.system","os.spawn","os.startfile"):
        command = str(args[:2]).lower()
        if any(s in command for s in ("coh2battle.exe","reliccoh2.exe","worker_loop.py",
                                      "read_reply.py","p5_worker.py","p6_worker.py","--live")):
            raise PermissionError("Non-offline test command refused")


if __name__ == "__main__":
    sys.addaudithook(guard)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT),str(ROOT/"hook/build/p5/pytest_deps")]
    import pytest
    legacy = sorted(p.name for p in ROOT.glob("test_*.py")
                    if p.name not in ("test_p5.py","test_p6.py","test_tactical_v2.py"))
    legacy += ["commander_audit","../coh2_multimodal_jepa/test_duplex.py",
               "../coh2_multimodal_jepa/test_multimodal.py","../coh2_multimodal_jepa/test_stream.py"]
    suites = {"legacy":legacy,"p5":["test_p5.py"],"v2":["test_tactical_v2.py"]}
    tests = [t for k in (sys.argv[1:] or suites) for t in suites[k]]
    with tempfile.TemporaryDirectory(dir=ROOT/"hook/build/tactical_v2") as folder:
        raise SystemExit(pytest.main(["-q","-p","no:cacheprovider","--basetemp",str(Path(folder)/"tmp"),*tests]))
