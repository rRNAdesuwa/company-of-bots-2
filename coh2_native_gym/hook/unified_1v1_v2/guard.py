"""Protect the deployed runtime and inputs throughout one training invocation."""
from pathlib import Path
from policy import ROOT, BUILD, DLL, PPO, sha, require

_baseline = None


def inventory():
    files = {DLL, PPO, DLL.with_suffix(".sha256")}
    for folder in (ROOT, ROOT/"promoter_coh2", ROOT/"config", ROOT/"hook/commander_mod",
                   ROOT/"hook/p5", ROOT/"hook/tactical_v2", Path(__file__).parent, BUILD/"python"):
        files.update(p for p in folder.iterdir() if p.suffix in (".py", ".scar", ".lua", ".csv", ".json", ".sga"))
    root = ROOT.parent
    manifest = root / "MANIFEST.sha256"
    if manifest.is_file():
        for row in manifest.read_text("utf8").splitlines():
            digest, name = row.split("  ", 1)
            path = root / name
            require(path.resolve() == path and path.is_relative_to(root), "unsafe manifest entry")
            require(sha(path) == digest, "release mismatch " + name)
            files.add(path)
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(files)}


def verify(snapshot=None):
    global _baseline
    current = inventory()
    if _baseline is None:
        _baseline = current
    expected = _baseline if snapshot is None else snapshot
    diff = sorted(k for k in expected.keys() | current.keys() if expected.get(k) != current.get(k))
    require(not diff, "runtime changed: " + str(diff))
    return {"files": len(current), "changed": diff}, current
