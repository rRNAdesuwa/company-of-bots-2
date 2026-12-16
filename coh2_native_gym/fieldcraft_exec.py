"""Opt-in field construction. Never installed by the champion SCAR generator."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def source(enabled=False):
    return (HERE/"fieldcraft_exec.scar").read_text("utf8") if enabled else ""


def make_probe(scar, *, idle=False):
    import smoke_gym
    base = scar.read_text("utf8")
    ext = smoke_gym.GYM_EXT_SCAR.read_text("utf8")
    if not base.endswith(ext) or "function Gym_Init(" in base[:-len(ext)]:
        raise ValueError("expected pristine two-seat script")
    base = base[:-len(ext)]
    key = 'local enabled = requested.controller == "computer"'
    if base.count(key)!=1:
        raise ValueError("unexpected AI initializer")
    base = base.replace(key,'local enabled = false')
    library = source(True)
    # Uncertified paths are confined to the standalone lab, with no network or policy.
    lab = library.replace("local calibration=false", "local calibration=true")
    lab = lab.replace("local function Fieldcraft_New(", "local function Fieldcraft_Lab(")
    mode = "local fieldControl=" + ("true" if idle else "false")
    scar.write_text(base+library+"\n"+lab+"\n"+mode+"\n"+(HERE/"fieldcraft_probe.scar").read_text("utf8"),encoding="utf8")
