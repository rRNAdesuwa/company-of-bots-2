"""Private worker copies from existing, validated battle instances, never retail files."""
import hashlib
import json
import os
from pathlib import Path
import shutil

from promoter_coh2.settings import GYM, SEED, config

ARCHIVES = SEED / "engine/CoH2/Archives"
LOCAL_ITEMS_DIR = Path.home() / "Documents/My Games/Company of Heroes 2"


def write_display(user):
    """Render a private graphics profile from numeric display defaults."""
    spec = config("display")
    rows = ["configuration = {"]
    for key, (index, value, kind) in spec["settings"].items():
        if not key.isidentifier() or not all(isinstance(x, (int, float)) for x in (index, value, kind)):
            raise ValueError("Invalid graphics setting")
        rows.append(f'  [{index}] = {{ setting = "{key}", value = {value}, valueType = {kind}, }},')
    rows.extend(["}", f'version = {int(spec["version"])}', ""])
    (user / "configuration_system.lua").write_text("\n".join(rows), encoding="utf8")


def _seed(human):
    if not human:
        raise ValueError("V2 requires a private two-slot seed")
    return SEED


def local_items(seed_user):
    """Locate the active user's existing offline file without changing any account."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam\ActiveProcess") as key:
            active = winreg.QueryValueEx(key, "ActiveUser")[0] & 0xFFFFFFFF
    except OSError as exc:
        raise RuntimeError("Cannot read the active Steam user. Check Steam sign-in.") from exc
    if not active:
        raise RuntimeError("No active Steam user. Check Steam sign-in.")
    name = f"{76561197960265728 + active}item-coh2-coh2.dat"
    source = Path(os.environ.get("COH2_LOCAL_ITEMS_DIR") or LOCAL_ITEMS_DIR)
    for folder in (seed_user, source):
        path = folder / name
        if path.is_file() and path.stat().st_size > 0:
            return path
    raise RuntimeError(
        "Missing offline items for the active Steam user. Set COH2_LOCAL_ITEMS_DIR "
        "to the local CoH2 user directory containing this account's existing file."
    )


def stage_local_items(user, seed_user=None):
    source = local_items(user if seed_user is None else seed_user)
    target = user / source.name
    if source != target:
        shutil.copy2(source, target)


def _checked_root(root):
    root = root.resolve()
    if not root.is_relative_to(GYM) or root.name != f"stage_{os.getpid()}":
        raise ValueError(f"Invalid worker directory {root}")
    return root


def clean_private(root):
    root = _checked_root(root)
    link = root / "engine" / "CoH2" / "Archives"
    if link.is_junction():
        link.rmdir()
    shutil.rmtree(root)


def select_duel_faction(root, faction):
    """Change only the offline worker's own copy. The source profile is immutable."""
    import re
    root = _checked_root(root)
    ini = root / "user" / "local.ini"
    if (faction not in ("soviet", "german") or ini.resolve() != ini or
            not ini.is_file() or ini.stat().st_nlink != 1):
        raise ValueError("Expected a private local.ini")
    old = ini.read_bytes()
    data, count = re.subn(rb"(?m)^latest_race=[^\r\n]*", b"latest_race=" + faction.encode("ascii"), old)
    if count != 1:
        raise ValueError("Expected one latest_race in local.ini")
    if data != old:
        ini.write_bytes(data)


def stage_private(root, scar, human):
    root = _checked_root(root)
    root.mkdir(exist_ok=False)
    seed = _seed(human)
    info = json.loads((seed / "manifest.json").read_text(encoding="utf-8"))
    if info["human_vs_ai"] != human or info["engine_threads"] != 2:
        raise ValueError("Unexpected seed roster or engine threads")
    engine = root / "engine"
    user = root / "user"
    user.mkdir()
    def skip(directory, files):
        return set(files).intersection({"Archives", "promoter_capability_runtime"})
    shutil.copytree(seed / "engine", engine, ignore=skip)
    archives = engine / "CoH2" / "Archives"
    import _winapi
    local = Path(os.environ["COH2_GYM_ARCHIVES"]).resolve()
    if local != ARCHIVES.resolve() or not (local / "Data.sga").is_file():
        raise ValueError("Expected the authorized private archive pool")
    _winapi.CreateJunction(str(local), str(archives))
    for name in ("live.dat", "configuration_user.lua", "local.ini"):
        for p in (seed / "user").glob(name):
            shutil.copy2(p, user / p.name)
    stage_local_items(user, seed / "user")
    write_display(user)
    policy = json.loads((seed / "authorization.json").read_text(encoding="utf-8"))
    policy.update(game_executable=str(engine / "Coh2Battle.exe"), steam_api=str(engine / "steam_api64.dll"))
    auth = root / "authorization.json"
    auth.write_text(json.dumps(policy), encoding="utf-8")
    dest = root / "battle_observer.scar"
    dest.write_text(scar.read_text(encoding="utf-8").replace(
        "@COH2_ENGINE@/", engine.as_posix() + "/"), encoding="utf-8")
    info.update(engine=str(engine), user_data=str(user), scar=str(dest), authorization=str(auth),
                scar_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    return info
