"""Private worker copies from existing, validated battle instances, never retail files."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from contextlib import contextmanager

GYM = Path(__file__).resolve().parent
POOL = Path(r"F:\Programs\Promoter_Game_training\coh2training\native_gym_workers")
ARCHIVES = POOL / "sov_d2_fix_1215_w00" / "engine" / "CoH2" / "Archives"
LOCAL_ITEMS_DIR = (POOL.parent / "fresh_start_20261006_trial" / "human_input_v68" /
                   "diagnostics" / "ai_owner_pilot_v84_catalog_missing" / "physical_instance" / "user")


def _seed(human):
    return POOL / ("sov_d2_fix_1215_w00" if human else "gym_w92")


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


@contextmanager
def private_archive_pool(*, human=None, preserve_on_error=False):
    """Share the existing staged archives without copying them to the gym."""
    if not (ARCHIVES / "Data.sga").is_file():
        raise FileNotFoundError(f"No staged archive pool at {ARCHIVES}")
    if human is not None:
        # Fail once, before allocating a pool or starting eight workers.
        seed_user = _seed(human) / "user"
        items = local_items(seed_user)
        location = "seed" if items.parent == seed_user else "local"
        print(f"[STAGING] active_user_items={location} bytes={items.stat().st_size}", flush=True)
    scratch = Path(tempfile.mkdtemp(prefix=".gym_pool_", dir=GYM)).resolve()
    if scratch.parent != GYM or not scratch.name.startswith(".gym_pool_"):
        raise ValueError(f"Unexpected staging directory: {scratch}")
    old = os.environ.get("COH2_GYM_ARCHIVES")
    preserve = False
    try:
        import _winapi
        archives = scratch / "Archives"
        _winapi.CreateJunction(str(ARCHIVES), str(archives))
        os.environ["COH2_GYM_ARCHIVES"] = str(archives)
        try:
            yield
        except BaseException:
            preserve = preserve_on_error
            raise
    finally:
        if old is None:
            os.environ.pop("COH2_GYM_ARCHIVES", None)
        else:
            os.environ["COH2_GYM_ARCHIVES"] = old
        # rmdir on a Windows junction removes only the link. shutil.rmtree
        # also skips junction contents on supported versions of Python.
        if archives.is_junction():
            archives.rmdir()
        if preserve:
            print(f"[STAGING] retained after error: {scratch}", flush=True)
        else:
            shutil.rmtree(scratch)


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
        raise ValueError("Expected the staged F: archive pool")
    _winapi.CreateJunction(str(local), str(archives))
    for name in ("live.dat", "configuration_user.lua", "local.ini"):
        for p in (seed / "user").glob(name):
            shutil.copy2(p, user / p.name)
    stage_local_items(user, seed / "user")
    shutil.copy2(GYM / "template_configuration_system.lua", user / "configuration_system.lua")
    policy = json.loads((seed / "authorization.json").read_text(encoding="utf-8"))
    policy.update(game_executable=str(engine / "Coh2Battle.exe"), steam_api=str(engine / "steam_api64.dll"))
    auth = root / "authorization.json"
    auth.write_text(json.dumps(policy), encoding="utf-8")
    dest = root / "battle_observer.scar"
    dest.write_text(scar.read_text(encoding="utf-8").replace(
        "E:/work/Programming/Promoter_Game_training/game/", engine.as_posix() + "/"), encoding="utf-8")
    info.update(engine=str(engine), user_data=str(user), scar=str(dest), authorization=str(auth),
                scar_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    return info
