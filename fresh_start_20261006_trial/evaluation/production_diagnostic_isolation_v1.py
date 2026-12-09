"""Source-only isolation contract for an OWN cost diagnostic instance.
No staging, game launch, channel traffic, or process controls occur on import.
The contract proves path separation, not native cost or production semantics.
"""
from pathlib import Path
import re
import stat

DATA = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial")
DIAGNOSTICS = DATA / "diagnostics" / "production_cost_native_v1"

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def reject_reparse_ancestors(path):
    """Existing ancestors must be ordinary directories, not link redirects."""
    for ancestor in (path, *path.parents):
        if ancestor.exists() or ancestor.is_symlink():
            info = ancestor.lstat()
            require(not stat.S_ISLNK(info.st_mode) and
                    not (getattr(info, "st_file_attributes", 0) & 0x400),
                    "diagnostic path has reparse/symlink ancestor")

def diagnostic_paths(identifier, output, *, data=DATA):
    require(type(identifier) is str and re.fullmatch(r"[0-9a-f]{32}", identifier),
            "fresh diagnostic UUID required")
    data = Path(data).absolute()
    root = data / "diagnostics" / "production_cost_native_v1" / identifier
    run = root / "run"
    instance = root / "instance"
    require(Path(output).absolute() == run, "diagnostic output outside exact UUID run")
    reject_reparse_ancestors(root)
    require(root.resolve() == root.absolute(), "diagnostic root redirected")
    canonical = data / "instances"
    require(not root.is_relative_to(canonical) and not canonical.is_relative_to(root),
            "canonical training instance overlap")
    require(not instance.exists() and not instance.is_symlink(),
            "diagnostic instance cannot be reused")
    if run.exists():
        require(run.is_dir() and not any(run.iterdir()), "diagnostic output not fresh")
    return dict(root=root, run=run, instance=instance,
                engine=instance/"engine", user=instance/"user",
                command=instance/"engine/promoter_capability_runtime/command.txt",
                ack=instance/"user/__promoter_capability_ack.txt")

def verify_staged_paths(paths, configuration):
    """Reject default/global ACK paths and canonical collector channels."""
    engine = paths["engine"].resolve()
    user = paths["user"].resolve()
    require(Path(configuration.user_data_root).resolve() == user,
            "private diagnostic userdir mismatch")
    require(Path(configuration.policy_path).resolve() == (paths["instance"]/"authorization.json").resolve(),
            "diagnostic authorization path mismatch")
    require(Path(configuration.session_scar_path).resolve() == (paths["instance"]/"battle_observer.scar").resolve(),
            "diagnostic SCAR path mismatch")
    require(paths["command"].resolve().is_relative_to(engine) and
            paths["ack"].resolve().is_relative_to(user), "isolated channel paths differ")
    for path in (engine, user, paths["command"].parent, paths["ack"].parent):
        reject_reparse_ancestors(path)
    return dict(command=str(paths["command"]), ack=str(paths["ack"]),
                required_registered_native_PID_create_time=True,
                default_global_ack_forbidden=True, canonical_service_lock_used=False,
                diagnostic_only=True, training_eligible=False,
                production_availability_proven=False)

