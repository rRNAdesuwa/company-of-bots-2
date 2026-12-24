"""Reproducible local battle-only distribution derived from the owned retail PE.

Never edits retail files. Immutable asset archives may be hard-linked; all PE,
DLL, module, script and user files have private storage for each instance.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct

RETAIL_SHA256 = "568d7c64f90bb878b397f4bd7b655efa1a1a139e230c386f4c26ab378c0e8e32"
HTML_FAILURE_RVA = 0x806D7A
REVIEWED_PATCHES = (
    (HTML_FAILURE_RVA, "b802000000", "b801000000", "optional HTML surface failure is nonfatal"),
    (0x51CE47, "440f44f9", "448bf990", "use the engine's local advertisement type 2"),
    (0x5807E9, "458bf60f1f40008bd3488bce493bde730a4533c0e86e4ff9ffeb05e8875cf8ff",
     "909090908bd3488bce83fb03730d41b801000000e86e4ff9ffeb05e8875cf8ff",
     "create Standard AI in slots 1 and 2 and close other nonhuman slots before simulation"),
    (0x58080F, "72df", "72dc", "loop back to the relocated local roster setup"),
)
REMOVED_ARCHIVES = {"autotest", "spscenariosef", "spscenariosaa", "towscenarios",
                    "dlc1scenarios", "dlc2scenarios", "dlc3scenarios"}
COMPACT_GRAPHICS = {"width": 640, "height": 360, "window": 1, "verticalsync": 0,
                    "antialiasing": 0, "shadows": 0, "reflections": 0,
                    "postprocessing": 0, "ambocclquality": 0, "texturedetail": 2}


def compact_graphics(text):
    """Only display settings change; simulation/physics settings are preserved."""
    for key, value in COMPACT_GRAPHICS.items():
        pattern = r'(setting\s*=\s*"' + re.escape(key) + r'"\s*,\s*value\s*=\s*)\d+'
        text, count = re.subn(pattern, lambda match: match[1] + str(value), text)
        if count != 1:
            raise ValueError(f"graphics setting {key}: expected one field, found {count}")
    return text


def configure_private_graphics(user, original_user):
    config = user / "configuration_system.lua"
    if not config.exists():
        shutil.copy2(original_user / config.name, config)
    config.write_text(compact_graphics(config.read_text(encoding="utf-8-sig")), encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pe_layout(blob):
    if blob[:2] != b"MZ": raise ValueError("not a PE image")
    pe = struct.unpack_from("<I", blob, 0x3C)[0]
    if blob[pe:pe + 4] != b"PE\0\0": raise ValueError("invalid PE header")
    machine, count = struct.unpack_from("<HH", blob, pe + 4)
    optional_size = struct.unpack_from("<H", blob, pe + 20)[0]
    if machine != 0x8664: raise ValueError("expected x64 retail engine")
    start = pe + 24 + optional_size
    sections = []
    for index in range(count):
        pos = start + 40 * index
        name = blob[pos:pos + 8].rstrip(b"\0").decode("ascii", errors="replace")
        virtual_size, rva, raw_size, raw_offset = struct.unpack_from("<IIII", blob, pos + 8)
        sections.append(dict(name=name, rva=rva, virtual_size=virtual_size,
                             raw_size=raw_size, raw_offset=raw_offset))
    return sections


def reviewed_patches(engine_threads=8, human_vs_ai=False):
    if engine_threads not in (2, 4, 8):
        raise ValueError("engine thread budget must be 2, 4 or 8")
    patches = REVIEWED_PATCHES
    if human_vs_ai:
        patches = tuple((rva, before, after.replace("83fb03", "83fb02"),
                         "keep local human and one Standard AI; close remaining slots")
                        if rva == 0x5807E9 else (rva, before, after, purpose)
                        for rva, before, after, purpose in patches)
    if engine_threads == 8:
        return patches
    # Apply the cap before CRT/TBB initialization. The late command-line
    # option can leave scheduler and per-thread pathfinding storage inconsistent.
    return (*patches,
            (0xAFB31B, "83f808", f"83f8{engine_threads:02x}", "consistent early native thread ceiling"),
            (0xAFB320, "b808000000", f"b8{engine_threads:02x}000000", "consistent early native thread ceiling"))


def patched_battle_image(retail, engine_threads=8, human_vs_ai=False):
    blob = bytearray(retail)
    if hashlib.sha256(blob).hexdigest() != RETAIL_SHA256:
        raise ValueError("battle extraction requires the exact reviewed retail image")
    patches = []
    for rva, original, replacement, purpose in reviewed_patches(engine_threads, human_vs_ai):
        section = next(s for s in pe_layout(blob) if s["rva"] <= rva < s["rva"] + s["raw_size"])
        offset = section["raw_offset"] + rva - section["rva"]
        before, after = bytes.fromhex(original), bytes.fromhex(replacement)
        if len(before) != len(after) or blob[offset:offset + len(before)] != before:
            raise ValueError(f"reviewed battle entry bytes changed at {rva:#x}")
        blob[offset:offset + len(after)] = after
        patches.append(dict(rva=rva, offset=offset, before=original, after=replacement, purpose=purpose))
    # SteamAPI and simulation functions remain byte-identical. The changes
    # select existing local session and roster construction behavior.
    return bytes(blob), patches


def trim_module(text):
    result = []
    archive_index = 0
    for line in text.splitlines():
        if line.lstrip().startswith("["):
            archive_index = 0
        match = re.match(r"\s*archive\.\d+\s*=\s*(.+)", line, re.I)
        if match:
            archive = match[1].strip().replace("\\", "/").split("/")[-1].lower()
            if archive in REMOVED_ARCHIVES:
                continue
            archive_index += 1
            line = f"archive.{archive_index:02d} = {match[1]}"
        result.append(line)
    return "\n".join(result) + "\n"


def stage_battle_instance(retail_root: Path, destination: Path, scar_source: Path, *, engine_threads=8, human_vs_ai=False):
    source = retail_root.resolve()
    target = destination.resolve()
    if target == source or target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("battle instance must be separate from the retail tree")
    engine = target / "engine"
    user = target / "user"
    # The real Steam client's offline profile stays private to this user and
    # is never embedded in the distributable executable.
    original_user = Path.home() / "Documents/My Games/Company of Heroes 2"
    user.mkdir(parents=True, exist_ok=True)
    configure_private_graphics(user, original_user)
    for cached in [original_user / "live.dat", *original_user.glob("*item-coh2-coh2.dat")]:
        if cached.is_file() and not (user / cached.name).exists():
            shutil.copy2(cached, user / cached.name)
    manifest_path = target / "manifest.json"
    image, patches = patched_battle_image((source / "RelicCoH2.exe").read_bytes(), engine_threads, human_vs_ai)
    expected_hash = hashlib.sha256(image).hexdigest()
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        register_battle_build(saved)
        if Path(saved["engine"]).resolve() != engine or Path(saved["user_data"]).resolve() != user:
            raise ValueError("battle manifest paths do not match the instance")
        module = engine / "RelicCoH2.module"
        scar = target / "battle_observer.scar"
        if digest(module) != saved["module_sha256"] or digest(scar) != saved["scar_sha256"]:
            raise ValueError("existing battle module or observer was modified")
        expected_module = trim_module((source / module.name).read_text(encoding="utf-8-sig"))
        expected_scar = scar_source.read_text(encoding="utf-8").replace(
            "@COH2_ENGINE@/", engine.as_posix() + "/")
        if saved["battle_sha256"] != expected_hash:
            pending = engine / "Coh2Battle.exe.pending"
            pending.write_bytes(image)
            pending.replace(engine / "Coh2Battle.exe")
        module.write_text(expected_module, encoding="utf-8")
        scar.write_text(expected_scar, encoding="utf-8")
        policy_path = target / "authorization.json"
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        policy["game_sha256"] = expected_hash
        policy_path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
        saved.update(schema="promoter-battle-runtime-v2", battle_sha256=expected_hash,
            engine_threads=engine_threads, human_vs_ai=human_vs_ai,
            patches=patches, module_sha256=digest(module), scar_sha256=digest(scar),
            entry="native-local-party", local_advertisement_type=2, graphics_profile=COMPACT_GRAPHICS)
        manifest_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        return saved
    engine.mkdir(parents=True, exist_ok=True)
    user.mkdir(parents=True, exist_ok=True)
    removed = []
    linked_bytes = 0
    private_bytes = 0
    for path in source.rglob("*"):
        if not path.is_file(): continue
        relative = path.relative_to(source)
        parts = {x.lower() for x in relative.parts[:-1]}
        skip = bool(parts & {"tools", "worldbuilder", "movies", "promotersession", "promoter_runtime", "promoter_capability_runtime"})
        skip |= path.stem.lower() in REMOVED_ARCHIVES and path.suffix.lower() == ".sga"
        skip |= path.suffix.lower() == ".exe"
        skip |= path.name.lower().startswith("promoter_")
        if skip:
            removed.append({"path": str(relative), "bytes": path.stat().st_size})
            continue
        out = engine / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            if path.suffix.lower() != ".sga" and out.samefile(path):
                raise ValueError("mutable battle file shares retail storage")
            continue
        if path.suffix.lower() == ".sga":
            try:
                os.link(path, out)
                linked_bytes += path.stat().st_size
            except OSError:
                shutil.copy2(path, out)
                private_bytes += path.stat().st_size
        else:
            shutil.copy2(path, out)
            private_bytes += path.stat().st_size
    (engine / "Coh2Battle.exe").write_bytes(image)
    module = engine / "RelicCoH2.module"
    module.write_text(trim_module((source / module.name).read_text(encoding="utf-8-sig")), encoding="utf-8")
    for name in ("configuration_system.lua", "configuration_user.lua", "local.ini"):
        if (original_user / name).is_file() and not (user / name).exists():
            shutil.copy2(original_user / name, user / name)
    scar = target / "battle_observer.scar"
    scar.write_text(scar_source.read_text(encoding="utf-8").replace(
        "@COH2_ENGINE@/", engine.as_posix() + "/"), encoding="utf-8")
    policy = {"schema": "promoter-native-authorization-v1", "game_executable": str(engine / "Coh2Battle.exe"),
              "game_sha256": expected_hash, "steam_api": str(engine / "steam_api64.dll"),
              "steam_api_sha256": digest(engine / "steam_api64.dll"),
              "require_steam_client": True, "require_loaded_steam_api": True}
    (target / "authorization.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    manifest = {"schema": "promoter-battle-runtime-v2", "retail_source": str(source),
                "engine_threads": engine_threads, "human_vs_ai": human_vs_ai,
                "retail_sha256": RETAIL_SHA256, "battle_sha256": expected_hash,
                "sections": pe_layout(image), "patches": patches, "removed": removed,
                "linked_asset_bytes": linked_bytes, "private_bytes": private_bytes + len(image),
                "engine": str(engine), "user_data": str(user), "scar": str(scar),
                "scar_sha256": digest(scar), "module_sha256": digest(module),
                "authorization": str(target / "authorization.json"),
                "entry": "native-local-party", "local_advertisement_type": 2,
                "graphics_profile": COMPACT_GRAPHICS}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def register_battle_build(manifest):
    from .session_backend import SUPPORTED_BUILDS, SupportedBuild
    # Reversing only reviewed patches must reproduce the entire retail image.
    image = bytearray((Path(manifest["engine"]) / "Coh2Battle.exe").read_bytes())
    if hashlib.sha256(image).hexdigest() != manifest["battle_sha256"]:
        raise ValueError("battle image hash mismatch")
    allowed = reviewed_patches(int(manifest.get("engine_threads", 8)), bool(manifest.get("human_vs_ai", False)))
    sites = [int(patch["rva"]) for patch in manifest["patches"]]
    valid_sites = [[p[0] for p in allowed]]
    if manifest.get("engine_threads", 8) == 8:
        valid_sites.append([HTML_FAILURE_RVA])
    if sites not in valid_sites:
        raise ValueError("incomplete or duplicated battle entry patch set")
    for patch in manifest["patches"]:
        offset = int(patch["offset"])
        after = bytes.fromhex(patch["after"])
        if (patch["rva"], patch["before"], patch["after"]) not in {p[:3] for p in allowed}:
            raise ValueError("unreviewed battle patch")
        section = next(s for s in pe_layout(image) if s["rva"] <= patch["rva"] < s["rva"] + s["raw_size"])
        if offset != section["raw_offset"] + patch["rva"] - section["rva"]:
            raise ValueError("battle patch RVA and file offset disagree")
        if image[offset:offset + len(after)] != after:
            raise ValueError("battle patch bytes mismatch")
        image[offset:offset + len(after)] = bytes.fromhex(patch["before"])
    if hashlib.sha256(image).hexdigest() != RETAIL_SHA256:
        raise ValueError("battle image cannot be reproduced from retail")
    original = SUPPORTED_BUILDS[RETAIL_SHA256]
    SUPPORTED_BUILDS[manifest["battle_sha256"]] = SupportedBuild(
        manifest["battle_sha256"], original.pe_timestamp, original.image_size, original.scripted_frontend_loader_rva)
