"""Read local preferences and inventory for the active account. No selection or network."""
from __future__ import annotations

import argparse
import base64
import ctypes
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import struct
import winreg
import zlib

if __package__:
    from . import history_presets, loadout_log
else:
    import history_presets, loadout_log

RULES = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/rules")
PFX = "m_GetInventoryItemsEvent.m_info."
LIMIT = 8 << 20


def active_account():
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam\ActiveProcess") as key:
        uid = winreg.QueryValueEx(key, "ActiveUser")[0] & 0xffffffff
    if not uid:
        raise ValueError("No active Steam account")
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
        steam = Path(winreg.QueryValueEx(key, "SteamPath")[0])
    return str(76561197960265728 + uid), steam/"userdata"/str(uid)/"231430"


def documents():
    folder = ctypes.create_unicode_buffer(32768)
    if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, folder) or not folder.value:
        raise OSError("Cannot locate Documents")
    return Path(folder.value)/"My Games/Company of Heroes 2"


def snapshot(path):
    before = path.stat()
    if before.st_size > LIMIT:
        raise ValueError("File too large")
    raw = path.read_bytes()
    if len(raw) != before.st_size or path.stat().st_mtime_ns != before.st_mtime_ns:
        raise ValueError("File changed during read")
    return raw, dict(size=len(raw), modified=datetime.fromtimestamp(before.st_mtime).astimezone().isoformat(),
                     sha256=hashlib.sha256(raw).hexdigest())


def inventory(raw, account):
    version, n = struct.unpack_from("<II", raw)
    if version != 13 or n != 344 or len(base64.b64decode(raw[8:8+n],validate=True)) != 256:
        raise ValueError("Unsupported DAT header")
    pos = 8 + n
    blocks = []
    while pos < len(raw):
        size, packed = struct.unpack_from("<IH", raw, pos)
        end = pos+6+packed
        if end > len(raw) or not 0 < size <= LIMIT or len(blocks) >= 6:
            raise ValueError("Invalid DAT block")
        decoder = zlib.decompressobj()
        text = decoder.decompress(raw[pos+6:end],size+1)
        if not decoder.eof or decoder.unused_data or len(text)!=size or not text.endswith(b"\0"):
            raise ValueError("Invalid compressed stream")
        value = json.loads(text[:-1])
        if not blocks:
            main = value
        elif value != []:
            raise ValueError("Unknown secondary records, review schema")
        blocks.append(dict(offset=pos, unpacked=size, packed=packed, entries=len(value)))
        pos = end
    if len(blocks)!=6 or str(main["platformAccountID"])!=account:
        raise ValueError("Wrong account or incomplete snapshot")
    locations = main[PFX+"itemLocations"]
    items = main[PFX+"itemInstances"]
    slots = [r["locationID"] for r in locations if r["categoryID"]==1002 and r["isForMatch"]==1]
    if (len({r["id"] for r in items})!=len(items) or
            any(r["profileID"]!=main["profileID"] for r in items)):
        raise ValueError("Ambiguous inventory or profile")
    return items, dict(version=version, header_size=n, blocks=blocks, locations=len(locations),
                       match_locations=slots, items=len(items),
                       match_definitions=[r["itemDefinition.id"] for r in items if r["locationID"] in slots])


def catalog():
    result = {}
    with (RULES/"blueprints.jsonl").open("rb") as fp:
        for raw in fp:
            if raw.startswith(b'{"blueprint":"commander/'):
                data = json.loads(raw)
                _, race, name = data["blueprint"].split("/",2)
                key = data["rules"]["commander_bag"]["server_item"]["server_id"]
                result[key]=(race,name.removesuffix(".rgd"))
    return result


def join_slots(prefs, items, definitions):
    indexed = {r["id"]:r["itemDefinition.id"] for r in items}
    if len(indexed)!=len(items):
        raise ValueError("Duplicate inventory instance")

    def describe(row, faction):
        slots = []
        for i in range(3):
            key = row[f"commander{i}"]
            if key is None:
                slots.append({"state":"empty"})
                continue
            num = indexed.get(key)
            race,name = definitions.get(num,(None,None))
            state = ("unknown_instance" if num is None else "unknown_definition" if not race else
                     "wrong_faction" if race!=faction else "matched")
            slots.append(dict(state=state, definition=num, blueprint=name))
        if len({s.get("definition") for s in slots if s["state"]=="matched"}) < sum(
                s["state"]=="matched" for s in slots):
            raise ValueError("Duplicate commander in one loadout")
        return slots

    by_race = {r["id"]:describe(r,r["id"]) for r in prefs["loadouts"]}
    presets = {r["id"]:[dict(selected=p["selected"],slots=describe(p,r["id"])) for p in r["loadouts"]]
               for r in prefs["configurations"]}
    return dict(version=prefs["version"], by_faction=by_race, configurations=presets)


def remote_snapshot(root):
    remote = root/"remote/loading.log"
    cache = root/"remotecache.vdf"
    raw, meta = snapshot(remote)
    vdf = snapshot(cache)[0]
    entry = re.search(rb'"loading\.log"\s*\{([^{}]+)\}', vdf)
    attrs = dict(re.findall(rb'"(\w+)"\s*"([^"]*)"', entry[1])) if entry else {}
    if (attrs.get(b"sha") != hashlib.sha1(raw).hexdigest().encode() or
            attrs.get(b"size") != str(len(raw)).encode()):
        raise ValueError("Steam manifest mismatch or missing entry")
    meta.update(sha1_matches=True, syncstate=int(attrs.get(b"syncstate",b"-1")))
    return raw, meta


def inspect():
    account, root = active_account()
    local = documents()
    filename = account+"item-coh2-coh2.dat"
    raw, dat = snapshot(local/filename)
    items, structure = inventory(raw, account)
    dat.update(structure)
    seed = RULES.parents[1]/"native_gym_workers/sov_d2_fix_1215_w00/user"/filename
    dat["matches_duel_seed"] = seed.is_file() and snapshot(seed)[0]==raw
    definitions = catalog()
    report = dict(inventory=dat, steam_files=sorted(p.relative_to(root).as_posix()
                  for p in root.rglob("*") if p.is_file() and p.name in
                  ("remotecache.vdf","loading.log","flipchart.log","news.log","shrink.log","configuration_user.lua")),
                  inventory_candidates={race:sorted({r["itemDefinition.id"] for r in items
                  if definitions.get(r["itemDefinition.id"],(None,))[0]==race}) for race in history_presets.FACTIONS},
                  live_slots="unverified", entitlement="unverified")
    race = re.search(rb"(?m)^latest_race=([a-z_]+)",snapshot(local/"local.ini")[0])
    report["latest_race"] = race[1].decode() if race else None
    try:
        source, meta = remote_snapshot(root)
        current = join_slots(loadout_log.decode(source),items,definitions)
        if remote_snapshot(root)[0]!=source:
            raise ValueError("Changed Steam snapshot")
        report["steam_saved"] = dict(**meta,**current)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["steam_saved"] = {"unavailable":type(exc).__name__}
    try:
        source, meta = snapshot(local/"loading.log")
        report["documents_log"] = meta
        meta.update(join_slots(loadout_log.decode(source),items,definitions))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report.setdefault("documents_log",{})["unavailable"]=type(exc).__name__
    report["history"] = history_presets.matching_presets(items)
    if active_account() != (account,root) or snapshot(local/filename)[0]!=raw:
        raise ValueError("Account or snapshot changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json",action="store_true")
    args = parser.parse_args()
    try:
        report=inspect()
    except (OSError,KeyError,ValueError,struct.error,zlib.error,TypeError) as exc:
        print("无法判读，保留未知状态。",type(exc).__name__)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("只读核查。以下展示本机已保存配装。未验证在线授权、本局三槽或选定状态。")
        inv = report["inventory"]
        print("DAT",inv["modified"],inv["sha256"],"完整块数",len(inv["blocks"]),
              "位置",inv["match_locations"],"库存遍历顺序",inv["match_definitions"])
        steam=report["steam_saved"]
        print("Steam remote/loading.log",steam.get("modified","无法确认"),steam.get("sha256",""))
        for race in history_presets.FACTIONS:
            row=steam.get("by_faction",{}).get(race)
            print(race, [(s.get("definition"),s.get("blueprint"),s["state"]) for s in row]
                  if row else "未知", "另存预设",len(steam.get("configurations",{}).get(race,[])) if row else "未知")
        print("最近阵营",report["latest_race"],"同库存历史记录",report["history"]["matched"],"份。详见 --json。")
    return 2 if "unavailable" in report["steam_saved"] else 0


if __name__=="__main__":
    raise SystemExit(main())
