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
