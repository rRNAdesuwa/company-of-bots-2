"""Read only the active Steam account's CoH2 v18 loading.log preferences.

No login, game calls, executable Lua, profile writes or item/entitlement changes.
Instance identifiers are for an in-memory join only. Do not print the decoded table.
"""
from __future__ import annotations

import base64
import ctypes as ct
import hashlib
from pathlib import Path
import re
import struct
import sys
import winreg


def _preferences(raw: bytes) -> str:
    if not raw or len(raw) % 16 or len(raw) > 2**20:
        raise ValueError("Invalid loading.log size")
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam\ActiveProcess") as key:
        uid = winreg.QueryValueEx(key, "ActiveUser")[0] & 0xffffffff
    if not uid:
        raise ValueError("No current Steam user")

    # v18 preferences are local game data tied to the active platform account.
    # Match the reader in this build, with no other identities or key attempts.
    seed = struct.pack("<Q", 76561197960265728 + uid) + b"key was not right size\0"
    salt = struct.pack("<II", 0x1472, 0x28c9)
    material = digest = b""
    while len(material) < 48:
        digest = hashlib.sha1(digest + seed + salt).digest()
        for _ in range(3):
            digest = hashlib.sha1(digest).digest()
        material += digest

    # Use only this Python installation's OpenSSL. Never search the working directory.
    root = Path(sys.base_prefix)
    dll = next((p for p in (root/"DLLs/libcrypto-3.dll", root/"Library/bin/libcrypto-3-x64.dll")
                if p.is_file()), None)
    if dll is None:
        raise OSError("Python OpenSSL 3 unavailable")
    lib = ct.CDLL(str(dll))
    ptr = ct.c_void_p
    lib.EVP_CIPHER_CTX_new.restype = lib.EVP_aes_256_cbc.restype = ptr
    lib.EVP_CIPHER_CTX_free.argtypes = [ptr]
    lib.EVP_CIPHER_CTX_free.restype = None
    lib.EVP_DecryptInit_ex.argtypes = [ptr, ptr, ptr, ptr, ptr]
    lib.EVP_DecryptUpdate.argtypes = [ptr, ptr, ct.POINTER(ct.c_int), ptr, ct.c_int]
    lib.EVP_DecryptFinal_ex.argtypes = [ptr, ptr, ct.POINTER(ct.c_int)]
    out = ct.create_string_buffer(len(raw) + 16)
    n, tail = ct.c_int(), ct.c_int()
    ctx = lib.EVP_CIPHER_CTX_new()
    if not ctx:
        raise MemoryError("Cannot allocate preferences reader")
    try:
        if (lib.EVP_DecryptInit_ex(ctx, lib.EVP_aes_256_cbc(), None, material[:32], material[32:48]) != 1
                or lib.EVP_DecryptUpdate(ctx, out, ct.byref(n), raw, len(raw)) != 1
                or lib.EVP_DecryptFinal_ex(ctx, ct.byref(out, n.value), ct.byref(tail)) != 1):
            raise ValueError("Unreadable loading.log for active Steam account")
    finally:
        lib.EVP_CIPHER_CTX_free(ctx)
    return out[4:n.value + tail.value].decode("utf-8", errors="strict")


# Parse just the observed game data syntax. Never invoke Lua or eval.
_TOKEN = re.compile(r'\s+|"(?:[^"\\]|\\.)*"|[a-zA-Z_]\w*|\d+|[][{},=]')


def _parse(text: str) -> dict:
    tokens = []
    pos = 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if not match:
            raise ValueError("Unsupported preferences syntax")
        if not match[0].isspace():
            tokens.append(match[0])
        pos = match.end()
    tokens.append("")
    index = 0

    def take(expected=None):
        nonlocal index
        value = tokens[index]
        if not value or (expected is not None and value != expected):
            raise ValueError("Malformed preferences table")
        index += 1
        return value

    def table(depth):
        if depth > 12:
            raise ValueError("Unexpected table depth")
        fields, rows = {}, []
        while tokens[index] != ("}" if depth else ""):
            key = None
            if tokens[index] == "[":
                take()
                key = int(take())
                take("]")
                take("=")
            elif tokens[index] != "{":
                key = take()
                take("=")
            item = take()
            if item == "{":
                value = table(depth + 1)
                take("}")
            elif item.startswith('"'):
                value = item[1:-1]
            elif item.isdigit():
                value = int(item)
            elif item in ("true", "false"):
                value = item == "true"
            else:
                raise ValueError("Nonliteral preference")
            if key is None:
                rows.append(value)
            elif key in fields:
                raise ValueError("Duplicate preference")
            else:
                fields[key] = value
            if depth:
                take(",")
        if fields and rows:
            raise ValueError("Mixed preference table")
        return fields or rows

    result = table(0)
    if not isinstance(result, dict) or result.get("version") != 18:
        raise ValueError("Unknown loadout version")
    return result


def _slots(row):
    if not isinstance(row, dict):
        raise ValueError("Unknown loadout entry")
    slots = {}
    for i in range(3):
        key = f"commander{i}"
        encoded = row.get(key)
        if not isinstance(encoded, str):
            raise ValueError("Missing loadout slot")
        if not encoded:
            slots[key] = None
        else:
            value = base64.b64decode(encoded, validate=True)
            if len(value) != 9 or value[0] != 1:
                raise ValueError("Unrecognized item reference")
            slots[key] = int.from_bytes(value[1:], "little")
    return slots


def decode(raw: bytes) -> dict:
    """Return in-memory slot references, never ownership or live session status."""
    prefs = _parse(_preferences(raw))
    out = {"version": prefs["version"], "loadouts": [], "configurations": []}
    for field in ("loadouts", "configurations"):
        if not isinstance(prefs.get(field), list):
            raise ValueError("Invalid loadout collection")
        races = set()
        for row in prefs[field]:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in races:
                raise ValueError("Missing or duplicate faction")
            race = row["id"]
            races.add(race)
            if field == "loadouts":
                out[field].append({"id": race, **_slots(row)})
            else:
                if not isinstance(row.get("loadouts"), list):
                    raise ValueError("Unexpected preset collection")
                presets = []
                for preset in row["loadouts"]:
                    if not isinstance(preset, dict) or preset.get("selected", False) not in (True, False):
                        raise ValueError("Unexpected selected field")
                    presets.append({"selected": bool(preset.get("selected")), **_slots(preset)})
                out[field].append({"id": race, "loadouts": presets})
    return out
