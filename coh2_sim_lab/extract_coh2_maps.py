"""Extract real CoH2 multiplayer maps directly from MPScenarios.sga into compact .coh2map files.

Reads SGA-v7 in-memory (zero temporary archive bloat on disk), decodes:
  - .info: map size, starting positions, VP / Fuel / Munition / Territory points
  - .sgb DATAimps: 1m-resolution impassability mask
  - .sgb DATACELL: 2m-resolution exact territory sector map & sector supply adjacency graph
  - .sgb FOLDTMAT: terrain materials (road / water / mud / grass)
  - .sgb DATAEBPT + FOLDENTL: cover objects (sandbags, walls, hedges, rubble) & garrison buildings
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import re
import struct
import sys
import zlib
from pathlib import Path

DEFAULT_SGA = Path("e:/work/Programming/Promoter_Game_training/game/CoH2/Archives/MPScenarios.sga")
DEFAULT_OUT = Path("e:/work/Programming/Promoter_Game_training/coh2_sim_lab/maps")

TARGET_MAPS = [
    ("4p_across_the_rhine", "across_the_rhine_2v2"),
    ("2p_arnhem_checkpoint", "arnhem_checkpoint"),
    ("2p_crossing_in_the_woods", "crossing_in_the_woods"),
    ("crossroads", "crossroads"),
    ("2p_angoville_farms", "angoville"),
]

# Entity blueprint substrings that indicate heavy cover, light cover, or garrisonable building
HEAVY_COVER_KEYS = (
    "sandbag", "stone_wall", "brick_wall", "concrete_wall", "wall_stone", "wall_brick",
    "bunker", "hedgehog", "tank_trap", "dragon_teeth", "crater", "barricade", "parapet",
)
LIGHT_COVER_KEYS = (
    "hedge", "fence", "rubble", "bush", "wood_wall", "log", "hay", "crate", "cart", "trench",
)
GARRISON_KEYS = (
    "house", "building", "church", "barn", "cottage", "villa", "manor", "farmhouse",
    "factory", "warehouse", "station", "mill", "shop", "townhouse", "apartment", "bunker",
)
NON_GARRISON_EXCLUDE = (
    "rubble", "ruin_pile", "debris", "marker", "roof_cap", "prop", "sign", "lamp", "window", "door", "fence",
)


def _u32(data: bytes, offset: int) -> int:
    return int(struct.unpack_from("<I", data, offset)[0])


def _cstr(data: bytes, offset: int, limit: int = 4096) -> str:
    end = data.find(b"\0", offset, min(len(data), offset + limit))
    return data[offset:end].decode("ascii", errors="strict")


def _decode_payload(blob: bytes, expected_size: int, stored: bool) -> bytes:
    if stored:
        return blob[:expected_size]
    for skip in (0, 2, 4, 8):
        cand = blob[skip:]
        for wbits in (15, -15, 31):
            try:
                out = zlib.decompress(cand, wbits)
                if len(out) == expected_size:
                    return out
            except zlib.error:
                continue
    raise ValueError("Failed to decompress SGA payload")


def read_sga_entries(sga_path: Path, want_scenarios: set[str]) -> dict[str, dict[str, bytes]]:
    results: dict[str, dict[str, bytes]] = defaultdict(dict)
    with sga_path.open("rb") as stream:
        header = stream.read(8 * 1024 * 1024)
        if not header.startswith(b"_ARCHIVE") or _u32(header, 8) != 7:
            raise ValueError(f"Unsupported SGA archive: {sga_path}")
        data_start = _u32(header, 0x90)
        folder_count = _u32(header, 0xA4)
        file_count = _u32(header, 0xAC)
        folder_table = 0x154
        file_table = folder_table + folder_count * 20
        string_base = file_table + file_count * 30

        folder_by_file: dict[int, str] = {}
        for i in range(folder_count):
            off = folder_table + i * 20
            name_off, f1, f2 = _u32(header, off), _u32(header, off + 12), _u32(header, off + 16)
            if 0 <= f1 <= f2 <= file_count:
                fld = _cstr(header, string_base + name_off)
                for fi in range(f1, f2):
                    folder_by_file.setdefault(fi, fld)

        recs = []
        for i in range(file_count):
            off = file_table + i * 30
            name_off, ts, csz, usz = _u32(header, off), _u32(header, off + 4), _u32(header, off + 8), _u32(header, off + 12)
            flags = struct.unpack_from("<H", header, off + 20)[0]
            bn = _cstr(header, string_base + name_off)
            fld = folder_by_file.get(i, "")
            recs.append((ts, i, f"{fld}\\{bn}" if fld else bn, csz, usz, flags))

        cursor = data_start
        for _, _, name, csz, usz, flags in sorted(recs):
            stored = flags == 0x0004 and csz == usz
            ods = usz if stored else csz
            low = name.replace("\\", "/").lower()
            parts = low.split("/")
            if len(parts) >= 2:
                stem = Path(parts[-1]).stem
                ext = Path(parts[-1]).suffix
                if stem in want_scenarios and ext in (".info", ".sgb"):
                    stream.seek(cursor)
                    results[stem][ext] = _decode_payload(stream.read(ods), usz, stored)
            cursor += ods
    return results


def parse_info_lua(raw: bytes) -> dict:
    txt = raw.decode("utf-8", errors="replace")
    m_sz = re.search(r"mapsize\s*=\s*\{\s*(\d+)\s*,\s*(\d+)\s*,?\s*\}", txt)
    mw, mh = (int(m_sz.group(1)), int(m_sz.group(2))) if m_sz else (352, 352)
    m_mp = re.search(r"maxplayers\s*=\s*(\d+)", txt)
    maxp = int(m_mp.group(1)) if m_mp else 2

    points = []
    block_re = re.compile(
        r"\{\s*y\s*=\s*([-0-9.eE+]+)\s*,\s*x\s*=\s*([-0-9.eE+]+)\s*,\s*owner_id\s*=\s*(\d+)\s*,\s*ebp_name\s*=\s*\"([^\"]+)\"\s*,?\s*\}",
        re.MULTILINE,
    )
    for m in block_re.finditer(txt):
        z, x, owner_id, ebp = float(m.group(1)), float(m.group(2)), int(m.group(3)), m.group(4)
        points.append(dict(x=x, z=z, owner_id=owner_id, ebp=ebp))
    return dict(map_w=mw, map_h=mh, max_players=maxp, points=points)


def parse_sgb(sgb: bytes) -> dict:
    cver, plat, hsz = struct.unpack_from("<III", sgb, 16)
    chunks: dict[str, list[tuple[int, int, int]]] = defaultdict(list)

    def walk(off: int, end: int) -> None:
        while off + 28 <= end:
            tag = sgb[off:off + 8]
            if not (tag.startswith(b"FOLD") or tag.startswith(b"DATA")):
                break
            ver, size, nlen, _, _ = struct.unpack_from("<IIIII", sgb, off + 8)
            hsize = 28 + nlen
            ts = tag.decode("ascii", errors="replace")
            chunks[ts].append((off + hsize, size, ver))
            if tag.startswith(b"FOLD"):
                walk(off + hsize, min(end, off + hsize + size))
            off += hsize + size

    walk(hsz, len(sgb))

    # 1. Impassability grid
    imp_w, imp_h, imps = 0, 0, b""
    if "DATAimps" in chunks:
        off, sz, _ = chunks["DATAimps"][0]
        imp_w, imp_h = struct.unpack_from("<II", sgb, off)
        imps = sgb[off + 8:off + 8 + imp_w * imp_h]

    # 2. Territory sector grid
    sec_w, sec_h, secs = 0, 0, b""
    for off, sz, _ in chunks.get("DATACELL", []):
        cw, ch = struct.unpack_from("<II", sgb, off)
        body = sgb[off + 8:off + sz]
        if len(body) == cw * ch and max(body) > 0:
            sec_w, sec_h, secs = cw, ch, body
            break

    # 3. Terrain material table & grid (detect roads & water)
    mat_names: list[str] = []
    mat_w, mat_h, mat_grid = 0, 0, b""
    if "DATAMATS" in chunks:
        off, sz, _ = chunks["DATAMATS"][0]
        cnt = struct.unpack_from("<I", sgb, off)[0]
        p = off + 4
        for _ in range(cnt):
            if p + 4 > off + sz:
                break
            sl = struct.unpack_from("<I", sgb, p)[0]
            p += 4
            mat_names.append(sgb[p:p + sl].decode("ascii", errors="replace").lower())
            p += sl
    if "DATAGRID" in chunks:
        for off, sz, _ in chunks["DATAGRID"]:
            gw, gh = struct.unpack_from("<II", sgb, off)
            if gw * gh + 8 == sz:
                mat_w, mat_h = gw, gh
                mat_grid = sgb[off + 8:off + 8 + gw * gh]
                break

    # 4. Entity blueprints & placements
    ebpt_names: list[str] = []
    if "DATAEBPT" in chunks:
        off, sz, _ = chunks["DATAEBPT"][0]
        cnt = struct.unpack_from("<I", sgb, off)[0]
        p = off + 4
        for _ in range(cnt):
            if p + 4 > off + sz:
                break
            sl = struct.unpack_from("<I", sgb, p)[0]
            p += 4
            ebpt_names.append(sgb[p:p + sl].decode("ascii", errors="replace").lower())
            p += sl

    entities = []
    for off, sz, _ in chunks.get("DATAENTI", []):
        if sz >= 56:
            eid, bp_idx = struct.unpack_from("<II", sgb, off)
            x, y, z = struct.unpack_from("<fff", sgb, off + 44)
            if 0 <= bp_idx < len(ebpt_names) and math.isfinite(x) and math.isfinite(z):
                entities.append((ebpt_names[bp_idx], x, z))

    return dict(
        imp_w=imp_w, imp_h=imp_h, imps=imps,
        sec_w=sec_w, sec_h=sec_h, secs=secs,
        mat_names=mat_names, mat_w=mat_w, mat_h=mat_h, mat_grid=mat_grid,
        entities=entities,
    )


def build_coh2map(scenario: str, map_id: str, info: dict, sgb_data: dict, cell_m: float = 4.0) -> str:
    mw, mh = info["map_w"], info["map_h"]
    min_x, min_z = -mw / 2.0, -mh / 2.0
    gw = min(128, max(32, int(round(mw / cell_m))))
    gh = min(128, max(32, int(round(mh / cell_m))))
    cell_x = mw / gw
    cell_z = mh / gh

    imp_w, imp_h, imps = sgb_data["imp_w"], sgb_data["imp_h"], sgb_data["imps"]
    sec_w, sec_h, secs = sgb_data["sec_w"], sgb_data["sec_h"], sgb_data["secs"]
    mat_names, mat_w, mat_h, mat_grid = (
        sgb_data["mat_names"], sgb_data["mat_w"], sgb_data["mat_h"], sgb_data["mat_grid"]
    )
    road_ids = {i for i, n in enumerate(mat_names) if any(k in n for k in ("road", "cobble", "asphalt", "pave", "brick", "concrete"))}
    water_ids = {i for i, n in enumerate(mat_names) if any(k in n for k in ("water", "river", "deep"))}

    # Build grid & sector grid
    grid = [["." for _ in range(gw)] for _ in range(gh)]
    sec_grid = [[0 for _ in range(gw)] for _ in range(gh)]

    def world_to_cell(wx: float, wz: float) -> tuple[int, int]:
        gx = int(math.floor((wx - min_x) / cell_x))
        gz = int(math.floor((wz - min_z) / cell_z))
        return max(0, min(gw - 1, gx)), max(0, min(gh - 1, gz))

    for gz in range(gh):
        for gx in range(gw):
            # Sample 4x4 block in DATAimps
            if imps and imp_w > 0 and imp_h > 0:
                x0 = int(gx * imp_w / gw)
                x1 = max(x0 + 1, int((gx + 1) * imp_w / gw))
                z0 = int(gz * imp_h / gh)
                z1 = max(z0 + 1, int((gz + 1) * imp_h / gh))
                blocked = 0
                tot = 0
                for iz in range(z0, min(imp_h, z1)):
                    row_off = iz * imp_w
                    for ix in range(x0, min(imp_w, x1)):
                        if imps[row_off + ix] != 0:
                            blocked += 1
                        tot += 1
                if tot > 0 and blocked * 100 >= tot * 65:
                    grid[gz][gx] = "#"

            # Sample road/water from terrain material
            if grid[gz][gx] == "." and mat_grid and mat_w > 0 and mat_h > 0:
                mx = min(mat_w - 1, int((gx + 0.5) * mat_w / gw))
                mz = min(mat_h - 1, int((gz + 0.5) * mat_h / gh))
                mid = mat_grid[mz * mat_w + mx]
                if mid in road_ids:
                    grid[gz][gx] = "R"
                elif mid in water_ids:
                    grid[gz][gx] = "#"

            # Sample territory sector ID
            if secs and sec_w > 0 and sec_h > 0:
                sx = min(sec_w - 1, int((gx + 0.5) * sec_w / gw))
                sz = min(sec_h - 1, int((gz + 0.5) * sec_h / gh))
                raw_sec = secs[sz * sec_w + sx]
                sec_grid[gz][gx] = raw_sec & 0x7F

    # Overlay real map cover objects & garrison buildings
    garrisons: list[tuple[float, float]] = []
    for ebp, ex, ez in sgb_data["entities"]:
        if not (-mw / 2 <= ex <= mw / 2 and -mh / 2 <= ez <= mh / 2):
            continue
        gx, gz = world_to_cell(ex, ez)
        if any(k in ebp for k in GARRISON_KEYS) and not any(k in ebp for k in NON_GARRISON_EXCLUDE):
            # Deduplicate nearby garrison markers within 14m
            if all(math.hypot(ex - gx0, ez - gz0) > 14.0 for gx0, gz0 in garrisons):
                garrisons.append((ex, ez))
            if grid[gz][gx] != "#":
                grid[gz][gx] = "G"
        elif any(k in ebp for k in HEAVY_COVER_KEYS):
            if grid[gz][gx] in (".", "R", "L"):
                grid[gz][gx] = "H"
        elif any(k in ebp for k in LIGHT_COVER_KEYS):
            if grid[gz][gx] in (".", "R"):
                grid[gz][gx] = "L"

    # Extract starting positions (HQs) and capture points from .info
    starts = [p for p in info["points"] if "starting_position" in p["ebp"]]
    cap_pts = []
    for p in info["points"]:
        ebp = p["ebp"].lower()
        if "victory_point" in ebp:
            kind = 3
        elif "fuel" in ebp:
            kind = 1
        elif "munition" in ebp:
            kind = 2
        elif "territory_point" in ebp:
            kind = 0
        else:
            continue
        cap_pts.append(dict(x=p["x"], z=p["z"], kind=kind, ebp=p["ebp"]))

    # Pick opposite-side HQs matching live CoH2 1v1 slot layout:
    # For 4p_across_the_rhine: East (+193.5, +36.5) vs West (-189.3, -2.1) (max distance pair!)
    if len(starts) >= 2:
        best_pair = (starts[0], starts[1])
        best_d = -1.0
        for i in range(len(starts)):
            for j in range(i + 1, len(starts)):
                d = math.hypot(starts[i]["x"] - starts[j]["x"], starts[i]["z"] - starts[j]["z"])
                if d > best_d:
                    best_d = d
                    best_pair = (starts[i], starts[j])
        # Deterministic ordering: HQ0 = higher X (East, matching Soviet in across_the_rhine), HQ1 = lower X (West, German)
        hq0, hq1 = (best_pair[0], best_pair[1]) if best_pair[0]["x"] >= best_pair[1]["x"] else (best_pair[1], best_pair[0])
    else:
        hq0 = dict(x=mw * 0.38, z=0.0)
        hq1 = dict(x=-mw * 0.38, z=0.0)

    # Ensure HQ cells and capture point cells are passable
    def clear_around(wx: float, wz: float, radius_cells: int = 1) -> None:
        cx, cz = world_to_cell(wx, wz)
        for dz in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                nx, nz = cx + dx, cz + dz
                if 0 <= nx < gw and 0 <= nz < gh and grid[nz][nx] == "#":
                    grid[nz][nx] = "."

    clear_around(hq0["x"], hq0["z"], 2)
    clear_around(hq1["x"], hq1["z"], 2)
    for pt in cap_pts:
        clear_around(pt["x"], pt["z"], 1)

    # Map each capture point and HQ to its territory sector ID (nearest non-zero sector cell)
    def lookup_sector(wx: float, wz: float) -> int:
        cx, cz = world_to_cell(wx, wz)
        if sec_grid[cz][cx] > 0:
            return sec_grid[cz][cx]
        for r in range(1, 12):
            for dz in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    nx, nz = cx + dx, cz + dz
                    if 0 <= nx < gw and 0 <= nz < gh and sec_grid[nz][nx] > 0:
                        return sec_grid[nz][nx]
        return 0

    hq0_sec = lookup_sector(hq0["x"], hq0["z"])
    hq1_sec = lookup_sector(hq1["x"], hq1["z"])
    for pt in cap_pts:
        pt["raw_sec"] = lookup_sector(pt["x"], pt["z"])

    # Build sector adjacency graph directly from DATACELL boundaries (4-connected neighbors)
    raw_adj: set[tuple[int, int]] = set()
    if secs and sec_w > 0 and sec_h > 0:
        for sz in range(sec_h):
            row = sz * sec_w
            for sx in range(sec_w):
                a = secs[row + sx] & 0x7F
                if a == 0:
                    continue
                if sx + 1 < sec_w:
                    b = secs[row + sx + 1] & 0x7F
                    if b > 0 and b != a:
                        raw_adj.add((min(a, b), max(a, b)))
                if sz + 1 < sec_h:
                    b = secs[row + sec_w + sx] & 0x7F
                    if b > 0 and b != a:
                        raw_adj.add((min(a, b), max(a, b)))

    # Map raw sector IDs -> compact node indices:
    #   node 0..N-1 = capture points (each non-VP point controls its sector; VPs don't carry supply)
    #   node N      = HQ0 sector, node N+1 = HQ1 sector
    # Keep raw_sec -> point index mapping for supply lines (non-VP strategic/fuel/muni points)
    sec_to_node: dict[int, int] = {}
    for idx, pt in enumerate(cap_pts):
        if pt["kind"] != 3 and pt["raw_sec"] > 0:
            sec_to_node.setdefault(pt["raw_sec"], idx)
    hq0_node = len(cap_pts)
    hq1_node = len(cap_pts) + 1
    if hq0_sec > 0:
        sec_to_node[hq0_sec] = hq0_node
    if hq1_sec > 0:
        sec_to_node[hq1_sec] = hq1_node

    # Translate raw sector adjacency to point-node adjacency (plus bridge through any unowned intermediate sector)
    # Also handle VP sectors / intermediate sectors via 2-hop closure on raw sectors without their own supply point
    raw_graph: dict[int, set[int]] = defaultdict(set)
    for a, b in raw_adj:
        raw_graph[a].add(b)
        raw_graph[b].add(a)

    node_edges: set[tuple[int, int]] = set()
    for rsec, u in sec_to_node.items():
        # BFS across sectors not in sec_to_node to connect supply-bearing nodes
        visited = {rsec}
        stack = list(raw_graph[rsec])
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            if cur in sec_to_node:
                v = sec_to_node[cur]
                if v != u:
                    node_edges.add((min(u, v), max(u, v)))
            else:
                for nxt in raw_graph[cur]:
                    if nxt not in visited:
                        stack.append(nxt)

    # Guarantee every non-VP point has at least one supply edge (fallback nearest geometric neighbor if isolated)
    deg = Counter()
    for u, v in node_edges:
        deg[u] += 1
        deg[v] += 1
    node_pos = [(p["x"], p["z"]) for p in cap_pts] + [(hq0["x"], hq0["z"]), (hq1["x"], hq1["z"])]
    for i, pt in enumerate(cap_pts):
        if pt["kind"] != 3 and deg[i] == 0:
            best_j = min(
                (j for j in range(len(node_pos)) if j != i and (j >= len(cap_pts) or cap_pts[j]["kind"] != 3)),
                key=lambda j: math.hypot(node_pos[i][0] - node_pos[j][0], node_pos[i][1] - node_pos[j][1]),
            )
            node_edges.add((min(i, best_j), max(i, best_j)))
            deg[i] += 1
            deg[best_j] += 1

    # Cap garrisons to top 16 nearest center/points (keep simulation ultra-fast)
    garrisons = sorted(garrisons, key=lambda g: math.hypot(g[0], g[1]))[:16]

    # Emit compact .coh2map format
    lines = [
        f"COH2MAP v1 {map_id} {scenario}",
        f"BOUNDS {mw:.1f} {mh:.1f} {min_x:.2f} {min_z:.2f}",
        f"GRID {gw} {gh} {cell_x:.4f} {cell_z:.4f}",
        f"HQ 0 {hq0['x']:.2f} {hq0['z']:.2f} {hq0_node}",
        f"HQ 1 {hq1['x']:.2f} {hq1['z']:.2f} {hq1_node}",
        f"POINTS {len(cap_pts)}",
    ]
    for i, pt in enumerate(cap_pts):
        # Authentic CoH2 1v1 resource rates per minute:
        #   kind=0 (territory/strategic): +3 fuel/min, +5 muni/min
        #   kind=1 (fuel point):          +7 fuel/min, +0 muni/min
        #   kind=2 (munition point):      +0 fuel/min, +10 muni/min
        #   kind=3 (victory point):       0 fuel, 0 muni (drains enemy VP tickets)
        fuel_m = 3.0 if pt["kind"] == 0 else (7.0 if pt["kind"] == 1 else 0.0)
        muni_m = 5.0 if pt["kind"] == 0 else (10.0 if pt["kind"] == 2 else 0.0)
        lines.append(f"PT {i} {pt['kind']} {pt['x']:.2f} {pt['z']:.2f} {fuel_m:.1f} {muni_m:.1f} {pt['raw_sec']}")

    lines.append(f"EDGES {len(node_edges)}")
    for u, v in sorted(node_edges):
        lines.append(f"EDGE {u} {v}")

    lines.append(f"GARRISONS {len(garrisons)}")
    for i, (gx0, gz0) in enumerate(garrisons):
        lines.append(f"GAR {i} {gx0:.2f} {gz0:.2f}")

    lines.append("TERRAIN")
    for gz in range(gh):
        lines.append("".join(grid[gz]))

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sga", type=Path, default=DEFAULT_SGA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cell-m", type=float, default=4.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    want = {sc for sc, _ in TARGET_MAPS}
    extracted = read_sga_entries(args.sga, want)

    for scenario, map_id in TARGET_MAPS:
        bundle = extracted.get(scenario, {})
        if ".info" not in bundle or ".sgb" not in bundle:
            print(f"[skip] {scenario}: missing .info or .sgb in archive")
            continue
        info = parse_info_lua(bundle[".info"])
        sgb_data = parse_sgb(bundle[".sgb"])
        content = build_coh2map(scenario, map_id, info, sgb_data, cell_m=args.cell_m)
        out_path = args.out / f"{map_id}.coh2map"
        out_path.write_text(content, encoding="utf-8")
        # Summary stats
        n_pts = sum(1 for ln in content.splitlines() if ln.startswith("PT "))
        n_vp = sum(1 for ln in content.splitlines() if ln.startswith("PT ") and ln.split()[2] == "3")
        n_edges = sum(1 for ln in content.splitlines() if ln.startswith("EDGE "))
        n_gar = sum(1 for ln in content.splitlines() if ln.startswith("GAR "))
        terrain = [ln for ln in content.splitlines() if len(ln) >= 32 and set(ln) <= set(".#RLHG")]
        flat = "".join(terrain)
        c = Counter(flat)
        print(
            f"[ok] {map_id:24s} ({scenario}) -> {out_path.name} ({len(content):,} B) | "
            f"size={info['map_w']}x{info['map_h']} grid={len(terrain[0])}x{len(terrain)} | "
            f"pts={n_pts} (VP={n_vp}) edges={n_edges} gar={n_gar} | "
            f"open={c['.']} road={c['R']} light={c['L']} heavy={c['H']} blk={c['#']}"
        )


if __name__ == "__main__":
    main()
