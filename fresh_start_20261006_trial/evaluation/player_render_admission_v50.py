"""Admit pre-raster display semantics; never a UI binding's source object.

Stage attachment, ancestor gates and the viewport are separate checks. Raw
diagnostic names, addresses, source paths, HTML, arbitrary toString values,
hidden controls and partially clipped text cannot become neural features.
Unknown masks are rejected, not treated as rectangles or transparent.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np

from .player_view_features_v23 import feature, leaves

SYMBOLS = Path(__file__).resolve().parents[2] / 'audit/player_view_20261011/UI_SYMBOL_CLASS_MAP_V50.json'
SYMBOL_SHA = 'e470b8e76b675be07b161f4767707aed99c7d899a90b20514a1df9ea002adbdc'
VISUAL_FIELDS = ('alpha', 'scaleX', 'scaleY', 'rotation', 'currentFrame',
                 'currentLabel', 'blendMode', 'textColor', 'background',
                 'backgroundColor', 'border', 'borderColor', 'scrollH', 'scrollV')
FORMAT_FIELDS = ('font', 'size', 'color', 'bold', 'italic', 'underline',
                 'align', 'letterSpacing', 'leading')
_symbols = None


def symbol_names():
    global _symbols
    if _symbols is None:
        raw = SYMBOLS.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SYMBOL_SHA:
            raise ValueError('unpacked authored symbol map changed')
        _symbols = frozenset(json.loads(raw)['classes'])
    return _symbols


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def admit(snapshot, *, expected_size, diagnostic=False):
    allowed = {'native_display_tree_semantic_v50'}
    if diagnostic:
        allowed.add('native_display_tree_diagnostic_v49')
    if snapshot.get('schema') not in allowed:
        raise ValueError('wrong or unreleased display snapshot schema')
    if snapshot['schema'] == 'native_display_tree_semantic_v50' and (
            snapshot.get('binding_cycle_complete') is not True or
            snapshot.get('boundary_rva') not in (0xecdb30, 0xecf7b0) or
            type(snapshot.get('completed_binding_cycles')) is not int or
            snapshot['completed_binding_cycles'] < 1):
        raise ValueError('display snapshot is inside an unfinished native binding cycle')
    for k in ('actual_stage_attached', 'tree_complete', 'reads_only_display_tree',
              'normal_binder_called_once'):
        if snapshot.get(k) is not True:
            raise ValueError('missing native display gate: ' + k)
    if snapshot.get('raster_input') is not False:
        raise ValueError('raster data cannot enter semantic input')
    width, height = expected_size
    if (snapshot.get('stage_width'), snapshot.get('stage_height')) != (width, height):
        raise ValueError('actual player Stage differs from configured viewport')
    nodes = snapshot.get('nodes')
    if not isinstance(nodes, list) or not nodes or nodes[0].get('path') != 'stage':
        raise ValueError('missing actual Stage display root')
    by_path, chain, counts, admitted = {}, {}, Counter(), []
    authored = symbol_names()
    for node in nodes:
        path = node.get('path')
        if not isinstance(path, str) or path in by_path:
            raise ValueError('duplicate or malformed display path')
        by_path[path] = node
        parent = path.rpartition('/')[0]
        fields = node.get('fields', {})
        gates = (node.get('native_display_object') is True and
                 node.get('gate_read_complete') is True and
                 fields.get('visible') is True and finite(fields.get('alpha')) and fields['alpha'] > 0)
        if path != 'stage':
            if parent not in chain:
                raise ValueError('display tree is not in native parent order')
            gates = gates and chain[parent]
        clips = node.get('clip', {})
        clip_proved = all(clips.get(k, {}).get('read') is True and
                          clips[k].get('present') is False for k in ('scrollRect', 'mask'))
        # Bounding a mask does not prove which pixels its shape would expose.
        chain[path] = bool(gates and clip_proved)
        if not chain[path]:
            counts['ancestor_visibility_or_unproved_clip'] += 1
            continue
        if node.get('visible_chain') is not True:
            raise ValueError('independent ancestor visibility disagrees with native')
        bounds = node.get('bounds_stage')
        if not isinstance(bounds, dict) or not all(finite(bounds.get(k)) for k in ('x', 'y', 'width', 'height')):
            counts['unproved_geometry'] += 1
            continue
        x, y, w, h = (bounds[k] for k in ('x', 'y', 'width', 'height'))
        if w <= 0 or h <= 0 or x + w <= 0 or y + h <= 0 or x >= width or y >= height:
            counts['zero_area_or_offscreen'] += 1
            continue
        descriptor = node.get('display_class')
        match = re.fullmatch(r'\[object ([A-Za-z0-9_.$:]+)\]', descriptor or '')
        cls = match[1] if match else None
        # Custom toString() can expose exact internal progress/IDs. Do not
        # parse it, even when the control is visible. Only public authored
        # symbol identities and built-in display primitives are accepted.
        if cls not in authored and cls not in ('TextField', 'Shape', 'Bitmap', 'MovieClip', 'Sprite'):
            counts['non_authored_or_custom_descriptor'] += 1
            continue
        if cls in ('MovieClip', 'Sprite'):
            counts['unidentified_container'] += 1
            continue
        item = dict(kind=cls, rectangle=[max(0., x) / width, max(0., y) / height,
                                        (min(width, x + w) - max(0., x)) / width,
                                        (min(height, y + h) - max(0., y)) / height])
        # Do not expose text that is partly outside the viewport or password
        # characters that the renderer replaces. Scroll clipping needs glyph
        # evidence and is conservatively excluded by this version.
        if cls == 'TextField':
            if (x < 0 or y < 0 or x + w > width or y + h > height or
                    fields.get('displayAsPassword') is not False or
                    fields.get('scrollH', 0) != 0 or fields.get('scrollV', 1) != 1):
                counts['text_clipping_or_password'] += 1
                continue
            text = fields.get('text')
            if not isinstance(text, str) or not text:
                counts['empty_text'] += 1
                continue
            item['text'] = text
            if re.fullmatch(r'[+-]?\d+(?:\.\d+)?', text):
                item['displayed_number'] = float(text)
            fmt = node.get('text_format', {})
            item['text_format'] = {k: fmt[k] for k in FORMAT_FIELDS if k in fmt and
                                   (fmt[k] is None or type(fmt[k]) in (str, bool) or finite(fmt[k]))}
        item['visual'] = {k: fields[k] for k in VISUAL_FIELDS if k in fields and
                          (fields[k] is None or type(fields[k]) in (str, bool) or finite(fields[k]))}
        # Indices describe admitted draw order only, never hidden sibling
        # indices, runtime instance names, object pointers or world IDs.
        admitted.append(item)
        counts['admitted'] += 1
    if not admitted:
        raise ValueError('no proved visible display semantics')
    raw = json.dumps(admitted, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    return admitted, dict(schema='pre_raster_display_admission_receipt_v50',
        native_sequence=snapshot['sequence'], source_symbol_map_sha256=SYMBOL_SHA,
        admitted_sha256=hashlib.sha256(raw).hexdigest(), counts=dict(counts),
        no_raw_binding_getters=True, no_custom_toString_values=True,
        no_RGB_or_OCR=True, unknown_clip_rejected=True,
        all_player_visible_information_certified=False)


def compile_render(admitted):
    facts = list(leaves(admitted, ('render_nodes',)))
    encoded = [feature(path, value) for path, value in facts]
    f = np.stack([v[0] for v in encoded]) if encoded else np.empty((0, 24), np.float32)
    bp = np.asarray([v[1] for v in encoded], np.int64)
    return dict(features=f, blueprints=bp), dict(
        admitted_leaf_count=len(facts), encoded_leaf_count=len(f), dropped_leaf_count=0,
        neural_bytes_sha256=hashlib.sha256(f.tobytes() + bp.tobytes()).hexdigest())
