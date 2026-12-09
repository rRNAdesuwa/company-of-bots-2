"""Supplement a permission-filtered view with authenticated screen perception.

This has no game-state callback and deliberately cannot reconstruct a hidden
UI property. Numeric-looking text stays text; recognition errors never become
authoritative resource, ability, unit, or combat facts.
"""
import copy,hashlib
from pathlib import Path
from .player_visible_text_v41 import canonical,neural_facts,sha,validate_result
from .player_view_features_v23 import compile_view as compile_parent


def project_screen_text(view,pixels,result):
    assert view['schema']=='causal_player_view_v23'
    assert all(pixels[k] is True for k in ('full_resolution','no_crop','no_downsampling','seqlock_verified'))
    assert sha(pixels['path'])==pixels['file_sha256']
    request=dict(request_id=result['request_id'],sha256=pixels['file_sha256'],width=pixels['width'],
        height=pixels['height'],language='en-US')
    validate_result(result,request)
    value=copy.deepcopy(view)
    # This is a separate perception annotation, not a selected entity's exact
    # status. It contains only actual image recognition text and rectangles.
    value['visible_ui_status']=list(value['visible_ui_status'])+[neural_facts(result)]
    value['screen_text_perception_binding']=dict(image_png_sha256=pixels['file_sha256'],
        image_rgb_sha256=pixels['rgb_sha256'],recognition_sha256=hashlib.sha256(canonical(result)).hexdigest(),
        source='actual_player_pixels_only',authoritative_game_state=False,result=copy.deepcopy(result))
    return value


def compile_with_screen_text(view,pixels,result):
    projected=project_screen_text(view,pixels,result)
    # policy_domains is explicit; only visible_ui_status enters the neural
    # facts. The added binding is deliberately outside its allowlist.
    domains,receipt=compile_parent(projected)
    receipt['screen_text_perception']=projected['screen_text_perception_binding']
    return projected,domains,receipt
