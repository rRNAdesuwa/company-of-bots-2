"""Prevent the inherited frame encoder from bypassing the admitted HUD."""
import math
from .player_frame_display_v32 import encode_frame as parent_encode_frame
from .player_hud_precision_v40 import RESOURCE_NAMES


def encode_frame(row,owner,tokens,*,view):
    frame=parent_encode_frame(row,owner,tokens,view=view)
    hud=view['own_hud']
    frame['scalar'][0]=hud['game_time']/2400
    for index,key in enumerate(RESOURCE_NAMES,1):
        frame['scalar'][index]=math.log1p(hud['resources'][key])/9
    return frame
