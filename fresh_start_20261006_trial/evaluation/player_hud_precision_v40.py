"""Ordinary resource HUD values, using the audited retail conversions.

This projection runs AFTER the original controlled-player ACK is authenticated.
It does not rewrite engine truth, rewards, or native button-availability checks.
The retail ModPlayerConnector updates uint stock with trunc(clamp(x,0,9999))
and uint per-minute rate with trunc(float32(float32(rate_per_tick*480)+.5)).
The SCAR getter returns float32(rate_per_tick*8), so division by eight recovers
the same binary32 value. Engine fractional stock is not a displayed number.
"""
import math
import numpy as np
from .player_view_display_v32 import PlayerView as ParentPlayerView
from .player_view_v23 import require,number

RESOURCE_NAMES=('manpower','munition','fuel')


def stock(value):
    require(number(value),'nonfinite HUD resource')
    return math.trunc(min(9999.,max(0.,float(np.float32(value)))))


def income(value):
    require(number(value) and value>=0,'invalid controlled resource income')
    per_tick=np.float32(np.float32(value)/np.float32(8.))
    converted=np.float32(np.float32(per_tick*np.float32(480.))+np.float32(.5))
    require(np.isfinite(converted) and 0<=converted<2**32,'HUD income uint range')
    return math.trunc(float(converted))


class PlayerView(ParentPlayerView):
    def project(self,row):
        view=super().project(row)
        hud=view['own_hud']
        hud['resources']={key:stock(hud['resources'][key]) for key in RESOURCE_NAMES}
        rates=hud['income_rates']
        # Metadata does not acquire neural admission through a deep copy.
        hud['income_rates']={key:income(rates[key]) for key in RESOURCE_NAMES if key in rates}
        hud['income_units']='displayed_integer_per_minute'
        # The ordinary elapsed-time text has whole seconds. Exact ticks remain
        # binding metadata for causality and reward accounting, not HUD facts.
        hud['game_time']=math.floor(hud['game_time'])
        population=hud['population']
        for key in ('used','cap'):
            if population.get(key) is not None:
                require(number(population[key]) and population[key]>=0,'invalid HUD population')
                population[key]=math.trunc(population[key])
        cp=view['own_commander'].get('command_points')
        if cp is not None:
            require(number(cp) and cp>=0,'invalid HUD command points')
            view['own_commander']['command_points']=math.trunc(cp)
        return view
