"""Exclude unrendered individual heading while a squad occupies a holder.

Known own orders and host position remain available. No guessed heading is
substituted. This successor is not published or substituted into a live probe.
"""
from .player_objectives_v27 import PlayerView as ParentPlayerView


class PlayerView(ParentPlayerView):
    def project(self, row):
        view = super().project(row)
        for status in view['own_ui_status']:
            if status.get('in_building') is True or status.get('in_vehicle') is True:
                status.pop('heading', None)
        return view
