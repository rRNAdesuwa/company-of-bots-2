"""Use display signatures rather than hidden variant names in semantic input."""
import json
from .player_view_held_v31 import PlayerView as ParentPlayerView
from .player_display_identity_v32 import canonicalize


class PlayerView(ParentPlayerView):
    def project(self, row):
        view = canonicalize(super().project(row))
        # Multiple internal aliases of one display must not increase the
        # number of description entries available to the network.
        descriptions = {json.dumps(v, sort_keys=True, separators=(',', ':'))
                        for v in view['public_display_templates']}
        view['public_display_templates'] = [json.loads(v) for v in sorted(descriptions)]
        return view
