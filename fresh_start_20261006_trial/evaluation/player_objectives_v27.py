"""Public HUD objective counts, derived only from admitted minimap ownership."""
from .player_view_v23 import PlayerView as ParentPlayerView, require

KINDS=('victory','territory','fuel','munition')

def objective_control(view):
    vp=view['own_hud']['public_vp']
    team=vp.get('own_team_id')
    team_known=vp.get('own_team_available') is True and team is not None
    result={}
    for kind in KINDS:
        points=[p for p in view['public_map_points'] if p['kind']==kind]
        counts=dict(own_team=0,opposing_team=0,neutral=0,unknown=0)
        for point in points:
            if point.get('current_ownership_available') is not True:
                counts['unknown']+=1
            elif point.get('current_team_id') is None:
                counts['neutral']+=1
            elif not team_known:
                counts['unknown']+=1
            else:
                counts['own_team' if point['current_team_id']==team else 'opposing_team']+=1
        complete=counts['unknown']==0
        result[kind]=dict(total_public_locations=len(points),known_held_counts=counts,
            ownership_complete=complete,
            held_difference=counts['own_team']-counts['opposing_team'] if complete else None)
    require(result['victory']['total_public_locations']==3,'all three authored VP required')
    # VP ticket bleed is not a >=2-point Boolean. In particular 1:0 and 1:1
    # differ. Supply the actual public counts/difference, not an invented rule.
    return result

class PlayerView(ParentPlayerView):
    def project(self,row):
        view=super().project(row)
        view['own_hud']['objective_control']=objective_control(view)
        return view
