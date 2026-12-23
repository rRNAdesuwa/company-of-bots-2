"""Collect only non-identifying fields. A truncated recording cannot prove absence."""
from collections import Counter
import struct
from promoter_coh2.replay_decoder import RecDecoder


def audit(path):
    if path.stat().st_size==0:
        return {'status':'empty'}
    payload = path.read_bytes()
    records=[]
    class Reader(RecDecoder):
        def _parse_player(self):
            records.append(dict(Commander=[],Bulletin=[]))
            player = super()._parse_player()
            records[-1]['race']=player.faction
            return player

        def _parse_item(self, item_type):
            start=self.s.position()
            obj=super()._parse_item(item_type)
            if item_type in ('Commander','Bulletin'):
                data=payload[start:self.s.position()]
                code={1:None,0x109:'personal',0x216:'other'}.get(int.from_bytes(data[:2],'little'),'unknown')
                if len(data)==7 and data[:3]==b'\x06\x02\x01':
                    code=struct.unpack_from('<I',data,3)[0]
                records[-1][item_type].append(code)
            return obj

    replay=Reader(payload,command_bytes=True).parse()
    picks=[]
    for command in replay.commands:
        if command.cmd_type==99:
            tail=command.bytes[-7:]
            picks.append({'tick':command.tick,'cpu':int.from_bytes(tail[3:],'little')
                          if tail[:3]==b'\x06\x02\x01' else None})
    skills=Counter(c.entity_id for c in replay.commands if c.cmd_type==86)
    return dict(status='partial' if replay.error or replay.payload_error_count else 'decoded',
                slots=records,picks=picks,ticks=replay.duration,ability_commands=dict(skills),
                payload_errors=replay.payload_error_count)
