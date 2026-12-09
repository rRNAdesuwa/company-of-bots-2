import unittest
from .player_graphics_v23 import restore_display,values,DISPLAY_FIELDS

def config(data):return '\n'.join('setting = "'+k+'", value = '+str(v)+',' for k,v in data.items())

class PlayerGraphicsTest(unittest.TestCase):
    def test_preserves_simulation_and_restores_normal_display(self):
        private={k:0 for k in DISPLAY_FIELDS};private.update(width=640,height=360,window=1,verticalsync=0,physics=7,snowdetail=3)
        source=dict(private,width=2560,height=1440,shadows=3,texturedetail=0,physics=999,window=0)
        result,profile=restore_display(config(private),config(source))
        self.assertEqual(values(result)['physics'],7)
        self.assertEqual(values(result)['snowdetail'],3)
        self.assertEqual(values(result)['width'],2560)
        self.assertEqual(values(result)['height'],1440)
        self.assertEqual(values(result)['window'],1)
        self.assertEqual(values(result)['shadows'],3)
    def test_rejects_compact_or_missing_display_source(self):
        data={k:0 for k in DISPLAY_FIELDS};data.update(width=640,height=360,window=1,verticalsync=0)
        with self.assertRaises(ValueError):restore_display(config(data),config(data))
        with self.assertRaises(KeyError):restore_display(config(data),config({'width':2560,'height':1440}))

if __name__=='__main__':unittest.main()
