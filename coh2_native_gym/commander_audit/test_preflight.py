"""Pure in-memory parsers. No files or identities outside of fixtures."""
import base64
import json
import struct
import unittest
import zlib
if __package__:
    from . import preflight as pf
else:
    import preflight as pf


def block(value):
    raw=json.dumps(value).encode()+b"\0"
    packed=zlib.compress(raw)
    return struct.pack("<IH",len(raw),len(packed))+packed


class ReadOnly(unittest.TestCase):
    def setUp(self):
        self.items=[{"id":1,"itemDefinition.id":42,"locationID":0,"profileID":7}]
        self.data=struct.pack("<II",13,344)+base64.b64encode(bytes(256))+block({
            "platformAccountID":"fixture","profileID":7,
            pf.PFX+"itemLocations":[dict(locationID=3,categoryID=1002,isForMatch=1)],
            pf.PFX+"itemInstances":self.items})+block([])*5

    def test_check_every_block_and_profile(self):
        items,desc=pf.inventory(self.data,"fixture")
        self.assertEqual(desc["match_definitions"],[])
        self.assertEqual(len(desc["blocks"]),6)
        for bad in (self.data[:-1],self.data+block([]),self.data[:-len(block([]))]+block([1])):
            with self.assertRaises((ValueError,struct.error)):
                pf.inventory(bad,"fixture")
        with self.assertRaises(ValueError):
            pf.inventory(self.data,"other")

    def test_location_zero_can_be_equipped(self):
        row=dict(id="soviet",commander2=None,commander0=1,commander1=90)
        result=pf.join_slots(dict(version=18,loadouts=[row],configurations=[
            dict(id="soviet",loadouts=[dict(row,selected=True)])]),self.items,{42:("soviet","sample")})
        self.assertEqual([s["state"] for s in result["by_faction"]["soviet"]],
                         ["matched","unknown_instance","empty"])
        self.assertTrue(result["configurations"]["soviet"][0]["selected"])

    def test_no_code_or_ambiguous_syntax(self):
        for text in ("version=18 x=unsafe()", "version=18 version=19", "version=17",
                     "version=18 loadouts={", "version=18 x={1,2,3}"):
            with self.assertRaises(ValueError):
                pf.loadout_log._parse(text)

    def test_slot_suffix_not_file_order(self):
        values=[base64.b64encode(b"\x01"+n.to_bytes(8,"little")).decode() for n in (1,2,3)]
        result=pf.loadout_log._slots(dict(commander0=values[0],commander2=values[2],commander1=values[1]))
        self.assertEqual(list(result.values()),[1,2,3])
