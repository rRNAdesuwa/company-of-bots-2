import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import runtime_files_20261025 as staging

class Checks(unittest.TestCase):
    def test_only_research_roots_excluded_runtime_nested_names_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);module=b'[attrib:common]\nfolder=CoH2\\Attrib\narchive.01=CoH2\\Archives\\AttribArchive\n'
            (root/'RelicCoH2.module').write_bytes(module)
            names=['build/attrib/debug.rgd','audit/old.log','CoH2/Attrib/unit.rgd','CoH2/build/required.rgd','CoH2/Archives/AttribArchive.sga','mods/tuning/real.sga','steam_api64.dll']
            for name in names:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(name.encode())
            with patch.object(staging,'MODULE_SHA',hashlib.sha256(module).hexdigest()):
                found={p.relative_to(root).as_posix() for p in staging.runtime_files(root)}
            self.assertEqual(found,{'RelicCoH2.module',*names[2:]})
            self.assertTrue((root/names[0]).exists())
    def test_unknown_module_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'RelicCoH2.module').write_bytes(b'changed')
            with self.assertRaises(ValueError):list(staging.runtime_files(root))
    def test_referenced_build_root_rejected_even_if_hash_pinned(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);module=b'folder=build\\attrib';(root/'RelicCoH2.module').write_bytes(module)
            with patch.object(staging,'MODULE_SHA',hashlib.sha256(module).hexdigest()),self.assertRaises(ValueError):
                list(staging.runtime_files(root))

if __name__=='__main__':unittest.main()
