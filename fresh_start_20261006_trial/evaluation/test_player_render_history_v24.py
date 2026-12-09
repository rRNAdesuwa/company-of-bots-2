import ctypes
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
import zlib
import numpy as np

from .player_render_history_v24 import HEADER,SLOT,HistoryReader,compile_history,replay_slice
from .player_pixels_v23 import WINDOWS_EPOCH


class HistoryTests(unittest.TestCase):
    def test_windows_lossless_codec_roundtrip_and_corruption(self):
        from .player_lossless_codec_v24 import WindowsBufferCodec
        c=WindowsBufferCodec();d=WindowsBufferCodec(False)
        try:
            raw=bytes(range(256))*16000
            packed=c.run(raw);self.assertEqual(d.run(packed,len(raw)),raw)
            with self.assertRaises((OSError,ValueError)):d.run(packed[:12],len(raw))
        finally:c.close();d.close()
    def mapping(self,head=1):
        buffer=ctypes.create_string_buffer(HEADER.size+2*(SLOT.size+16))
        ptr=ctypes.addressof(buffer)
        ctypes.memmove(ptr,HEADER.pack(0x34484f43,24,2,16,head,0,0,0),HEADER.size)
        r=object.__new__(HistoryReader);r.ptr=ptr;r.last=0
        return buffer,r

    def test_complete_slot_timestamp_and_source_bytes(self):
        buffer,r=self.mapping()
        raw=bytes(range(16));when=time.time_ns()//100+WINDOWS_EPOCH*10_000_000
        slot=SLOT.pack(1,2,2,2,8,0,16,1,when,1,0,0,0,0)
        ctypes.memmove(r.ptr+HEADER.size,slot+raw,len(slot+raw))
        rows=r.available();self.assertEqual(rows[0][0],raw);self.assertEqual(r.last,1)
        self.assertEqual(rows[0][1]['captured_at_unix_ns'],(when-WINDOWS_EPOCH*10_000_000)*100)

    def test_overrun_unknown_protocol_and_torn_slot_fail(self):
        buffer,r=self.mapping(head=3)
        with self.assertRaisesRegex(ValueError,'overrun'):r.available()
        buffer,r=self.mapping()
        ctypes.memmove(r.ptr+HEADER.size,SLOT.pack(1,1,2,2,8,0,16,0,1,1,0,0,0,0),SLOT.size)
        self.assertEqual(r.available(),[]);self.assertEqual(r.last,0)
        ctypes.c_uint32.from_address(r.ptr+4).value=23
        with self.assertRaisesRegex(ValueError,'unreviewed'):r.available()

    def test_native_capture_failure_cannot_hide_behind_continuous_sequence(self):
        buffer,r=self.mapping(head=0);r.baseline_failures=0
        ctypes.c_uint32.from_address(r.ptr+24).value=1
        with self.assertRaisesRegex(ValueError,'backbuffer capture failed'):r.available()

    def test_one_frame_flash_is_retained_with_exact_RGB_and_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);chain='0'*64;rows=[];previous=None
            # One-frame alert appears and disappears between two decisions.
            initial=np.zeros((2,7,4),np.uint8);initial[:,:,3]=255
            flash=initial.copy();flash[1,3,:3]=(10,20,230)
            with (root/'frames.bin').open('wb') as data:
                for i,frame in enumerate((initial,flash,initial)):
                    raw=frame.tobytes();payload=raw if previous is None else np.bitwise_xor(frame,previous).tobytes()
                    compressed=zlib.compress(payload,1)
                    row=dict(sequence=i+1,width=7,height=2,stride=28,format=0,captured_at_unix_ns=1000+i*100,
                        read_at_unix_ns=2000,seqlock_verified=True,offset=data.tell(),bytes=len(compressed),raw_bytes=len(raw),
                        encoding='keyframe' if previous is None else 'xor',raw_sha256=hashlib.sha256(raw).hexdigest(),
                        compressed_sha256=hashlib.sha256(compressed).hexdigest(),prior_chain_sha256=chain)
                    chain=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                    rows.append(dict(row,chain_sha256=chain));data.write(compressed);previous=frame
            (root/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
            receipt=dict(first_index=0,end_index=3,path=str(root/'frames.jsonl'),data_path=str(root/'frames.bin'),
                frames=3,end_chain_sha256=chain,end_sequence=3,captured_through_unix_ns=1200)
            decoded=list(replay_slice(receipt));self.assertEqual(len(decoded),3)
            np.testing.assert_array_equal(decoded[1][0][1,3],(230,20,10))
            domain,proof,last=compile_history(receipt)
            self.assertEqual(proof['changed_or_initial_groups'],4)
            self.assertEqual(proof['frame_time_tokens'],3)
            self.assertEqual(domain['features'].shape,(7,24))
            # Corruption is rejected even when an individual compressed record
            # is still a valid zlib stream.
            value=bytearray((root/'frames.bin').read_bytes());value[-1]^=1;(root/'frames.bin').write_bytes(value)
            with self.assertRaisesRegex(ValueError,'payload differs'):list(replay_slice(receipt))


if __name__=='__main__':unittest.main()
