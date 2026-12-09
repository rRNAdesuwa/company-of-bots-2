from pathlib import Path
import hashlib
import subprocess
import time
import unittest
import numpy as np
import psutil
from .player_pixels_v23 import PlayerFrameReader,compile_pixels,filetime_unix_ns,WINDOWS_EPOCH

T=Path(__file__).resolve().parents[1]


class PlayerPixelsTests(unittest.TestCase):
    def test_scheduled_native_writer_can_finish_before_coherent_read_deadline(self):
        import ctypes,threading
        from .player_pixels_v23 import HEADER,SLOT
        payload=bytes([9,17,25,255]*4)
        memory=ctypes.create_string_buffer(HEADER.size+SLOT.size+len(payload))
        pid=psutil.Process()
        reader=PlayerFrameReader.__new__(PlayerFrameReader)
        reader.pid=pid.pid;reader.create_time=pid.create_time();reader.ptr=ctypes.addressof(memory)
        reader.last=0;reader.last_rejection=None
        # Simulate a preempted native writer holding the odd epoch longer than
        # twelve immediate Python reads, then committing one complete frame.
        ctypes.c_uint32.from_address(reader.ptr+56).value=1
        def publish():
            time.sleep(.04)
            stamp=(time.time_ns()//100)+WINDOWS_EPOCH*10_000_000
            header=HEADER.pack(0x32484f43,23,1,len(payload),1,1,2,2,8,0,0,stamp,2,*([0]*17))
            meta=SLOT.pack(1,1,2,2,8,0,len(payload),0)
            ctypes.memmove(reader.ptr+HEADER.size,meta+payload,len(meta+payload))
            ctypes.memmove(reader.ptr,header,len(header))
        writer=threading.Thread(target=publish);writer.start()
        rgb,binding=reader.read(max_age_seconds=2);writer.join()
        self.assertGreater(binding['coherent_read_attempts'],12)
        self.assertTrue(np.all(rgb==[25,17,9]))
        self.assertTrue(binding['seqlock_verified'])

    def test_filetime_conversion_keeps_native_submicrosecond_order(self):
        # Actual header from the retained finite clock fixture: the old float
        # division/subtraction reported this past frame 715 ns in the future.
        import json,struct
        proof=json.loads((T.parent/'audit/player_view_20261011/PIXEL_CLOCK_FIXTURE_1791658626567406800.json').read_bytes())
        original=proof['rejections'][0]
        value=struct.unpack_from('<Q',bytes.fromhex(original['header_hex']),48)[0]
        exact=filetime_unix_ns(value)
        self.assertEqual(exact,(value-WINDOWS_EPOCH*10_000_000)*100)
        self.assertLessEqual(exact,int(original['read_at_unix']*1e9))
        self.assertGreater(original['captured_at_unix'],original['read_at_unix'])
    def test_all_full_resolution_channels_without_resize(self):
        rgb=np.arange(13*17*3,dtype=np.uint16).reshape(13,17,3).astype(np.uint8)
        d,r=compile_pixels(rgb)
        restored=np.rint(d['features'][:,:21].reshape(-1)[:rgb.size]*255).astype(np.uint8)
        self.assertTrue(np.array_equal(restored,rgb.reshape(-1)))
        self.assertEqual(r['dropped_channel_values'],0)
        self.assertTrue(r['spatial_coordinates_in_continuous_features'])
        for at in (0,100,rgb.size-1):
            changed=rgb.copy();changed.reshape(-1)[at]^=1
            other,_=compile_pixels(changed)
            self.assertFalse(np.array_equal(d['features'],other['features']))

    def test_native_seqlock_no_torn_or_truncated_publications(self):
        fixture=T/'native_player_view_candidate_v23/build/bin/Release/coh2_player_frame_check.exe'
        process=subprocess.Popen([str(fixture)],stdout=subprocess.PIPE,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
        reader=None;count=0
        try:
            self.assertEqual(int(process.stdout.readline()),process.pid)
            native=psutil.Process(process.pid)
            reader=PlayerFrameReader(process.pid,native.create_time(),str(fixture.resolve()),hashlib.sha256(fixture.read_bytes()).hexdigest())
            deadline=time.monotonic()+1.5
            while time.monotonic()<deadline:
                try:rgb,meta=reader.read(max_age_seconds=2)
                except ValueError:continue
                self.assertEqual(rgb.shape,(100,160,3))
                self.assertTrue(np.all(rgb==meta['sequence']%251),'torn native frame')
                count+=1
            self.assertGreater(count,50)
        finally:
            if reader:reader.close()
            # This is our finite fixture, never a game process.
            self.assertEqual(process.wait(timeout=10),0)
            process.stdout.close()


if __name__=='__main__':unittest.main()
