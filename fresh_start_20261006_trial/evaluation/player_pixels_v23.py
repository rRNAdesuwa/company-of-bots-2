"""Exact controlled-player backbuffer bytes; V23 seqlock only, no resizing.

This does not certify whose camera is being rendered. The normal human role,
standard FOW and absence of spectator/debug overlays require separate native
evidence. Missing/stale/torn pixels are rejected rather than zero-filled.
"""
import ctypes
from ctypes import wintypes
import hashlib
import struct
import time
import numpy as np
import psutil

HEADER=struct.Struct('<10I2Q18I')
SLOT=struct.Struct('<8I')
WINDOWS_EPOCH=11644473600


def filetime_unix_ns(value):
    # Subtract while still integer. Dividing the 1601 epoch first and then
    # subtracting 11.6 billion seconds loses microseconds and can put a frame
    # falsely in the future. The native writer publishes FILETIME ticks.
    return (value-WINDOWS_EPOCH*10_000_000)*100


class PlayerFrameReader:
    def __init__(self,pid,create_time,executable,executable_sha256):
        self.pid=pid;self.create_time=create_time;self.executable=str(executable)
        p=psutil.Process(pid)
        if abs(p.create_time()-create_time)>1e-5 or p.exe().lower()!=self.executable.lower():
            raise ValueError('pixel process identity mismatch')
        from pathlib import Path
        if hashlib.sha256(Path(p.exe()).read_bytes()).hexdigest()!=executable_sha256:
            raise ValueError('pixel executable SHA mismatch')
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.OpenFileMappingW.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.LPCWSTR]
        self.kernel.OpenFileMappingW.restype=wintypes.HANDLE
        self.kernel.MapViewOfFile.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.DWORD,wintypes.DWORD,ctypes.c_size_t]
        self.kernel.MapViewOfFile.restype=ctypes.c_void_p
        self.kernel.UnmapViewOfFile.argtypes=[ctypes.c_void_p]
        self.kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        self.handle=None;self.ptr=None;self.last=0;self.last_rejection=None

    def close(self):
        if self.ptr:self.kernel.UnmapViewOfFile(self.ptr);self.ptr=None
        if self.handle:self.kernel.CloseHandle(self.handle);self.handle=None

    def read(self,*,not_before_unix=0,not_before_unix_ns=None,max_age_seconds=3):
        self.last_rejection=None
        p=psutil.Process(self.pid)
        if not_before_unix_ns is not None and type(not_before_unix_ns) is not int:
            raise ValueError('pixel causal cutoff must be integer nanoseconds')
        causal_cutoff=int(not_before_unix*1e9) if not_before_unix_ns is None else not_before_unix_ns
        if abs(p.create_time()-self.create_time)>1e-5:raise ValueError('pixel PID reused')
        if self.ptr is None:
            self.handle=self.kernel.OpenFileMappingW(4,False,'Local\\COH2AILAB_PLAYER_FRAME_V23_'+str(self.pid))
            if not self.handle:raise ValueError('V23 pixel mapping unavailable')
            self.ptr=self.kernel.MapViewOfFile(self.handle,4,0,0,0)
            if not self.ptr:self.close();raise ValueError('V23 pixel mapping failed')
        # A full-size native copy spans multiple render-thread scheduling
        # slices. Twelve immediate reads can all observe the same odd epoch.
        # Yield between attempts, with a wall-time bound; only an unchanged
        # committed epoch may be admitted. Never reuse the previous frame.
        deadline=time.monotonic()+.5
        attempts=0
        while time.monotonic()<deadline:
            if attempts:time.sleep(.002)
            attempts+=1
            epoch=ctypes.c_uint32.from_address(self.ptr+56).value
            if epoch&1:continue
            header_bytes=ctypes.string_at(self.ptr,HEADER.size);h=HEADER.unpack(header_bytes)
            magic,version,slots,capacity,seq,flags,width,height,stride,fmt,qpc,unix100,*reserved=h
            if reserved[0]!=epoch or epoch&1:continue
            if magic!=0x32484f43 or version!=23 or not 1<=slots<=4 or not 0<capacity<=128*1024*1024:
                raise ValueError('unproved pixel protocol or mapping shape')
            if seq<=self.last:raise ValueError('no fresh player pixels')
            if not 1<=width<=16384 or not 1<=height<=16384 or stride<width*4 or stride*height>capacity or fmt not in (0,1):
                raise ValueError('pixel dimensions/format/truncation rejected')
            offset=HEADER.size+((seq-1)%slots)*(SLOT.size+capacity)
            meta_bytes=ctypes.string_at(self.ptr+offset,SLOT.size);m=SLOT.unpack(meta_bytes)
            if m[:7]!=(seq,1,width,height,stride,fmt,stride*height):continue
            raw=ctypes.string_at(self.ptr+offset+SLOT.size,m[6])
            # Read epoch again after both metadata and payload are copied. A
            # writer marks odd BEFORE touching pixels and even AFTER commit.
            after=ctypes.c_uint32.from_address(self.ptr+56).value
            if after!=epoch or after&1:continue
            if ctypes.string_at(self.ptr,HEADER.size)!=header_bytes or ctypes.string_at(self.ptr+offset,SLOT.size)!=meta_bytes:continue
            captured_ns=filetime_unix_ns(unix100);read_ns=time.time_ns()
            when=captured_ns/1e9;now=read_ns/1e9;age_ns=read_ns-captured_ns
            if captured_ns<causal_cutoff or not 0<=age_ns<=int(max_age_seconds*1e9):
                self.last_rejection=dict(sequence=seq,captured_at_unix=when,read_at_unix=now,
                    age_seconds=age_ns/1e9,captured_at_unix_ns=captured_ns,read_at_unix_ns=read_ns,
                    not_before_unix=not_before_unix,not_before_unix_ns=causal_cutoff,max_age_seconds=max_age_seconds,
                    header_hex=header_bytes.hex(),header_sha256=hashlib.sha256(header_bytes).hexdigest(),
                    reason='before_causal_cutoff' if captured_ns<causal_cutoff else 'future_clock' if age_ns<0 else 'stale',
                    admitted_to_neural_input=False)
                raise ValueError(f'stale/noncausal player pixels: age={age_ns/1e9:.9f}, sequence={seq}')
            pixels=np.frombuffer(raw,np.uint8).reshape(height,stride)[:,:width*4].reshape(height,width,4)
            rgb=pixels[:,:,[2,1,0] if fmt==0 else [0,1,2]].copy()
            self.last=seq
            return rgb,dict(sequence=seq,captured_at_unix=when,read_at_unix=now,width=width,height=height,
                captured_at_unix_ns=captured_ns,read_at_unix_ns=read_ns,
                clock_conversion='integer_FILETIME_epoch_before_scaling',
                not_before_unix_ns=causal_cutoff,
                format='RGB8',source='controlled_player_pre_present_backbuffer_v23',
                rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                full_resolution=True,no_crop=True,no_downsampling=True,seqlock_verified=True,
                coherent_read_attempts=attempts)
        self.last_rejection=dict(reason='coherent_frame_timeout',attempts=attempts,
            admitted_to_neural_input=False,no_previous_frame_fallback=True)
        raise ValueError('no coherent player frame within .5 seconds; no torn fallback')


def compile_pixels(rgb):
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('player RGB8 shape')
    if not rgb.flags.c_contiguous:rgb=np.ascontiguousarray(rgb)
    if not rgb.size:raise ValueError('empty player RGB8')
    flat=rgb.reshape(-1);n=(len(flat)+20)//21
    features=np.zeros((n,24),np.float32)
    channels=np.zeros(n*21,np.float32);channels[:len(flat)]=flat.astype(np.float32)/255
    features[:,:21]=channels.reshape(n,21)
    start=np.arange(n,dtype=np.int64)*7
    features[:,21]=(start%rgb.shape[1])/rgb.shape[1]
    features[:,22]=(start//rgb.shape[1])/rgb.shape[0]
    features[:,23]=1
    # Explicit spatial coordinates accompany each group of seven RGB pixels.
    # Every original byte enters once, including tiny HUD text/effects.
    index=np.arange(n,dtype=np.uint64)
    blueprints=(1+(index*2654435761+rgb.shape[0]*65537+rgb.shape[1])%65535).astype(np.int64)
    return dict(features=features,blueprints=blueprints),dict(original_rgb_bytes=len(flat),
        encoded_channel_values=len(flat),dropped_channel_values=0,patches=n,
        sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),no_resize_or_OCR=True,
        spatial_coordinates_in_continuous_features=True)
