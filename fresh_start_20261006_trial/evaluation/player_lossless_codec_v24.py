"""OS-provided lossless buffer codec; no change to the Python environment.

Reviewed API: https://learn.microsoft.com/en-us/windows/win32/api/compressapi/nf-compressapi-createcompressor
XPRESS buffer mode keeps size metadata; decoding still binds the source SHA.
"""
import ctypes
from ctypes import wintypes


class WindowsBufferCodec:
    def __init__(self,compress=True):
        self.dll=ctypes.WinDLL('Cabinet',use_last_error=True)
        self.handle=wintypes.HANDLE();self.compressing=compress
        create=self.dll.CreateCompressor if compress else self.dll.CreateDecompressor
        create.argtypes=[wintypes.DWORD,ctypes.c_void_p,ctypes.POINTER(wintypes.HANDLE)]
        create.restype=wintypes.BOOL
        if not create(3,None,ctypes.byref(self.handle)):raise ctypes.WinError(ctypes.get_last_error())
        self.operation=self.dll.Compress if compress else self.dll.Decompress
        self.operation.argtypes=[wintypes.HANDLE,ctypes.c_void_p,ctypes.c_size_t,
            ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_size_t)]
        self.operation.restype=wintypes.BOOL
        self.buffer=None;self.capacity=0

    def run(self,source,expected_size=None):
        capacity=len(source)*2+8192 if self.compressing else expected_size
        if not capacity or capacity>256*1024**2:raise ValueError('codec output size outside retained source bound')
        if capacity>self.capacity:self.buffer=ctypes.create_string_buffer(capacity);self.capacity=capacity
        written=ctypes.c_size_t()
        if not self.operation(self.handle,ctypes.c_char_p(source),len(source),self.buffer,self.capacity,ctypes.byref(written)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.compressing and written.value!=expected_size:raise ValueError('decompressed source length differs')
        return ctypes.string_at(self.buffer,written.value)

    def close(self):
        if self.handle:
            close=self.dll.CloseCompressor if self.compressing else self.dll.CloseDecompressor
            close.argtypes=[wintypes.HANDLE];close.restype=wintypes.BOOL
            close(self.handle);self.handle=None

    def __del__(self):
        if hasattr(self,'handle'):self.close()
