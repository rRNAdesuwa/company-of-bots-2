"""Compress only new raw evidence files/directories, never game assets."""
from pathlib import Path
import ctypes
import json
import subprocess
import time

kernel=ctypes.WinDLL('kernel32',use_last_error=True)
kernel.GetFileAttributesW.argtypes=[ctypes.c_wchar_p]
kernel.GetFileAttributesW.restype=ctypes.c_uint32

def compressed(path):
    flags=kernel.GetFileAttributesW(str(Path(path).resolve()))
    if flags==0xffffffff:raise ctypes.WinError(ctypes.get_last_error())
    return bool(flags&0x800)

def mark(path):
    path=Path(path).resolve()
    result=subprocess.run(['compact.exe','/C','/Q',str(path)],capture_output=True,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode or not compressed(path):
        raise RuntimeError('cannot enable transparent compression on new raw path: '+str(path))

def prepare(output):
    output=Path(output)
    if output.exists():raise ValueError('compression preparation requires unused episode directory')
    output.mkdir(parents=True)
    # Native traces and sampler files are subsequently created in these exact
    # directories. Inheritance applies only here, not to physical_instance.
    for name in ('native_logs','episode_0001'):
        folder=output/name;folder.mkdir();mark(folder)
    callbacks=output/'CALLBACKS_V90.jsonl'
    with callbacks.open('xb'):pass
    mark(callbacks)
    receipt=dict(at=time.time(),schema='new_raw_ntfs_compression_v1',
        compressed_directories=['native_logs','episode_0001'],
        compressed_files=['CALLBACKS_V90.jsonl'],game_assets_compressed=False,
        logical_bytes_and_paths_unchanged=True,no_deletion=True)
    (output/'RAW_STORAGE.json').write_text(json.dumps(receipt),encoding='utf-8')
    return receipt
