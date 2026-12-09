"""Private, lossless history of the normal player's actual rendered frames.

No simulation fields are read. Missing sequences and overwritten/torn frames
fail the candidate instead of silently omitting transient HUD information.
The start baseline is explicit: this does not claim earlier frames were seen.
"""
from pathlib import Path
import ctypes
from ctypes import wintypes
import hashlib
import json
import queue
import os
import struct
import subprocess
import sys
import threading
import time
import zlib

import numpy as np
import psutil

from .player_pixels_v23 import filetime_unix_ns

HEADER=struct.Struct('<8I')
SLOT=struct.Struct('<8I2Q4I')


class HistoryReader:
    def __init__(self,pid,create_time,executable,executable_sha256):
        p=psutil.Process(pid)
        if p.create_time()!=create_time or Path(p.exe()).resolve()!=Path(executable).resolve():
            raise ValueError('render history process identity differs')
        if hashlib.sha256(Path(p.exe()).read_bytes()).hexdigest()!=executable_sha256:
            raise ValueError('render history executable differs')
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.OpenFileMappingW.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.LPCWSTR]
        self.kernel.OpenFileMappingW.restype=wintypes.HANDLE
        self.kernel.MapViewOfFile.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.DWORD,wintypes.DWORD,ctypes.c_size_t]
        self.kernel.MapViewOfFile.restype=ctypes.c_void_p
        self.kernel.UnmapViewOfFile.argtypes=[ctypes.c_void_p]
        self.kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        self.handle=self.kernel.OpenFileMappingW(6,False,'Local\\COH2AILAB_PLAYER_HISTORY_V24_'+str(pid))
        self.ptr=None
        if not self.handle:raise ValueError('private V24 render history mapping absent')
        self.ptr=self.kernel.MapViewOfFile(self.handle,6,0,0,0)
        if not self.ptr:self.close();raise ValueError('private render history mapping failed')
        h=self.header();self.last=h[4];self.baseline=self.last;self.baseline_failures=h[6]
        self.acknowledge()
        self.started_at_unix_ns=time.time_ns()

    def header(self):
        h=HEADER.unpack(ctypes.string_at(self.ptr,HEADER.size))
        if (h[:2]!=(0x34484f43,24) or not 1<=h[2]<=16 or not 0<h[3]<=128*1024**2 or
            (h[7]!=0xffffffff and h[7]>h[4])):
            raise ValueError('unreviewed or failed V24 render history protocol')
        if hasattr(self,'baseline_failures') and h[6]!=self.baseline_failures:
            raise ValueError('native backbuffer capture failed; no silent missing-frame fallback')
        return h

    def acknowledge(self):
        # The only write is the aligned consumer sequence in this owned
        # capture mapping; no simulation or renderer data is modified.
        ctypes.c_uint32.from_address(self.ptr+28).value=self.last

    def available(self):
        h=self.header();head=h[4]
        if head<self.last or head-self.last>h[2]:
            raise ValueError('render history overrun or sequence reversal; no dropped-frame fallback')
        result=[]
        for seq in range(self.last+1,head+1):
            offset=HEADER.size+((seq-1)%h[2])*(SLOT.size+h[3])
            before=ctypes.string_at(self.ptr+offset,SLOT.size);s=SLOT.unpack(before)
            if s[0]!=seq:raise ValueError('render history overwritten frame')
            if s[1]&1:return result  # unpublished slot; next poll retries it
            if (s[7]!=1 or not 1<=s[2]<=16384 or not 1<=s[3]<=16384 or
                s[4]<s[2]*4 or s[5] not in (0,1) or s[6]!=s[4]*s[3] or s[6]>h[3]):
                raise ValueError('render history dimensions, format or completeness differ')
            raw=ctypes.string_at(self.ptr+offset+SLOT.size,s[6])
            after=ctypes.string_at(self.ptr+offset,SLOT.size)
            if before!=after:raise ValueError('render history overwritten during copy')
            when=filetime_unix_ns(s[8]);now=time.time_ns()
            if not 0<when<=now:raise ValueError('render history future timestamp')
            result.append((raw,dict(sequence=seq,width=s[2],height=s[3],stride=s[4],format=s[5],
                captured_at_unix_ns=when,read_at_unix_ns=now,seqlock_verified=True,
                publication_backpressure_wall_ms=s[10])))
            self.last=seq
            self.acknowledge()
        return result

    def close(self):
        if self.ptr:
            ctypes.c_uint32.from_address(self.ptr+28).value=0xffffffff
            self.kernel.UnmapViewOfFile(self.ptr);self.ptr=None
        if self.handle:self.kernel.CloseHandle(self.handle);self.handle=None


def rgb_frame(raw,meta):
    rgba=np.frombuffer(raw,np.uint8).reshape(meta['height'],meta['stride'])[:,:meta['width']*4].reshape(meta['height'],meta['width'],4)
    return np.ascontiguousarray(rgba[:,:,[2,1,0] if meta['format']==0 else [0,1,2]])


class RenderHistory:
    def __init__(self,reader,output):
        self.reader=reader
        self.root=Path(output).resolve()/'render_history_v24';self.root.mkdir(exist_ok=False)
        self.path=self.root/'frames.jsonl';self.data_path=self.root/'frames.bin'
        self.stop_event=threading.Event();self.work=queue.Queue(maxsize=16)
        self.error=None;self.rows=[];self.lock=threading.Lock();self.last_consumed=0
        self.error_lock=threading.Lock();self.failure_events=[]
        self.writer_phase='starting';self.writer_phase_started=time.monotonic();self.writer_sequence=None
        self.chain='0'*64
        self.started_at_unix_ns=time.time_ns()
        self.writer=threading.Thread(target=self._store,name='player-render-history-storage',daemon=True)
        self.collector=threading.Thread(target=self._collect,name='player-render-history-reader',daemon=True)
        self.writer.start();self.collector.start()

    def _record_error(self,error):
        with self.error_lock:
            self.failure_events.append(dict(at=time.time(),type=type(error).__name__,message=str(error),
                writer_phase=self.writer_phase,writer_sequence=self.writer_sequence,
                writer_phase_elapsed=time.monotonic()-self.writer_phase_started,queue_size=self.work.qsize()))
            if self.error is None:self.error=error

    def _phase(self,name,sequence=None):
        self.writer_phase=name;self.writer_sequence=sequence;self.writer_phase_started=time.monotonic()

    def failure_context(self):
        return dict(first_failure_retained=True,events=self.failure_events,
            writer_phase=self.writer_phase,writer_sequence=self.writer_sequence,
            writer_phase_elapsed=time.monotonic()-self.writer_phase_started,
            queue_size=self.work.qsize(),writer_alive=self.writer.is_alive(),collector_alive=self.collector.is_alive(),
            committed_frames=len(self.rows),last_reader_sequence=self.reader.last)

    def _collect(self):
        try:
            while not self.stop_event.is_set():
                for item in self.reader.available():self.work.put(item,timeout=5)
                self.stop_event.wait(.001)
            for item in self.reader.available():self.work.put(item,timeout=5)
        except Exception as error:self._record_error(error)
        finally:
            try:self.work.put(None,timeout=2)
            except queue.Full:self._record_error(ValueError('render history storage queue failed'))

    def _store(self):
        try:
            from .player_lossless_codec_v24 import WindowsBufferCodec
            codec=WindowsBufferCodec()
            previous=None
            with self.data_path.open('xb') as data,self.path.open('xb') as ledger:
                while True:
                    item=self.work.get()
                    if item is None:break
                    raw,meta=item;self._phase('delta_and_compress',meta['sequence']);start=data.tell();processing_started=time.perf_counter_ns()
                    if previous is not None and len(previous)==len(raw):
                        payload=np.bitwise_xor(np.frombuffer(raw,np.uint8),np.frombuffer(previous,np.uint8)).tobytes();kind='xor'
                    else:payload=raw;kind='keyframe'
                    compressed=codec.run(payload);self._phase('archive_data_write_and_flush',meta['sequence']);data.write(compressed);data.flush()
                    self._phase('hash_and_manifest',meta['sequence'])
                    row=dict(meta,offset=start,bytes=len(compressed),raw_bytes=len(raw),encoding=kind,
                        compression='windows_xpress_buffer_v1',
                        raw_sha256=hashlib.sha256(raw).hexdigest(),compressed_sha256=hashlib.sha256(compressed).hexdigest(),
                        prior_chain_sha256=self.chain,policy_input_only_after_neural_receipt=True)
                    row['archive_processing_wall_ns']=time.perf_counter_ns()-processing_started
                    canonical=json.dumps(row,sort_keys=True,separators=(',',':')).encode()
                    self.chain=hashlib.sha256(canonical).hexdigest();row['chain_sha256']=self.chain
                    ledger.write(json.dumps(row,separators=(',',':')).encode()+b'\n');ledger.flush()
                    with self.lock:self.rows.append(row)
                    previous=raw;self._phase('queue_wait')
            codec.close()
        except Exception as error:self._record_error(error)

    def check(self):
        if self.error is not None:raise ValueError('continuous player-render capture failed: '+str(self.error)) from self.error

    def take(self):
        self.check()
        with self.lock:
            end=len(self.rows);rows=self.rows[self.last_consumed:end]
        if not rows:raise ValueError('no new committed player render history')
        receipt=dict(schema='causal_player_render_history_slice_v24',path=str(self.path),data_path=str(self.data_path),
            first_index=self.last_consumed,end_index=end,frames=len(rows),
            baseline_sequence=self.reader.baseline,start_sequence=rows[0]['sequence'],end_sequence=rows[-1]['sequence'],
            end_chain_sha256=rows[-1]['chain_sha256'],captured_through_unix_ns=rows[-1]['captured_at_unix_ns'],
            no_dropped_frames=True,no_resize=True,normal_player_render_source=True)
        receipt['native_capture_failure_baseline']=self.reader.baseline_failures
        self.last_consumed=end
        return receipt

    def close(self):
        self.stop_event.set();self.collector.join(3);self.writer.join(3)
        if self.collector.is_alive() or self.writer.is_alive():self._record_error(ValueError('render history worker did not finish'))
        try:header=self.reader.header()
        finally:self.reader.close()
        self.check()
        if header[4]!=self.reader.last or header[5]!=header[4]+header[6]:
            raise ValueError('capture stop boundary has unarchived or in-flight frames')
        return dict(path=str(self.path),data_path=str(self.data_path),frames=len(self.rows),
            start_baseline_sequence=self.reader.baseline,final_sequence=self.reader.last,
            observations_consumed_frames=self.last_consumed,chain_sha256=self.chain,
            native_capture_attempts=header[5],native_capture_failure_baseline=self.reader.baseline_failures,
            native_capture_failures_at_stop=header[6],
            native_final_sequence=header[4],complete_stopped_capture_boundary=True,
            no_dropped_frames=True,training_eligible=False,production_released=False)


def atomic_json(path,value):
    path=Path(path);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf8');os.replace(temp,path)


class RenderHistoryProcess:
    """Keep rendering independent of imports, encoding and the inference GIL."""
    def __init__(self,pid,create_time,executable,executable_sha256,output):
        self.output=Path(output).resolve();self.root=self.output/'render_history_v24'
        self.ready_path=self.output/'RENDER_HISTORY_WORKER_READY.json'
        self.report_path=self.output/'RENDER_HISTORY_WORKER_RESULT.json'
        self.stop_path=self.output/'RENDER_HISTORY_WORKER_STOP'
        config=self.output/'RENDER_HISTORY_WORKER_INPUT.json'
        atomic_json(config,dict(pid=pid,create_time=create_time,executable=str(executable),
            executable_sha256=executable_sha256,output=str(self.output)))
        command=[sys.executable,'-B','-m','fresh_start_20261006_trial.evaluation.player_render_history_v26',str(config)]
        with (self.output/'render_history_worker.log').open('xb') as log:
            self.process=subprocess.Popen(command,cwd=Path(__file__).resolve().parents[2],
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        self.worker_create_time=psutil.Process(self.process.pid).create_time()
        self.offset=0;self.rows=[];self.last_consumed=0
        deadline=time.monotonic()+10
        while not self.ready_path.exists():
            self.check()
            if time.monotonic()>deadline:raise ValueError('render history worker did not become ready')
            time.sleep(.01)
        self.ready=json.loads(self.ready_path.read_bytes())
        if self.ready['pid']!=self.process.pid or self.ready['create_time']!=self.worker_create_time:
            raise ValueError('render history worker identity differs')
        if self.ready['baseline_sequence']!=0 or self.ready['baseline_failures']!=0:
            raise ValueError('private render capture began before collector registration')

    def check(self):
        if self.report_path.exists():
            result=json.loads(self.report_path.read_bytes())
            if result['status']!='PASS':raise ValueError('independent render history failed: '+result.get('failure','unknown'))
        if self.process.poll() is not None and not self.report_path.exists():
            raise ValueError('independent render history worker exited without a result')

    def take(self):
        self.check()
        with (self.root/'frames.jsonl').open('rb') as stream:
            stream.seek(self.offset)
            while True:
                start=stream.tell();line=stream.readline()
                if not line.endswith(b'\n'):break
                row=json.loads(line)
                expected=self.ready['baseline_sequence']+len(self.rows)+1
                if row['sequence']!=expected:raise ValueError('independent history manifest has a sequence gap')
                self.rows.append(row);self.offset=stream.tell()
        end=len(self.rows);selected=self.rows[self.last_consumed:end]
        if not selected:raise ValueError('no new independently committed render history')
        result=dict(schema='causal_player_render_history_slice_v24',path=str(self.root/'frames.jsonl'),
            data_path=str(self.root/'frames.bin'),first_index=self.last_consumed,end_index=end,frames=len(selected),
            baseline_sequence=self.ready['baseline_sequence'],start_sequence=selected[0]['sequence'],end_sequence=selected[-1]['sequence'],
            end_chain_sha256=selected[-1]['chain_sha256'],captured_through_unix_ns=selected[-1]['captured_at_unix_ns'],
            native_capture_failure_baseline=self.ready['baseline_failures'],
            worker_identity=dict(pid=self.process.pid,create_time=self.worker_create_time),
            no_dropped_frames=True,no_resize=True,normal_player_render_source=True)
        self.last_consumed=end;return result

    def close(self):
        self.stop_path.write_text('stop own private rendering collector',encoding='utf8')
        try:self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p=psutil.Process(self.process.pid)
            if p.create_time()==self.worker_create_time:p.terminate();self.process.wait(timeout=5)
            raise ValueError('own private history worker exceeded cleanup deadline')
        self.check();result=json.loads(self.report_path.read_bytes())
        if self.process.returncode!=0:raise ValueError('render history retained worker return was nonzero')
        return dict(result,retained_worker_return=self.process.returncode,worker_cleanup_confirmed=True,
            observations_consumed_frames=self.last_consumed)


def collect_process(config_path):
    config=json.loads(Path(config_path).read_bytes());output=Path(config['output'])
    history=None;status='FAILED';failure=None;context=None
    try:
        reader=HistoryReader(config['pid'],config['create_time'],config['executable'],config['executable_sha256'])
        history=RenderHistory(reader,output)
        own=psutil.Process()
        atomic_json(output/'RENDER_HISTORY_WORKER_READY.json',dict(pid=own.pid,create_time=own.create_time(),
            argv=own.cmdline(),baseline_sequence=reader.baseline,baseline_failures=reader.baseline_failures,
            baseline_at_unix_ns=reader.started_at_unix_ns))
        while not (output/'RENDER_HISTORY_WORKER_STOP').exists():history.check();time.sleep(.01)
        closed=history.close();history=None;status='PASS'
    except Exception as error:
        failure=type(error).__name__+': '+str(error);closed=None
        context=history.failure_context() if history is not None else None
    finally:
        if history is not None:
            try:history.close()
            except Exception as error:failure+='; cleanup: '+str(error)
        atomic_json(output/'RENDER_HISTORY_WORKER_RESULT.json',dict(status=status,failure=failure,
            finished_at=time.time(),capture=closed,failure_context=context,training_eligible=False,production_released=False))
    return 0 if status=='PASS' else 2


def replay_slice(receipt,state=None):
    """Reconstruct source bytes, including predecessors, before selecting a slice."""
    begin,end=receipt['first_index'],receipt['end_index'];last=None;chain='0'*64;previous=None
    index=offset=0
    if state and state.get('path')==receipt['path'] and state.get('index')==begin:
        index=begin;offset=state['offset'];last=state['last'];chain=state['chain'];previous=state['previous']
    with Path(receipt['data_path']).open('rb') as data,Path(receipt['path']).open('rb') as ledger:
        ledger.seek(offset)
        while index<end:
            line=ledger.readline()
            if not line:raise ValueError('render history missing manifest record')
            row=json.loads(line);digest=row.pop('chain_sha256')
            if row['prior_chain_sha256']!=chain or hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=digest:
                raise ValueError('render history chain differs')
            if last is not None and row['sequence']!=last+1:raise ValueError('render history missing frame')
            data.seek(row['offset']);compressed=data.read(row['bytes'])
            if hashlib.sha256(compressed).hexdigest()!=row['compressed_sha256']:raise ValueError('render history compressed payload differs')
            compression=row.get('compression','zlib')
            if compression=='zlib':raw=zlib.decompress(compressed)
            elif compression=='windows_xpress_buffer_v1':
                from .player_lossless_codec_v24 import WindowsBufferCodec
                if state is not None:
                    if '_codec' not in state:state['_codec']=WindowsBufferCodec(False)
                    codec=state['_codec']
                else:codec=WindowsBufferCodec(False)
                try:raw=codec.run(compressed,row['raw_bytes'])
                finally:
                    if state is None:codec.close()
            else:raise ValueError('unreviewed render compression')
            if row['encoding']=='xor':
                if previous is None or len(raw)!=len(previous):raise ValueError('render history predecessor absent')
                raw=np.bitwise_xor(np.frombuffer(raw,np.uint8),np.frombuffer(previous,np.uint8)).tobytes()
            elif row['encoding']!='keyframe':raise ValueError('unreviewed render history codec')
            if len(raw)!=row['raw_bytes'] or hashlib.sha256(raw).hexdigest()!=row['raw_sha256']:
                raise ValueError('render history source bytes differ')
            previous=raw;last=row['sequence'];chain=digest
            include=index>=begin;index+=1
            if state is not None:state.update(path=receipt['path'],index=index,offset=ledger.tell(),last=last,chain=chain,previous=previous)
            if include:yield rgb_frame(raw,row),dict(row,chain_sha256=digest)
    if index<end or chain!=receipt['end_chain_sha256'] or last!=receipt['end_sequence']:
        raise ValueError('render history slice boundary differs')


def history_domains(receipt,previous_rgb=None,decoder=None):
    """Encode first RGB in full, then every changed seven-pixel group exactly.

This is temporal lossless change encoding, not image resizing or OCR. Each
selected group retains its complete RGB values and original coordinates.
"""
    frames=channels=groups=0
    for rgb,meta in replay_slice(receipt,decoder):
        flat=rgb.reshape(-1);n=(len(flat)+20)//21
        padded=np.zeros(n*21,np.uint8);padded[:len(flat)]=flat
        if previous_rgb is None or previous_rgb.shape!=rgb.shape:
            selected=np.arange(n,dtype=np.int64)
        else:
            changed=(previous_rgb.reshape(-1)!=rgb.reshape(-1))
            mask=np.zeros(n*21,bool);mask[:len(changed)]=changed
            selected=np.flatnonzero(mask.reshape(-1,21).any(-1))
        rows=np.zeros((len(selected),24),np.float32)
        rows[:,:21]=padded.reshape(n,21)[selected].astype(np.float32)/255
        start=selected*7
        rows[:,21]=(start%rgb.shape[1])/rgb.shape[1]
        rows[:,22]=(start//rgb.shape[1])/rgb.shape[0]
        ids=(1+(selected.astype(np.uint64)*2654435761+rgb.shape[0]*65537+rgb.shape[1])%65535).astype(np.int64)
        # One visible historical time reference per frame, including frames
        # with unchanged pixels. No native world tick or hidden events added.
        age=(receipt['captured_through_unix_ns']-meta['captured_at_unix_ns'])/1e9
        rows[:,23]=1/(1+age)
        stamp=np.zeros((1,24),np.float32);stamp[0,21:]=(rgb.shape[1]/16384,rgb.shape[0]/16384,1/(1+age))
        frames+=1;channels+=rgb.size;groups+=len(selected);previous_rgb=rgb
        yield dict(features=np.concatenate((rows,stamp)),blueprints=np.concatenate((ids,np.asarray([65535],np.int64)))),meta,rgb
    if frames!=receipt['frames']:raise ValueError('render history frame count differs')


def compile_history(receipt,previous_rgb=None):
    parts=[];ids=[];frames=channels=groups=0
    for domain,meta,rgb in history_domains(receipt,previous_rgb):
        parts.append(domain['features']);ids.append(domain['blueprints'])
        frames+=1;channels+=rgb.size;groups+=len(domain['blueprints'])-1;previous_rgb=rgb
    return dict(features=np.concatenate(parts),blueprints=np.concatenate(ids)),dict(
        frames=frames,source_rgb_channels=channels,changed_or_initial_groups=groups,
        frame_time_tokens=frames,dropped_changed_groups=0,end_chain_sha256=receipt['end_chain_sha256'],
        lossless_temporal_change_encoding=True),previous_rgb


if __name__=='__main__':raise SystemExit(collect_process(sys.argv[1]))
