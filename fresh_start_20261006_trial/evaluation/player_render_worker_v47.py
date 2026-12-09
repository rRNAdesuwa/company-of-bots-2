"""Owned continuous render archive and causal perception worker.

The native ring is acknowledged only after a frame is archived and encoded.
This applies explicit display backpressure instead of dropping information.
Only the normal player's rendered buffer is read, never a simulation field.
"""
from pathlib import Path
import ctypes, hashlib, json, os, subprocess, sys, time
import numpy as np
import psutil
from .player_render_history_v26 import HistoryReader, rgb_frame, atomic_json
from .player_visible_text_v41 import canonical, sha


class DeferredReader(HistoryReader):
    def acknowledge(self):
        if not hasattr(self, 'deferred'):
            super().acknowledge()

    def commit(self, sequence):
        if not self.baseline <= sequence <= self.last:
            raise ValueError('invalid display acknowledgement')
        ctypes.c_uint32.from_address(self.ptr+28).value=sequence


class RenderPerceptionProcess:
    def __init__(self,pid,create_time,executable,executable_sha256,output,checkpoint,qa,qa_sha256):
        self.output=Path(output).resolve(); self.root=self.output/'render_memory_v47'
        self.root.mkdir(exist_ok=False); self.index=0; self.last_sequence=0; self.closed=False
        self.ready_path=self.root/'READY.json'; self.result=self.root/'RESULT.json'; self.stop=self.root/'STOP'
        config=self.root/'CONFIG.json'
        atomic_json(config,dict(pid=pid,create_time=create_time,executable=str(executable),executable_sha256=executable_sha256,
            output=str(self.output),checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),qa=str(qa),qa_sha256=qa_sha256))
        command=[sys.executable,'-B','-m','fresh_start_20261006_trial.evaluation.player_render_worker_v47',str(config)]
        with (self.root/'worker.log').open('xb') as log:
            self.process=subprocess.Popen(command,cwd=Path(__file__).resolve().parents[2],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        self.create_time=psutil.Process(self.process.pid).create_time()
        deadline=time.monotonic()+30
        try:
            while not self.ready_path.exists():
                self.check()
                if time.monotonic()>deadline:raise ValueError('display perception worker not ready')
                time.sleep(.01)
        except BaseException:
            self.stop.write_text('startup failed; stop only this owned helper',encoding='utf8')
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process=psutil.Process(self.process.pid)
                if process.create_time()!=self.create_time:raise ValueError('failed helper lifetime changed')
                process.terminate();self.process.wait(timeout=5)
            raise
        self.ready=json.loads(self.ready_path.read_bytes())
        if self.ready['pid']!=self.process.pid or self.ready['create_time']!=self.create_time:
            raise ValueError('display perception worker identity differs')
        if self.ready['baseline_sequence']!=0 or self.ready['baseline_failures']!=0:
            raise ValueError('capture began before the continuous reader')

    def check(self):
        if self.result.exists():
            result=json.loads(self.result.read_bytes())
            if result['status']!='PASS':raise ValueError('display perception worker failed: '+str(result['failure']))
        if self.process.poll() is not None and not self.closed:
            raise ValueError('display perception worker exited before requested close')

    def read_after_UI(self,step):
        self.check()
        if step['render_not_before_unix_ns']-step['issued_at_unix_ns']<550000000:
            raise ValueError('UI dwell is below its verified minimum')
        request=dict(index=self.index,step=step,after_sequence=self.last_sequence,at_unix_ns=time.time_ns())
        path=self.root/f'REQUEST_{self.index:09d}.json'; reply=self.root/f'REPLY_{self.index:09d}.json'
        if path.exists() or reply.exists():raise ValueError('display request reused')
        atomic_json(path,request); deadline=time.monotonic()+10
        while not reply.exists():
            self.check()
            if time.monotonic()>deadline:raise ValueError('no fresh encoded post-dwell display; no stale fallback')
            time.sleep(.005)
        value=json.loads(reply.read_bytes()); binding=value['pixels']
        when=binding['captured_at_unix_ns']; now=time.time_ns()
        if value['request_sha256']!=sha(path) or binding['sequence']<=self.last_sequence:
            raise ValueError('display reply is not this fresh request')
        if not step['render_not_before_unix_ns']<=when<=binding['read_at_unix_ns']<=now or now-when>3_000_000_000:
            raise ValueError('post-dwell display is stale, old or future')
        from PIL import Image
        if sha(binding['path'])!=binding['file_sha256']:raise ValueError('reply PNG differs')
        with Image.open(binding['path']) as image:rgb=np.asarray(image).copy()
        if hashlib.sha256(rgb.tobytes()).hexdigest()!=binding['rgb_sha256']:raise ValueError('reply RGB differs')
        self.index+=1; self.last_sequence=binding['sequence']
        return rgb,binding

    def close(self):
        self.stop.write_text('capture disabled by original owner; drain all rendered frames',encoding='utf8')
        try:code=self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process=psutil.Process(self.process.pid)
            if process.create_time()!=self.create_time:raise ValueError('display worker lifetime changed')
            process.terminate(); self.process.wait(timeout=5)
            raise ValueError('owned display worker failed to drain')
        self.closed=True
        if not self.result.exists():raise ValueError('display worker returned without result')
        result=json.loads(self.result.read_bytes())
        if code!=0 or result['status']!='PASS':raise ValueError('display cleanup failed: '+str(result))
        return dict(result,retained_original_worker_return=code,worker_identity=self.ready,normal_close=True,
            requests_consumed=self.index,last_decision_render_sequence=self.last_sequence)


def run(config_path):
    config=json.loads(Path(config_path).read_bytes()); root=Path(config['output'])/'render_memory_v47'
    status='FAILED'; failure=None; reader=codec=None; sequence=0; request_index=0; chain='0'*64; final=None
    try:
        W=Path(__file__).resolve().parents[2]; T=W/'fresh_start_20261006_trial'
        sys.path[:0]=[str(T/'learner/recovery_v21'),str(T/'learner/recovery_v23'),str(T/'learner/bc_v2')]
        import torch
        from fresh_start_20261006_trial.learner.recovery_v21.train_round_tech import verify_pins
        from fresh_start_20261006_trial.learner.recovery_v41.player_text_policy_v41 import PlayerHistoryRewardPolicy
        from .player_render_memory_v47 import RenderMemory
        from .player_lossless_codec_v24 import WindowsBufferCodec
        if sha(config['qa'])!=config['qa_sha256'] or sha(config['checkpoint'])!=config['checkpoint_sha256']:
            raise ValueError('continuous perception sources differ')
        qa=json.loads(Path(config['qa']).read_bytes()); verify_pins(qa['source_pins'])
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        state=torch.load(config['checkpoint'],map_location='cpu',weights_only=False);verify_pins(state['reward_source_pins'])
        model=PlayerHistoryRewardPolicy(**state['model_config']).cuda().eval(); model.load_state_dict(state['model'],strict=True)
        del state
        memory=RenderMemory(model)
        reader=DeferredReader(config['pid'],config['create_time'],config['executable'],config['executable_sha256'])
        reader.deferred=True
        if reader.baseline!=0 or reader.baseline_failures!=0:raise ValueError('nonzero display capture baseline')
        codec=WindowsBufferCodec(); previous=None;own=psutil.Process()
        atomic_json(root/'READY.json',dict(pid=own.pid,create_time=own.create_time(),argv=own.cmdline(),
            native_pid=config['pid'],native_create_time=config['create_time'],baseline_sequence=0,baseline_failures=0,
            checkpoint_sha256=config['checkpoint_sha256'],qa_sha256=config['qa_sha256']))
        stable=None;stable_at=None
        with (root/'frames.bin').open('xb') as data,(root/'contexts.bin').open('xb') as contexts,(root/'frames.jsonl').open('xb') as ledger:
            while True:
                available=reader.available()
                for raw,meta in available:
                    if meta['sequence']!=sequence+1:raise ValueError('rendered frame omitted')
                    rgb=rgb_frame(raw,meta); context,proof=memory.consume(rgb,meta)
                    if previous is None:payload=raw;kind='keyframe'
                    else:payload=np.bitwise_xor(np.frombuffer(raw,np.uint8),np.frombuffer(previous,np.uint8)).tobytes();kind='xor'
                    compressed=codec.run(payload); offset=data.tell();data.write(compressed);data.flush()
                    cxoffset=contexts.tell();contexts.write(context.tobytes());contexts.flush()
                    row=dict(meta,offset=offset,bytes=len(compressed),raw_bytes=len(raw),encoding=kind,compression='windows_xpress_buffer_v1',
                        raw_sha256=hashlib.sha256(raw).hexdigest(),compressed_sha256=hashlib.sha256(compressed).hexdigest(),
                        context_offset=cxoffset,context_bytes=context.nbytes,render_memory=proof,prior_chain_sha256=chain,
                        policy_input_only_after_neural_receipt=True)
                    chain=hashlib.sha256(canonical(row)).hexdigest();row['chain_sha256']=chain
                    ledger.write(canonical(row)+b'\n');ledger.flush();sequence=meta['sequence'];previous=raw
                    # Publication to the native ring occurs only after both
                    # durable source evidence and complete neural consumption.
                    reader.commit(sequence)
                    request_path=root/f'REQUEST_{request_index:09d}.json'
                    if request_path.exists():
                        request=json.loads(request_path.read_bytes());step=request['step']
                        if (request['index']!=request_index or request['after_sequence']>=sequence or
                            step['render_not_before_unix_ns']-step['issued_at_unix_ns']<550000000):
                            raise ValueError('invalid causal display request')
                        if meta['captured_at_unix_ns']>=max(request['at_unix_ns'],step['render_not_before_unix_ns']):
                            from PIL import Image
                            png=root/f'pixels_request_{request_index:09d}.png';Image.fromarray(rgb).save(png,compress_level=1)
                            cx=root/f'context_request_{request_index:09d}.npy';np.save(cx,context,allow_pickle=False)
                            receipt=dict(proof,path=str(root/'frames.jsonl'),data_path=str(root/'frames.bin'),
                                context_path=str(cx),context_file_sha256=sha(cx),end_chain_sha256=chain,
                                first_index=0,end_index=sequence,end_sequence=sequence,
                                native_capture_failure_baseline=0,source='normal_player_rendered_pixels_only')
                            now=time.time_ns()
                            binding=dict(sequence=sequence,width=meta['width'],height=meta['height'],format='RGB8',
                                captured_at_unix_ns=meta['captured_at_unix_ns'],read_at_unix_ns=now,
                                captured_at_unix=meta['captured_at_unix_ns']/1e9,read_at_unix=now/1e9,
                                path=str(png),file_sha256=sha(png),rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                                full_resolution=True,no_crop=True,no_downsampling=True,seqlock_verified=True,
                                normal_UI_readback=step,render_memory=receipt,
                                causal_UI_wait_receipt=dict(causal_cutoff_unix_ns=step['render_not_before_unix_ns'],
                                    actual_postdwell_frame_verified=True,rejected_frames_admitted=False,rejected_previous_frames=[]))
                            atomic_json(root/f'REPLY_{request_index:09d}.json',dict(request_sha256=sha(request_path),pixels=binding))
                            request_index+=1
                header=reader.header()
                if (root/'STOP').exists() and not available and header[4]==sequence and header[5]==header[4]+header[6]:
                    signature=tuple(header[4:7])
                    if signature!=stable:stable=signature;stable_at=time.monotonic()
                    elif time.monotonic()-stable_at>=.1:final=header;break
                else:stable=stable_at=None
                if not available:time.sleep(.001)
        if not sequence or final[6]!=0 or final[4]!=sequence:raise ValueError('continuous render stop boundary incomplete')
        if sha(config['checkpoint'])!=config['checkpoint_sha256']:raise ValueError('checkpoint changed')
        verify_pins(qa['source_pins']);status='PASS'
    except Exception as error:
        import traceback
        failure=type(error).__name__+': '+str(error);traceback.print_exc()
    finally:
        if reader is not None:reader.close()
        if codec is not None:codec.close()
        atomic_json(root/'RESULT.json',dict(schema='continuous_render_memory_worker_v47',status=status,failure=failure,
            frames=sequence,requests=request_index,finished_at=time.time(),final_native_header=final,
            complete_stopped_capture_boundary=status=='PASS',all_archived_frames_neurally_consumed=status=='PASS',
            final_chain_sha256=chain,training_eligible=False,production_released=False))
    return 0 if status=='PASS' else 2


if __name__=='__main__':raise SystemExit(run(sys.argv[1]))
