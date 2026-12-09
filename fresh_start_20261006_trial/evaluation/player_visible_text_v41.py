"""Text perception of actual normal-player pixels, never a game property tap.

OCR is a lossy perception channel, not an authoritative value for game rules.
The complete RGB remains required. Recognition cannot reveal unopened menus,
offscreen changes, invisible labels, or an exact underlying numeric value.
"""
from pathlib import Path
import hashlib,json,math,queue,subprocess,threading,time
import psutil

WORKER=Path(__file__).with_name('player_visible_text_worker_v41.ps1')
POWERSHELL=Path('C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')


def validate_result(value,request):
    assert value['schema']=='player_visible_text_result_v41'
    assert value['request_id']==request['request_id'] and value['image_sha256']==request['sha256']
    assert value['source']=='actual_recorded_player_RGB_only' and value['no_resize'] is True and value['no_game_state_reads'] is True
    assert (value['width'],value['height'],value['language'])==(request['width'],request['height'],request['language'])
    assert type(value['lines']) is list
    for line in value['lines']:
        assert set(line)=={'text','words'} and type(line['text']) is str and type(line['words']) is list
        for word in line['words']:
            assert set(word)=={'text','rectangle'} and type(word['text']) is str
            r=word['rectangle'];assert type(r) is list and len(r)==4
            assert all(type(n) in (int,float) and math.isfinite(n) for n in r)
            x,y,w,h=r;assert 0<=x<=value['width'] and 0<=y<=value['height'] and w>0 and h>0
            assert x+w<=value['width']+1 and y+h<=value['height']+1
    angle=value['text_angle'];assert angle is None or type(angle) in (int,float) and math.isfinite(angle)
    return value


def neural_facts(value):
    """Only recognition content/locations; no paths, hashes, timing or IDs."""
    return dict(kind='actual_screen_text_perception',language=value['language'],
        recognition_is_not_authoritative_game_state=True,
        text_angle=value['text_angle'],
        lines=[dict(text=line['text'],words=[dict(text=word['text'],
            rectangle=[float(v) for v in word['rectangle']]) for word in line['words']])
            for line in value['lines']])


class VisibleTextReader:
    def __init__(self,language='en-US',*,timeout=10):
        assert language=='en-US','Only the verified ordinary English display is currently qualified'
        self.language=language;self.timeout=timeout;self.index=0;self.closed=False
        self.queue=queue.Queue();self.error=[]
        self.process=subprocess.Popen([str(POWERSHELL),'-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass',
            '-File',str(WORKER),'-LanguageTag',language],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW,bufsize=1)
        def drain():
            for line in self.process.stdout:self.queue.put(line)
            self.queue.put(None)
        def errors():
            for line in self.process.stderr:self.error.append(line)
        self.stdout_thread=threading.Thread(target=drain,daemon=True);self.stdout_thread.start()
        self.stderr_thread=threading.Thread(target=errors,daemon=True);self.stderr_thread.start()
        process=psutil.Process(self.process.pid)
        self.identity=dict(pid=process.pid,create_time=process.create_time(),argv=process.cmdline(),
            executable=process.exe(),executable_sha256=sha(process.exe()),worker=str(WORKER),worker_sha256=sha(WORKER))
        try:
            self.ready=self._read()
            assert self.ready['schema']=='player_visible_text_worker_v41' and self.ready['status']=='READY'
            assert self.ready['language']==language
            self.runtime_files={m.path:sha(m.path) for m in process.memory_maps()
                if 'windows.media.ocr' in m.path.lower() and Path(m.path).is_file()}
            assert self.runtime_files,'OCR implementation is not bound to an actual loaded binary'
        except BaseException:
            self._abort()
            raise

    def _verify_identity(self):
        process=psutil.Process(self.process.pid)
        assert process.create_time()==self.identity['create_time'] and process.cmdline()==self.identity['argv']
        assert str(Path(process.exe()).resolve()).lower()==str(Path(self.identity['executable']).resolve()).lower()
        assert sha(WORKER)==self.identity['worker_sha256']

    def _abort(self):
        """EOF then exact owned-child cleanup; never kill by name or touch a game."""
        self.closed=True
        try:self.process.stdin.close()
        except (OSError,ValueError):pass
        try:code=self.process.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            self._verify_identity()
            self.process.terminate()
            code=self.process.wait(timeout=self.timeout)
        self.stdout_thread.join(1);self.stderr_thread.join(1)
        self.cleanup=dict(returncode=code,requests=self.index,identity=self.identity,
            original_worker_return_retained=True,normal_close=False)

    def _read(self):
        try:line=self.queue.get(timeout=self.timeout)
        except queue.Empty:raise RuntimeError('Player text worker timeout; no empty-result fallback')
        if line is None:
            self.process.wait(timeout=10);self.stderr_thread.join(1)
            raise RuntimeError('Player text worker exited: '+''.join(self.error)[-4000:])
        return json.loads(line)

    def recognize(self,pixels):
        assert not self.closed
        self._verify_identity()
        path=Path(pixels['path']).resolve()
        assert path.suffix.lower()=='.png' and path.name.startswith('pixels_')
        assert all(pixels[k] is True for k in ('full_resolution','no_crop','no_downsampling','seqlock_verified'))
        assert sha(path)==pixels['file_sha256']
        assert max(pixels['width'],pixels['height'])<=self.ready['maximum_image_dimension']
        request=dict(schema='player_visible_text_request_v41',operation='recognize',request_id=self.index,
            path=str(path),sha256=pixels['file_sha256'],width=pixels['width'],height=pixels['height'],language=self.language)
        start=time.perf_counter_ns();self.process.stdin.write(canonical(request).decode()+'\n');self.process.stdin.flush()
        result=validate_result(self._read(),request)
        assert sha(path)==pixels['file_sha256']
        self.index+=1
        return result,dict(schema='player_visible_text_receipt_v41',input_png_sha256=pixels['file_sha256'],
            input_rgb_sha256=pixels['rgb_sha256'],result_sha256=hashlib.sha256(canonical(result)).hexdigest(),
            words=sum(len(line['words']) for line in result['lines']),lines=len(result['lines']),
            wall_ns=time.perf_counter_ns()-start,worker_sha256=sha(WORKER),
            worker_identity=self.identity,runtime_files=self.runtime_files,
            source_is_recorded_normal_player_pixels_only=True,game_property_getters_used=False,
            recognition_errors_possible=True,complete_RGB_still_required=True)

    def close(self):
        if self.closed:return self.cleanup
        try:
            self._verify_identity()
            self.process.stdin.write('{"operation":"close"}\n');self.process.stdin.flush()
            final=self._read();assert final==dict(schema='player_visible_text_worker_v41',status='CLOSED')
            code=self.process.wait(timeout=self.timeout)
            self.stdout_thread.join(1);self.stderr_thread.join(1)
            assert code==0, ''.join(self.error)[-4000:]
            assert sha(self.identity['executable'])==self.identity['executable_sha256']
            assert all(sha(p)==s for p,s in self.runtime_files.items())
            self.closed=True
            self.cleanup=dict(returncode=code,requests=self.index,identity=self.identity,
                runtime_files=self.runtime_files,original_worker_return_retained=True,normal_close=True)
            return self.cleanup
        except BaseException:
            self._abort()
            raise

    def __enter__(self):return self
    def __exit__(self,exc_type,*args):
        if exc_type is None:self.close()
        else:
            # Preserve the original perception failure; EOF owns cleanup and
            # never touches a game process or substitutes an empty reading.
            self._abort()
