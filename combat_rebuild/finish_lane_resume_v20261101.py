"""Resume immutable November pause outputs without copying their stored frames."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from types import FunctionType

from .compact import CompactWriter, read_frame, require, sha, write_json
from .compact_fast_v2 import convert as reference_convert
from .finish_lane_resume_v20261030 import ResumeWriter as PriorResumeWriter
from .alignment import align

MANIFEST=Path(__file__).resolve().parents[1]/'audit/conversion_pause_20261101/SAVED_PROGRESS.json'


def saved_proof(prefix, manifest=MANIFEST):
    prefix=Path(prefix).resolve()
    matches=[r for r in json.loads(Path(manifest).read_bytes())['jobs']
             if Path(r['output']).resolve()==prefix]
    require(len(matches)==1,'saved output must have exactly one pause receipt')
    proof=matches[0]
    require(proof['uncommitted_index_tail_bytes']==0 and not proof['last_frame_error'],
            'unverified pause tail requires separate recovery')
    for path,expected in proof['files'].items():
        path=Path(path).resolve()
        require(path.is_relative_to(prefix),'pause file outside saved output')
        require(path.stat().st_size==expected['bytes'] and sha(path)==expected['sha256'],
                'paused file changed: '+str(path))
    return proof


class ResumeWriter(PriorResumeWriter):
    def __init__(self,output,*,binding,raw_output,prefix,manifest=MANIFEST):
        self.prefix=Path(prefix);proof=saved_proof(prefix,manifest)
        start=json.loads((self.prefix/'START.json').read_bytes())
        require(start['binding']==binding,'saved prefix identity differs')
        require(Path(start['raw_output']).resolve()==Path(raw_output).resolve(),'wrong raw source')
        require(start['raw_closed_sha256']==sha(Path(raw_output)/'RAW_JOURNAL_CLOSED_V94.json'),
                'saved prefix raw seal changed')
        self.prefix_bytes=(self.prefix/'INDEX.jsonl').read_bytes()
        require(self.prefix_bytes.endswith(b'\n'),'prefix index has an uncommitted tail')
        require(len(self.prefix_bytes)==proof['valid_index_byte_boundary'],'saved index boundary changed')
        self.prefix_lines=self.prefix_bytes.splitlines(keepends=True)
        self.prefix_rows=[json.loads(line) for line in self.prefix_lines]
        require(len(self.prefix_rows)==proof['indexed_frames'],'saved prefix count differs')
        require(all(row['index']==i for i,row in enumerate(self.prefix_rows)),'prefix index order')
        self.prefix_index_sha=sha(self.prefix/'INDEX.jsonl')
        require(self.prefix_index_sha==proof['index_prefix_sha256'],'saved prefix hash changed')
        self.resume_started=time.time();self.last_resume_progress=0
        CompactWriter.__init__(self,output,binding=binding,raw_output=raw_output)
        self.progress(force=True)


def reuse_completed_conversion(raw,output,prefix,proof):
    """Reuse a finished conversion proof; redo interrupted alignment separately."""
    raw=Path(raw);output=Path(output);prefix=Path(prefix)
    result=json.loads((prefix/'RESULT.json').read_bytes())
    start=json.loads((prefix/'START.json').read_bytes())
    seal=json.loads((raw/'RAW_JOURNAL_CLOSED_V94.json').read_bytes())
    require(result['completed'] and result['observations']==result['processed_input_count']==proof['indexed_frames']==seal['journal_records'],
            'conversion is not fully sealed')
    require(result['chain_sha256']==seal['journal_chain_sha256'],'completed journal chain differs')
    require(result['index_sha256']==sha(prefix/'INDEX.jsonl'),'completed index differs')
    require(start['raw_closed_sha256']==sha(raw/'RAW_JOURNAL_CLOSED_V94.json'),'raw seal changed')
    require(Path(start['raw_output']).resolve()==raw.resolve(),'completed source differs')
    for name,field in (('BRACKET_JOURNAL_V94.jsonl','journal_sha256'),('CALLBACKS_V90.jsonl','callbacks_sha256'),('JOURNAL_START_V94.json','start_sha256')):
        require(sha(raw/name)==seal[field],'raw evidence changed: '+name)
    require(sha(seal['closed_trace']['path'])==seal['closed_trace']['sha256'],'raw trace changed')
    output.mkdir(parents=True,exist_ok=False);(output/'frames').mkdir()
    rows=[json.loads(line) for line in (prefix/'INDEX.jsonl').read_bytes().splitlines()]
    begun=time.time()
    for i,row in enumerate(rows):
        require(row['index']==i,'completed index order differs')
        frame=(prefix/row['file']).resolve()
        require(frame.is_relative_to((prefix/'frames').resolve()),'invalid completed frame path')
        read_frame(prefix,row)  # Validate every retained frame before its hard link is reused.
        require(frame.stat().st_size==row['stored_bytes'],'stored frame length differs')
        os.link(frame,output/row['file'])
        if i%25==0:
            write_json(output/'PROGRESS.json',dict(phase='verifying_completed_frames',pid=os.getpid(),
                observations=i+1,verified_prefix_frames=i+1,saved_prefix_frames=len(rows),updated=time.time()))
    for name in ('terrain.npz','TERRAIN.json'):os.link(prefix/name,output/name)
    terrain=json.loads((prefix/'TERRAIN.json').read_bytes())
    require(sha(output/'terrain.npz')==terrain['sha256'],'saved terrain changed')
    for name in ('INDEX.jsonl','START.json','RESULT.json'):(output/name).write_bytes((prefix/name).read_bytes())
    write_json(output/'PREFIX_VERIFIED.json',dict(at=time.time(),frames=len(rows),original=str(prefix),
        original_index_sha256=sha(prefix/'INDEX.jsonl'),original_index_bytes_preserved=True,
        every_prefix_frame_hash_verified=True,conversion_replay_already_completed_before_pause=True))
    write_json(output/'ALIGNMENT_RESUME_START.json',dict(started=begun,pid=os.getpid(),original=str(prefix),
        original_result_sha256=sha(prefix/'RESULT.json'),all_frames_hardlinked=True))
    write_json(output/'PROGRESS.json',dict(phase='replay_alignment',pid=os.getpid(),observations=len(rows),
        complete=result['complete'],logical_bytes=result['logical_bytes'],stored_bytes=result['stored_bytes'],updated=time.time()))
    align(raw,output)


def run(raw,output,prefix,mode,manifest=MANIFEST):
    proof=saved_proof(prefix,manifest)
    require(Path(proof['raw']).resolve()==Path(raw).resolve(),'pause receipt raw source differs')
    if mode=='fresh':
        require(proof['indexed_frames']==0 and not proof['files'],'fresh resume must have no saved output')
        reference_convert(raw,output);align(raw,output)
    elif mode=='alignment':reuse_completed_conversion(raw,output,prefix,proof)
    else:
        def writer(*args,**kwargs):return ResumeWriter(*args,**kwargs,prefix=prefix,manifest=manifest)
        convert=FunctionType(reference_convert.__code__,dict(reference_convert.__globals__,CompactWriter=writer,__file__=__file__),
            reference_convert.__name__,reference_convert.__defaults__,reference_convert.__closure__)
        convert(raw,output)
        require((Path(output)/'PREFIX_VERIFIED.json').is_file(),'prefix verification not complete')
        align(raw,output)
    write_json(Path(output)/'RESUME_COMPLETE.json',dict(completed=True,finished=time.time(),mode=mode,
        original_prefix=str(prefix),original_data_preserved=True,full_original_conversion_and_alignment_checks_passed=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw');p.add_argument('output');p.add_argument('prefix')
    p.add_argument('--mode',choices=('prefix','alignment','fresh'),required=True)
    a=p.parse_args()
    try:run(a.raw,a.output,a.prefix,a.mode)
    except BaseException as error:
        if Path(a.output).is_dir():write_json(Path(a.output)/'RESUME_FAILED.json',dict(at=time.time(),error=repr(error),original_prefix_unchanged=True))
        raise
