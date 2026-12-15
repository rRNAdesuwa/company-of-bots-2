"""Pin the 17 completed GYM2 inputs and the two historical scoring weights locally."""
import argparse
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED
from replay import ROOT, OUT, PUB, SPLIT, sha

ARCHIVE=PUB/"replay.zip"


def files():
    for r in json.loads(SPLIT.read_text(encoding="utf8")):
        yield r["path"],r["sha256"]
    old=json.loads((ROOT/"verified/metrics.json").read_text(encoding="utf8"))
    for seed in (42,73):
        tag=f"multimodal_{seed}"
        yield tag+".pt",old["runs"][tag]["fit"]["model_sha"]


def snapshot(restore):
    if restore:
        with ZipFile(ARCHIVE,"r") as z:
            for name,expected in files():
                dst=(OUT/name).resolve()
                if not dst.is_relative_to(OUT):
                    raise ValueError("external path")
                if dst.exists():
                    if sha(dst)!=expected:
                        raise ValueError("refuse to overwrite "+name)
                    continue
                raw=z.read(name)
                if hashlib.sha256(raw).hexdigest()!=expected:
                    raise ValueError("corrupt snapshot")
                dst.parent.mkdir(parents=True,exist_ok=True)
                with dst.open("xb") as f:
                    f.write(raw)
    else:
        with ZipFile(ARCHIVE,"x",ZIP_DEFLATED,compresslevel=3) as z:
            for name,expected in files():
                src=(OUT/name).resolve()
                if not src.is_relative_to(OUT) or sha(src)!=expected:
                    raise ValueError("input mismatch")
                z.write(src,name)
    print(ARCHIVE,ARCHIVE.stat().st_size,sha(ARCHIVE))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    snapshot(not p.parse_args().create)

