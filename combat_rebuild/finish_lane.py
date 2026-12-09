"""Convert one sealed corrected game and align every original native order."""
from .compact_fast import convert
from .alignment import align
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('raw');p.add_argument('compact');a=p.parse_args()
    convert(a.raw,a.compact);align(a.raw,a.compact)
