"""Optimized exact compact conversion, unchanged original-order alignment."""
from .compact_fast_v2 import convert
from .alignment import align


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('raw')
    parser.add_argument('compact')
    args = parser.parse_args()
    convert(args.raw, args.compact)
    align(args.raw, args.compact)
