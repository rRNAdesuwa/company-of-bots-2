"""Private Rhine 1v1 atomic sapper tests. Offline unless --live is present."""
import argparse
import json
import subprocess
import sys

sys.dont_write_bytecode = True
from sga import HERE, EVIDENCE, require
import mines
import probe_commander as probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--host', choices=['soviet', 'german', 'both'], default='both')
    args = parser.parse_args()
    print(probe.protected(), len(mines.verify()['verified']), 'checked blueprints')
    if not args.live:
        return
    from closure import mine_check, read_file
    for faction in (['soviet', 'german'] if args.host == 'both' else [args.host]):
        probe.no_games()
        known = set(EVIDENCE.glob('????_??????_??????_bridgeA_*.json'))
        try:
            result = subprocess.run([sys.executable, '-B', str(HERE/'probe_commander.py'),
                                     '--live', '--host', faction, '--mode', 'bridgeA', '--dual',
                                     '--map', 'across_the_rhine_2v2', '--plan', 'mines', '--seconds', '1450'],
                                    cwd=HERE, check=False)
        finally:
            probe.no_games()
            probe.protected()
        require(result.returncode == 0, "probe failed")
        path, = set(EVIDENCE.glob('????_??????_??????_bridgeA_*.json')) - known
        data = read_file(path)
        require(data['host'] == faction, 'wrong host')
        print(json.dumps(mine_check(data), indent=2))


if __name__ == '__main__':
    main()
