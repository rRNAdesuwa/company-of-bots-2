"""Copy original saved match fields into a table; no analysis or training operations."""
from pathlib import Path
import csv
import json

REPORTS = Path('F:/Programs/Promoter_Game_training/coh2training/runtime/infantry_hierarchy_20260928_01/continuous_eight_lane_training_20261004_0125/reports')
OUT = Path('E:/work/Programming/Promoter_Game_training/docs')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def cell(value):
    if value is None:
        return ''
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return str(value)

def main():
    selection = read(REPORTS / 'LATEST200_GAMES.json')['games']
    snapshot = read(REPORTS / 'LATEST200_SNAPSHOT.json')
    originals = {}
    for branch in snapshot['roots']:
        state = branch['state']
        for game in [g for wave in state.get('waves', []) for g in wave.get('games', [])] + state.get('current_phase_games', []):
            originals[str(Path(game['output'])).casefold()] = game
    rows, raw = [], []
    for selected in selection:
        path = selected['evidence']['report']['path']
        report = read(path)
        game = originals[str(Path(selected['output'])).casefold()]
        terminal = report.get('terminal') or {}
        resources = terminal.get('resources') or {}
        online = report.get('online_training') or {}
        exchange = game.get('native_exchange') or {}
        row = {
            'seed': online.get('worker_id', game.get('seed')),
            'finished_at': report.get('finished_at'),
            'policy_iteration': online.get('policy_iteration'),
            'updated_iteration': game.get('updated_iteration'),
            'verified_engagement_windows': game.get('verified_engagement_windows'),
            'native_kills': game.get('native_kills'),
            'native_exchange': exchange,
            'tank_depot_complete_decisions': game.get('tank_depot_complete_decisions'),
            'light_armor_observed': game.get('light_armor_observed'),
            'heavy_armor_observed': game.get('heavy_armor_observed'),
            'native_vehicle_entities': game.get('native_vehicle_entities'),
            'max_simultaneous_own_vp': game.get('max_simultaneous_own_vp'),
            'max_simultaneous_own_all_points': game.get('max_simultaneous_own_all_points'),
            'terminal.resources.manpower': resources.get('manpower'),
            'terminal.resources.munition': resources.get('munition'),
            'terminal.resources.fuel': resources.get('fuel'),
            'terminal.resources.population': resources.get('population'),
            'terminal.population_cap': terminal.get('population_cap'),
            'terminal.team_tickers': terminal.get('team_tickers'),
            'online_training.reward_total': online.get('reward_total'),
            'terminal.world_ticks': terminal.get('world_ticks'),
            'report_path': path,
        }
        rows.append(row)
        raw.append({'report_path': path, 'report': report, 'saved_game_record': game})
    csv_path = OUT / 'COH2_RAW_200_GAMES_2026-10-04.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: cell(v) for k, v in row.items()} for row in rows)
    raw_path = OUT / 'COH2_RAW_200_GAMES_2026-10-04.json'
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding='utf-8')
    columns = list(rows[0])
    md_path = OUT / 'COH2_RAW_200_GAMES_2026-10-04.md'
    text = '# 200 局原始记录字段\n\n空白表示原始字段未记录。native_exchange 原样保留，不计算交换比。\n\n'
    text += '| ' + ' | '.join(columns) + ' |\n| ' + ' | '.join('---' for _ in columns) + ' |\n'
    text += '\n'.join('| ' + ' | '.join(cell(row[k]).replace('|', '&#124;').replace('\n', ' ') for k in columns) + ' |' for row in rows)
    md_path.write_text(text + '\n', encoding='utf-8')
    print(str(csv_path))
    print(str(raw_path))
    print(str(md_path))

if __name__ == '__main__':
    main()
