"""
Freeze every number behind the ISMB paper into one long table and a folder of snapshots.
Reads the summary files of results/pilot_composition (json and csv), writes
  manuscript/ismb27/numbers_long.csv   source, path, value (one row per number)
  manuscript/ismb27/frozen/            copies of the summary files that were read
Files that do not exist yet are listed as missing so the paper cannot silently use stale numbers.

    python scripts/ismb_collect_numbers.py
"""
import csv
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = next(line.split(':', 1)[1].strip() for line in open(os.path.join(ROOT, 'configs', 'paths.yaml')) if line.startswith('results_root:'))
SRC = os.path.join(RESULTS, 'pilot_composition')
DST = os.path.join(os.path.dirname(RESULTS), 'manuscript', 'ismb27')
FILES = ['summary_hardened.json', 'summary_order.json', 'summary_poscontrol_logit.csv', 'summary_poscontrol_boost.csv',
         'plm/summary_plm.json', 'plm/summary_plm_35M.json', 'plm/summary_plm_150M.json', 'plm/summary_plm_650M.json', 'plm/summary_plm_prott5.json',
         'plm/summary_plm_8M-rand.json', 'plm/summary_plm_planted.csv', 'plm/summary_plm_planted_35M.csv', 'plm/summary_plm_planted_150M.csv',
         'plm/summary_plm_planted_650M.csv', 'plm/summary_plm_planted_prott5.csv', 'plm/summary_plm_planted_8M-rand.csv',
         'plm/summary_scales.csv', 'plm/summary_strict.csv', 'plm/summary_win_650M.csv', 'plm/summary_win_prott5.csv',
         'plm/summary_family_8M.csv', 'plm/summary_family_150M.csv', 'plm/summary_mech_motifs_150M.csv', 'plm/summary_mech_attribution_8M.csv',
         'plm/summary_mech_attribution_150M.csv', 'disorder/summary_control.csv', 'disorder/summary_control_150M.csv', 'disorder/summary_breakdown.csv',
         'idr_labels/summary_idr_labels_8M.csv', 'idr_labels/per_label_8M.csv']


def flatten(obj, path=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f'{path}/{k}' if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f'{path}[{i}]')
    else:
        yield path, obj


def main():
    os.makedirs(os.path.join(DST, 'frozen'), exist_ok=True)
    rows, missing = [], []
    for rel in FILES:
        p = os.path.join(SRC, rel)
        if not os.path.exists(p):
            missing.append(rel)
            continue
        shutil.copy(p, os.path.join(DST, 'frozen', rel.replace('/', '__')))
        if rel.endswith('.json'):
            for path, v in flatten(json.load(open(p))):
                rows.append((rel, path, v))
        else:
            for i, r in enumerate(csv.DictReader(open(p))):
                key = next(iter(r.values()))
                for col, v in list(r.items())[1:]:
                    rows.append((rel, f'{key}|row{i}/{col}', v))
    with open(os.path.join(DST, 'numbers_long.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source', 'path', 'value'])
        w.writerows(rows)
    print(f'{len(rows)} numbers from {len(FILES) - len(missing)} files; missing {len(missing)}:')
    for m in missing:
        print('  ', m)


if __name__ == '__main__':
    main()
