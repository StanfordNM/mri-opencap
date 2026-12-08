# Extract OpenCap video features for Run (10MWRT), Walk (10MWT), TUG and 5xSTS 
# to a CSV file with one row per (ID, session) and columns for each kinematic feature.

# To run: python src/opencap_features/featurize_opencap.py data/opencap/nmd --out data/opencap/opencap_features_nmd.csv

import numpy as np
import pandas as pd
import argparse
from dataclasses import dataclass
from pathlib import Path

from featurize_gait import featurize_gait
from featurize_tug import feats_tug
from featurize_5xsts import feats_5xsts

# ---------------------------------------

@dataclass
class Trial: # one task recording, featurizers take a trial and return {feature: value}
    activity: str # 'Run', 'Walk', 'TUG', '5xSTS'
    prefix: str # feature name prefix like '10mwrt'
    dir: Path

    @property
    def trc(self):
        return self.dir / f'{self.dir.name}.trc'

    @property
    def mot(self):
        return self.dir / f'{self.dir.name}.mot'

    @property
    def model(self):
        return self.dir / 'model.osim'


TASKS = {
    'Run': dict(folders=('10mwrt', 'run'), prefix='10mwrt', needs_mot=True, featurizers=[lambda t: featurize_gait(str(t.trc), str(t.mot), str(t.model), t.prefix)]),
    'Walk': dict(folders=('10mwt', 'walk'), prefix='10mwt', needs_mot=True, featurizers=[lambda t: featurize_gait(str(t.trc), str(t.mot), str(t.model), t.prefix)]),
    'TUG': dict(folders=('tug_cone', 'tug'), prefix='tug_cone', needs_mot=True, featurizers=[lambda t: feats_tug(str(t.trc), str(t.mot))]),
    '5xSTS': dict(folders=('5xsts',), prefix='5xsts', needs_mot=True, featurizers=[lambda t: feats_5xsts(str(t.trc), str(t.mot), str(t.model))]),
}


def find_task_dir(session_dir, names):
    for name in names:
        d = session_dir / name
        if (d / f'{name}.trc').exists():
            return d / f'{name}.trc'
    return None

def featurize_session(session_dir):
    row = {}
    for activity, task in TASKS.items():
        trc_path = find_task_dir(session_dir, task['folders'])
        if trc_path is None:
            continue
        task_dir = trc_path.parent
        trial = Trial(activity, task['prefix'], task_dir)
        for fn in task['featurizers']:
            name = getattr(fn, '__name__', 'featurizer')
            row.update(fn(trial))
            print(f'[{activity}] {name} ok')
    return row

# ---------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_root', type=Path, help='folder containing <ID>/<session>/<task>/')
    ap.add_argument('--out', type=Path, required=True, help='output CSV path')
    ap.add_argument('--overwrite', action='store_true', help='replace --out if it exists')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    if args.out.exists() and not args.overwrite:
        ap.error(f'{args.out} exists; pass --overwrite to replace it')

    rows = []
    for patient_dir in sorted(p for p in args.data_root.iterdir() if p.is_dir()):
        sessions = sorted(p for p in patient_dir.iterdir() if p.is_dir())
        for session_dir in sessions:
            print(f'{patient_dir.name}/{session_dir.name}')
            feats = featurize_session(session_dir)
            rows.append({'ID': patient_dir.name, 'session': session_dir.name, **feats})

    df = pd.DataFrame(rows)
    feat_cols = [c for t in TASKS.values() for c in df.columns if c.startswith(t['prefix'] + '_')]
    df = df[['ID', 'session', *feat_cols]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

# ---------------------------------------

if __name__ == '__main__':
    main()
