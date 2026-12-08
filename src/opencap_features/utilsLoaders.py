# Adapted from stanfordnmbl/opencap-fshd-dm-analysis (commit 4e99f06)
# https://github.com/stanfordnmbl/opencap-fshd-dm-analysis
# Copyright (c) 2024 Stanford Neuromuscular Biomechanics Laboratory. MIT License;
# Citation: Ruth PS, Uhlrich SD, et al. NEJM AI. doi:10.1056/AIoa2401137 

# Modifications (Chun A, 2026): 
# read_trc skips the leading "PathFileType" line that .trc files downloaded from OpenCap have, since the Zenodo files don't have this
# added marker aliases (r_C7 -> C7_study/C7, lHJC_study -> LHJC_study) for upstream featurize_gait.py and featurize_5xsts.py

import numpy as np
import pandas as pd


MARKER_ALIASES = {'r_C7': ('C7_study', 'C7'), 'lHJC_study': ('LHJC_study',)}


def trc_first_rows(fpath):
    with open(fpath, 'r') as f:
        first = f.readline()
    return 1 if first.startswith('PathFileType') else 0


def apply_marker_aliases(markers, xyz):
    markers = list(markers)
    extra = []
    for alias, candidates in MARKER_ALIASES.items():
        if alias in markers:
            continue
        for name in candidates:
            if name in markers:
                extra.append(xyz[:, markers.index(name):markers.index(name) + 1, :])
                markers.append(alias)
                break
    if extra:
        xyz = np.concatenate([xyz, *extra], axis=1)
    return np.asarray(markers), xyz


def read_trc(fpath):
    skip = trc_first_rows(fpath)

    # read metadata in file header
    df_meta = pd.read_csv(fpath, delimiter='\t', header=0, skiprows=skip, nrows=1)
    meta = df_meta.iloc[0].to_dict()
    fps = meta['DataRate']

    # read marker location names
    markers_df = pd.read_csv(fpath, delimiter='\t', header=None, skiprows=skip + 2, nrows=1)
    markers = markers_df.iloc[0].dropna().to_numpy()[2:]

    # read marker XYZ locations
    df = pd.read_csv(fpath, delimiter='\t', header=0, skiprows=skip + 3)
    df.rename(columns=dict(zip(df.columns[:2], ('n', 't'))), inplace=True)
    df.dropna(how='all', axis=1, inplace=True)

    N = df.shape[0]
    M = len(markers)
    xyz = df.iloc[:,2:].to_numpy().reshape((N, M, 3))
    xyz[:,:,[0,1,2]] = xyz[:,:,[2,1,0]]

    markers, xyz = apply_marker_aliases(markers, xyz)
    return fps, markers, xyz


def read_mot(fpath):
    with open(fpath, 'r') as f:
        line = f.readline().strip()
        while line.lower() != 'endheader':
            line = f.readline().strip()
        df = pd.read_csv(f, delimiter='\t', header=0)
    return df
