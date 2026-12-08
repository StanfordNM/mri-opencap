# Adapted from stanfordnmbl/opencap-fshd-dm-analysis (commit 4e99f06)
# https://github.com/stanfordnmbl/opencap-fshd-dm-analysis
# Copyright (c) 2024 Stanford Neuromuscular Biomechanics Laboratory. MIT License;
# Citation: Ruth PS, Uhlrich SD, et al. NEJM AI. doi:10.1056/AIoa2401137 

# Modifications (Chun A, 2026): 
# added lumbar_bending ROM in the cone turn and ankle peaks while walking

import numpy as np
import scipy.signal as ss
from numpy.linalg import norm

from utilsLoaders import read_trc, read_mot


def tug_trc_feats(xyz, markers, fps):
    rh = xyz[:,np.argmax(markers=='RHJC_study'),:]
    lh = xyz[:,np.argmax(markers=='LHJC_study'),:]
    mh = (rh + lh) / 2
    h = mh[:,1]
    h -= h.min()
    h /= h.max()

    # compute angular velocity from shoulder heading
    rs = xyz[:,np.argmax(markers=='r_shoulder_study'),:]
    ls = xyz[:,np.argmax(markers=='L_shoulder_study'),:]
    rsls = rs-ls
    heading = np.arctan2(rsls[:,0], rsls[:,2]) * 180 / np.pi
    heading = np.unwrap(heading)
    avel = np.diff(heading, prepend=heading[0]) * fps

    # filter angular velocity with hann kernel
    W = int(1*fps)
    kernel = ss.windows.hann(W)
    kernel /= np.sum(kernel)
    avel = ss.convolve(avel, kernel, mode='same')

    ms = (rs + ls)/2
    dist = norm(ms - ms[0], axis=1)
    win = (dist.max() - dist) < 1

    turn_avel = np.abs(np.mean(avel[win]))
    turn_max_avel = np.max(np.abs(avel[win]))

    feats = {
            'tug_cone_turn_avel': float(turn_avel),
            'tug_cone_turn_max_avel': float(turn_max_avel),
           }
    walking = (h > 0.7) & ~win
    return feats, win, walking


# trunk side-bend (vs pelvis) during the cone turn and ankle peaks while walking
def tug_mot_feats(df, turn, walking):
    def filt(col):
        return ss.medfilt(df[col].to_numpy(), 11)

    n = min(len(df), len(turn))
    turn, walking = turn[:n], walking[:n]
    bend = filt('lumbar_bending')[:n]
    ankle = [filt(f'ankle_angle_{s}')[:n] for s in ('r', 'l')]

    out = {'tug_cone_turn_lumbar_bend_rom': float(np.ptp(bend[turn])) if turn.any() else np.nan}
    if walking.any():
        out['tug_cone_peak_ankle_df'] = float(np.mean([a[walking].max() for a in ankle]))
        out['tug_cone_peak_ankle_pf'] = float(-np.mean([a[walking].min() for a in ankle]))
    return out


def feats_tug(trc_fpath, mot_fpath=None):
    fps, markers, xyz = read_trc(trc_fpath)
    feats, turn, walking = tug_trc_feats(xyz, markers, fps)
    if mot_fpath is not None:
        feats.update(tug_mot_feats(read_mot(mot_fpath), turn, walking))
    return feats
