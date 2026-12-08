# Adapted from stanfordnmbl/opencap-fshd-dm-analysis (commit 4e99f06)
# https://github.com/stanfordnmbl/opencap-fshd-dm-analysis
# Copyright (c) 2024 Stanford Neuromuscular Biomechanics Laboratory. MIT License;
# Citation: Ruth PS, Uhlrich SD, et al. NEJM AI. doi:10.1056/AIoa2401137 

# Modifications (Chun A, 2026): 
# removed the Snakemake `__main__` entry point
# added per-repetition windows and .mot features (trunk flexion and side-bend vs pelvis, pelvis tilt, knee and hip) 
# added center-of-mass descent features
# lean_max now uses only the rising phase of every rep (sit -> stand)
# stance_width is now mean mediolateral ankle separation over the test

import numpy as np
import scipy.signal as ss

from utilsLoaders import read_trc, read_mot
from utils import angle_between_all, center_of_mass, center_of_mass_vel


def sts_trc_feats(xyz, markers, fps):
    c7 = xyz[:,np.argmax(markers=='C7_study'),:]
    rh = xyz[:,np.argmax(markers=='RHJC_study'),:]
    lh = xyz[:,np.argmax(markers=='lHJC_study'),:]
    mh = (rh + lh) / 2

    h = mh[:,1].copy()
    h -= h.min()
    h /= h.max()
    locs, _ = ss.find_peaks(h, height=0.75, prominence=0.5)

    la = locs[0] - np.argmax(h[locs[0]::-1] < 0.25)
    if la == locs[0]:
        la = np.argmin(h[:locs[0]])
    lb = locs[-1] + np.argmax(h[locs[-1]:] < 0.25)
    if lb == locs[-1]:
        lb = locs[-1] + np.argmin(h[locs[-1]:])

    sits = [la] + [locs[i] + np.argmin(h[locs[i]:locs[i+1]]) for i in range(len(locs)-1)] + [lb]
    reps = [(sits[i], sits[i+1]) for i in range(len(locs))]
    
    # gravity vector
    grav = np.zeros_like(c7)
    grav[:,1] = -1

    trunk_angle = angle_between_all(mh-c7, grav) * 180 / np.pi

    # smooth trunk angle with 0.5s hann window
    win = ss.windows.hann(int(0.5*fps))
    win /= np.sum(win)
    trunk_angle = ss.convolve(trunk_angle, win, mode='same')

    # peak trunk lean during each rise only: from the seated low point
    # (sits[i]) up to the stand peak (locs[i]), mean over all reps
    lean_max = np.mean([trunk_angle[sits[i]:locs[i]+1].max() for i in range(len(locs))])

    # width of base of support: mean mediolateral ankle separation over the whole test
    # mediolateral axis = horizontal direction of the left -> right hip joint center vector
    a, b = sits[0], sits[-1] + 1
    ml = np.mean(rh[a:b] - lh[a:b], axis=0)
    ml[1] = 0
    ml /= np.linalg.norm(ml)
    rank = xyz[:,np.argmax(markers=='r_ankle_study'),:]
    lank = xyz[:,np.argmax(markers=='L_ankle_study'),:]
    stance_width = np.mean(np.abs((rank - lank)[a:b] @ ml))

    feats = {
            '5xsts_lean_max': float(lean_max),
            '5xsts_stance_width': float(stance_width),
           }
    return feats, reps

# joint, trunk (vs pelvis) and pelvis kinematics, mean over reps
def sts_mot_feats(df, reps):
    
    def filt(col):
        return ss.medfilt(df[col].to_numpy(), 11)
    
    lumbar_ext = filt('lumbar_extension')
    lumbar_bend = filt('lumbar_bending')
    pelvis_tilt = filt('pelvis_tilt')
    knee = (filt('knee_angle_r') + filt('knee_angle_l')) / 2
    hip = (filt('hip_flexion_r') + filt('hip_flexion_l')) / 2

    def per_rep(x, fn):
        return float(np.mean([fn(x[a:b+1]) for a, b in reps]))

    return {
            '5xsts_peak_lumbar_flex': per_rep(-lumbar_ext, np.max),
            '5xsts_lumbar_bend_rom': per_rep(lumbar_bend, np.ptp),
            '5xsts_pelvis_tilt_rom': per_rep(pelvis_tilt, np.ptp),
            '5xsts_knee_rom': per_rep(knee, np.ptp),
            '5xsts_hip_rom': per_rep(hip, np.ptp),
            '5xsts_peak_hip_flex': per_rep(hip, np.max),
           }

# center-of-mass descent (stand -> sit) per repetition, mean over reps
def sts_com_feats(com, comv, reps):
    y, vy = com[:,1], comv[:,1]
    excursions, peak_vels = [], []
    for a, b in reps:
        top = a + np.argmax(y[a:b+1])
        bottom = top + np.argmin(y[top:b+1])
        if bottom <= top:
            continue
        excursions.append(y[top] - y[bottom])
        peak_vels.append(np.max(-vy[top:bottom+1]))
    return {
            '5xsts_com_descent_excursion': float(np.mean(excursions)) if excursions else np.nan,
            '5xsts_com_descent_peak_vel': float(np.mean(peak_vels)) if peak_vels else np.nan,
           }


def feats_5xsts(trc_fpath, mot_fpath=None, model_fpath=None):
    fps, markers, xyz = read_trc(trc_fpath)
    feats, reps = sts_trc_feats(xyz, markers, fps)
    if mot_fpath is not None:
        feats.update(sts_mot_feats(read_mot(mot_fpath), reps))
    if mot_fpath is not None and model_fpath is not None:
        com = center_of_mass(model_fpath, mot_fpath)
        comv = center_of_mass_vel(model_fpath, mot_fpath)
        feats.update(sts_com_feats(com, comv, reps))
    return feats
