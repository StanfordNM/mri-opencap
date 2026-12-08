# Adapted from stanfordnmbl/opencap-fshd-dm-analysis (commit 4e99f06)
# https://github.com/stanfordnmbl/opencap-fshd-dm-analysis
# Copyright (c) 2024 Stanford Neuromuscular Biomechanics Laboratory. MIT License;
# Citation: Ruth PS, Uhlrich SD, et al. NEJM AI. doi:10.1056/AIoa2401137 

# Modifications (Chun A, 2026): 
# gait cycles are segmented in featurize_gait() and passed to both gait_trc_feats() and gait_mot_feats()
# added per-cycle sagittal range-of-motion features (_knee_rom, _hip_rom, _ankle_rom) as median over gait cycles
# added trunk_fwd_lean (sagittal C7-midhip lean vs vertical), peak hip flexion/extension, peak ankle dorsi/plantarflexion
# added lumbar_bending, pelvis_list, pelvis_tilt range of motion and mean pelvis_tilt
# com_sway now projects COM velocity onto the walk-aligned mediolateral axis

import numpy as np
import scipy.signal as ss
from numpy.linalg import norm

from utilsLoaders import read_trc, read_mot
from utils import center_of_mass, center_of_mass_vel
from utils import segment_gait_cycles


def gait_trc_feats(xyz, markers, fps, com, comv, full_cycles, h, activity):

    # compute usable kinematics zone
    com_dist = norm((com - com[-2,:])[:,[0,2]], axis=-1)
    zone_start = np.argmax(com_dist < 4)
    zone_stop = np.argmax(com_dist < 1)
    zone = np.arange(xyz.shape[0])
    zone = (zone >= zone_start) & (zone < zone_stop)

    # LP filter kernel
    win = ss.windows.hann(int(0.5*fps))
    win /= np.sum(win)

    # transform to basis aligned with walk direction
    direc = com[-1,:] - com[0,:]
    direc /= norm(direc)
    pos_z = np.array([0.0, 1.0, 0.0])
    agrav = pos_z - (pos_z @ direc) / (direc @ direc) * direc
    agrav /= norm(agrav)
    perp = np.cross(agrav, direc)
    perp /= norm(perp)
    new_basis = np.stack([perp, agrav, direc])
    P = np.linalg.inv(new_basis)
    xyz = np.einsum('...ij,jk->...ik', xyz, P)

    # compute lateral sway: COM velocity projected onto the mediolateral axis (perp)
    com_sway = comv @ perp
    com_sway = ss.convolve(com_sway, win, mode='same')

    # compute lateral lean
    c7 = xyz[:,np.argmax(markers=='r_C7'),:]
    rh = xyz[:,np.argmax(markers=='RHJC_study'),:].copy()
    lh = xyz[:,np.argmax(markers=='LHJC_study'),:].copy()
    midhip = (rh + lh) / 2
    trunk = c7 - midhip
    trunk_tilt = np.arctan2(trunk[:,0], trunk[:,1]) * 180/np.pi
    trunk_tilt = ss.convolve(trunk_tilt, win, mode='same')

    # forward (sagittal) trunk lean vs vertical, same C7-midhip segment
    trunk_fwd = np.arctan2(trunk[:,2], trunk[:,1]) * 180/np.pi
    trunk_fwd = ss.convolve(trunk_fwd, win, mode='same')

    # compute metrics
    com_sway = com_sway[zone].std()
    trunk_lean = np.mean(np.abs(trunk_tilt[zone]))
    trunk_fwd_lean = np.mean(trunk_fwd[zone])

    ra = xyz[:,np.argmax(markers=='r_ankle_study'),:].copy()
    la = xyz[:,np.argmax(markers=='L_ankle_study'),:].copy()

    stride_lens = []
    ankle_elevs = []
    for cyc in full_cycles:
        if h[cyc[0]] > 0:
            lenny = norm(la[cyc[1]] - la[cyc[0]])
        else:
            lenny = norm(ra[cyc[1]] - ra[cyc[0]])
        stride_lens.append(lenny)

        # find ankle elevation at mid-swing
        assert len(cyc) == 2
        ia, ib = cyc[0], cyc[1]
        ms = ia + np.argmin(np.abs(la[ia:ib,2]-ra[ia:ib,2])) # mid swing where the ankles are closest to each other along the forward axis (axis=2)
        # axis=0 is side-to-side, axis=1 is vertical, axis=2 is forward/backward
        ankle_elevs.append(np.abs(la[ms,1]-ra[ms,1]))
    stride_len = np.median(stride_lens)
    ankle_elev = np.median(ankle_elevs)

    return {
            f'{activity}_com_sway': float(com_sway),
            f'{activity}_stride_len': float(stride_len),
            f'{activity}_trunk_lean': float(trunk_lean),
            f'{activity}_trunk_fwd_lean': float(trunk_fwd_lean),
            f'{activity}_ankle_elev': float(ankle_elev),
           }


def median_cycle_rom(angle, full_cycles):
    # range of motion (max - min) within each gait cycle, median across cycles
    roms = [np.ptp(angle[ia:ib+1]) for ia, ib in full_cycles if ib < len(angle)]
    return float(np.median(roms)) if roms else np.nan


def median_cycle_stat(angle, full_cycles, fn):
    # fn (e.g. np.max, np.min, np.mean) within each gait cycle, median across cycles
    vals = [fn(angle[ia:ib+1]) for ia, ib in full_cycles if ib < len(angle)]
    return float(np.median(vals)) if vals else np.nan


def gait_mot_feats(df, full_cycles, activity):

    rha = df.hip_adduction_r.to_numpy()
    lha = df.hip_adduction_l.to_numpy()
    rka = df.knee_angle_r.to_numpy()
    lka = df.knee_angle_l.to_numpy()

    rha = ss.medfilt(rha, 11)
    lha = ss.medfilt(lha, 11)
    rka = ss.medfilt(rka, 11)
    lka = ss.medfilt(lka, 11)

    ptp_r_hip_add = np.ptp(rha)
    ptp_l_hip_add = np.ptp(lha)
    mean_ptp_hip_add = (ptp_r_hip_add + ptp_l_hip_add) / 2

    max_rka = rka.max()
    max_lka = lka.max()
    mean_max_ka = (max_rka + max_lka) / 2

    # sagittal-plane range of motion per gait cycle, averaged across sides
    rhf = ss.medfilt(df.hip_flexion_r.to_numpy(), 11)
    lhf = ss.medfilt(df.hip_flexion_l.to_numpy(), 11)
    raa = ss.medfilt(df.ankle_angle_r.to_numpy(), 11)
    laa = ss.medfilt(df.ankle_angle_l.to_numpy(), 11)

    knee_rom = (median_cycle_rom(rka, full_cycles) + median_cycle_rom(lka, full_cycles)) / 2
    hip_rom = (median_cycle_rom(rhf, full_cycles) + median_cycle_rom(lhf, full_cycles)) / 2
    ankle_rom = (median_cycle_rom(raa, full_cycles) + median_cycle_rom(laa, full_cycles)) / 2

    # sagittal peaks per gait cycle, averaged across sides
    def both(r, l, fn):
        return (median_cycle_stat(r, full_cycles, fn) + median_cycle_stat(l, full_cycles, fn)) / 2
    peak_hip_flex = both(rhf, lhf, np.max)
    peak_hip_ext = -both(rhf, lhf, np.min)
    peak_ankle_df = both(raa, laa, np.max)
    peak_ankle_pf = -both(raa, laa, np.min)

    # trunk (vs pelvis) and pelvis (global) motion per gait cycle
    lumbar_bend = ss.medfilt(df.lumbar_bending.to_numpy(), 11)
    pelvis_list = ss.medfilt(df.pelvis_list.to_numpy(), 11)
    pelvis_tilt = ss.medfilt(df.pelvis_tilt.to_numpy(), 11)

    return {
            f'{activity}_mean_ptp_hip_add': float(mean_ptp_hip_add),
            f'{activity}_mean_max_ka': float(mean_max_ka),
            f'{activity}_knee_rom': float(knee_rom),
            f'{activity}_hip_rom': float(hip_rom),
            f'{activity}_ankle_rom': float(ankle_rom),
            f'{activity}_peak_hip_flex': float(peak_hip_flex),
            f'{activity}_peak_hip_ext': float(peak_hip_ext),
            f'{activity}_peak_ankle_df': float(peak_ankle_df),
            f'{activity}_peak_ankle_pf': float(peak_ankle_pf),
            f'{activity}_lumbar_bend_rom': median_cycle_rom(lumbar_bend, full_cycles),
            f'{activity}_pelvis_list_rom': median_cycle_rom(pelvis_list, full_cycles),
            f'{activity}_pelvis_tilt_rom': median_cycle_rom(pelvis_tilt, full_cycles),
            f'{activity}_pelvis_tilt_mean': median_cycle_stat(pelvis_tilt, full_cycles, np.mean),
           }


def featurize_gait(trc_fpath, mot_fpath, model_fpath, activity='gait'):
    fps, markers, xyz = read_trc(trc_fpath)

    com = center_of_mass(model_fpath, mot_fpath)
    comv = center_of_mass_vel(model_fpath, mot_fpath)

    half_cycles, full_cycles, h = segment_gait_cycles(xyz, markers, fps)

    trc_feats = gait_trc_feats(xyz, markers, fps, com, comv, full_cycles, h, activity)

    df = read_mot(mot_fpath)
    mot_feats = gait_mot_feats(df, full_cycles, activity)

    feats = trc_feats.copy()
    feats.update(mot_feats)
    return feats
