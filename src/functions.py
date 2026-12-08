import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.hashsalt'] = 'mri-opencap'

# ---------------------------------------

DIAGNOSIS_COLORS = {"FSHD": "#E69F00", "GNE": "#00629B"}
DIAGNOSIS_MARKERS = {"FSHD": "o", "GNE": "^"}
FIG_W_SINGLE, FIG_W_DOUBLE = 3.5, 7.16

MUSCLE_GROUPS = {
    "hip_flexors": ["iliacus", "pectineus", "sartorius", "tensor_fascia_latae", "psoas_major"],
    "hip_extensors": [
        "gluteus_maximus", "piriformis", "obturator_internus",
        "obturator_externus", "gemelli_and_quadratus_femoris"],
    "hip_abductors": ["gluteus_medius", "gluteus_minimus"],
    "hip_adductors": ["adductor_magnus", "adductor_longus", "adductor_brevis", "gracilis"],
    "knee_extensors": ["rectus_femoris", "vastus_lateralis", "vastus_intermedius", "vastus_medialis"],
    "knee_flexors": ["semimembranosus", "semitendinosus", "biceps_femoris_long_head", "biceps_femoris_short_head"],
    "dorsiflexors": ["anterior_compartment"],
    "plantarflexors": ["deep_posterior_compartment", "soleus", "gastrocnemius"],
    "foot_evertors": ["lateral_compartment"],
}

MUSCLE_GROUP_LABELS = {
    "hip_flexors": "Hip flexors",
    "hip_extensors": "Hip extensors",
    "hip_abductors": "Hip abductors",
    "hip_adductors": "Hip adductors",
    "knee_extensors": "Knee extensors",
    "knee_flexors": "Knee flexors",
    "dorsiflexors": "Dorsiflexors",
    "plantarflexors": "Plantarflexors",
    "foot_evertors": "Foot evertors",
}

TASK_ORDER = ["10MWRT", "10MWT", "5xSTS", "TUG Cone"]
FIGURE_TASK_NAMES = {"10mwrt": "Run", "10mwt": "Walk", "5xsts": "5xSTS", "tug_cone": "TUG"}  # by column prefix

FEATURE_LABELS = {
    "10mwrt_hip_rom": "Hip flex-ext ROM [ ° ]",
    "10mwrt_mean_max_ka": "Peak knee flexion [ ° ]",
    "10mwrt_stride_len": "Stride length [ m ]",
    "10mwrt_ankle_elev": "Ankle height in swing [ m ]",
    "10mwrt_trunk_fwd_lean": "Forward trunk lean [ ° ]",
    "10mwrt_pelvis_tilt_mean": "Mean pelvic tilt [ ° ]",
    "10mwt_peak_ankle_pf": "Peak plantarflexion [ ° ]",
    "10mwt_com_sway": "Center-of-mass sway [ m/s ]",
    "10mwt_ankle_elev": "Ankle height in swing [ m ]",
    "10mwt_mean_ptp_hip_add": "Hip adduction range [ ° ]",
    "5xsts_stance_width": "Stance width [ m ]",
    "5xsts_knee_rom": "Knee flex-ext ROM [ ° ]",
    "5xsts_lean_max": "Trunk lean [ ° ]",
    "5xsts_lumbar_bend_rom": "Trunk side-bend ROM [ ° ]",
    "tug_cone_turn_lumbar_bend_rom": "Turn trunk side-bend ROM [ ° ]",
    "tug_cone_turn_avel": "Turn angular velocity [ °/s ]",
}

TFT_FOR_TASK = {"10MWRT": "10mwrt_time_s", "5xSTS": "5xsts_time_s"}

# ---------------------------------------
# helper functions for stats and table formatting

def mean_sd(x, d=1):
    x = pd.Series(x).dropna()
    return f"{x.mean():.{d}f} ({x.std():.{d}f})" if len(x) else "–"

def n_pct(mask):
    n, total = int(mask.sum()), len(mask)
    return f"{n} ({100 * n / total:.0f}%)" if total else "–"

def with_n(s, x, total):
    n = int(pd.Series(x).notna().sum())
    return s if n == total or s == "–" else f"{s} (n = {n})"

def ttest_p(a, b): # welch's t-test
    return stats.ttest_ind(a.dropna(), b.dropna(), equal_var=False).pvalue

def fisher_p(a, b):# two-sided Fisher's exact test
    return stats.fisher_exact([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]]).pvalue

def bh(p): # benjamini-hochberg
    p = pd.Series(p, dtype=float)
    q = pd.Series(np.nan, index=p.index)
    q[p.notna()] = multipletests(p.dropna(), method="fdr_bh")[1]
    return q

def fmt(x, d=2):
    return f"{x:.{d}f}".replace("-", "−")

def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"

def fmt_ci(est, lo, hi):
    return [f"{fmt(e)} [{fmt(a)}, {fmt(b)}]" for e, a, b in zip(est, lo, hi)]

def resid_rank(v, C):
    r = stats.rankdata(v)
    return r - C @ np.linalg.lstsq(C, r, rcond=None)[0]

def partial_r(rx, ry):
    sx, sy = rx.std(), ry.std()
    return np.nan if sx < 1e-12 or sy < 1e-12 else float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy))

def p_from_r(r, n, k): # two-sided t-test p for partial corr r from n points and k covariates (dof = n-2-k)
    dof = n - 2 - k
    return np.nan if dof < 1 or np.isnan(r) else float(2 * stats.t.sf(abs(r) * np.sqrt(dof / max(1 - r**2, 1e-12)), dof))

def cohort_counts(wide_df, feats, diagnoses=("FSHD", "GNE")): # counts per diagnosis and for each OC feature
    out = pd.DataFrame({"n": wide_df["clinical_diagnosis"].value_counts()}).T.reindex(columns=list(diagnoses))
    per_feat = wide_df.groupby("clinical_diagnosis")[list(feats)].count().T.reindex(columns=list(diagnoses))
    per_feat.insert(0, "n_total", wide_df[list(feats)].count())
    return out, per_feat

# ---------------------------------------

def create_demographics_table_1(wide_df):
    group_order = sorted(wide_df["clinical_diagnosis"].dropna().unique())
    groups = {g: wide_df[wide_df["clinical_diagnosis"] == g] for g in group_order}
    g1, g2 = (groups[g] for g in group_order)
    rows, p_values = {}, {}

    def add_row(label, fn=None, p=None):
        rows[label] = {g: (fn(gdf) if fn else "") for g, gdf in groups.items()}
        p_values[label] = "" if p is None else f"{p:.3f}"

    def t_p(col):
        return ttest_p(g1[col], g2[col])

    add_row("Age at MRI visit, mean (SD), y", lambda g: mean_sd(g["age_at_scan"]), p=t_p("age_at_scan"))
    add_row("Sex, n (%)", p=fisher_p(g1["sex"].str.lower().eq("male"), g2["sex"].str.lower().eq("male")))
    for sex in ["Male", "Female"]:
        add_row(f"    {sex}", lambda g, s=sex: n_pct(g["sex"].str.lower().eq(s.lower())))
    add_row("Height, mean (SD), m", lambda g: mean_sd(g["height_m"], d=2), p=t_p("height_m"))
    add_row("Weight, mean (SD), kg", lambda g: mean_sd(g["weight_kg"]), p=t_p("weight_kg"))
    add_row("BMI, mean (SD), kg/m²", lambda g: mean_sd(g["bmi"]), p=t_p("bmi"))
    add_row("10MWRT time, mean (SD), s", lambda g: with_n(mean_sd(g["10mwrt_time_s"]), g["10mwrt_time_s"], len(g)), p=t_p("10mwrt_time_s"))
    table1 = pd.DataFrame.from_dict(rows, orient="index")[group_order]
    table1.columns = [f"{g} (N = {len(groups[g])})" for g in group_order]
    table1["P-value"] = pd.Series(p_values)
    return table1

# ---------------------------------------

def volume_weighted_ff(wide_df, muscles):
    pairs = [(f"{m}_{side}__fat_pct", f"{m}_{side}__vol_ml_m2") for m in muscles for side in ("left", "right")]
    pairs = [(f, v) for f, v in pairs if f in wide_df.columns and v in wide_df.columns]
    fat = wide_df[[f for f, _ in pairs]].to_numpy(dtype=float)
    vol = wide_df[[v for _, v in pairs]].to_numpy(dtype=float)
    ok = ~np.isnan(fat) & ~np.isnan(vol)
    num = np.where(ok, fat * vol, 0).sum(axis=1)
    den = np.where(ok, vol, 0).sum(axis=1)
    return pd.Series(np.divide(num, den, out=np.full(len(wide_df), np.nan), where=den > 0), index=wide_df.index)

def build_feature_composites(wide_df, mapping): # volume-weighted composite FF for each kinematic feature
    feat_groups = {r.opencap_variable: list(r.muscle_groups) for r in mapping.itertuples()}
    composites = wide_df[["participant_id", "clinical_diagnosis"]].copy()
    for feat, groups in feat_groups.items():
        composites[f"{feat}__composite_ff"] = volume_weighted_ff(wide_df, [m for g in groups for m in MUSCLE_GROUPS[g]])
    return composites, feat_groups

def join_groups(groups):
    labels = [MUSCLE_GROUP_LABELS[g] for g in groups]
    return ", ".join([labels[0]] + [l.lower() for l in labels[1:]])

def feature_label(feat, with_task=False):
    if not with_task:
        return FEATURE_LABELS[feat]
    task = next(name for prefix, name in FIGURE_TASK_NAMES.items() if feat.startswith(prefix + "_"))
    label = FEATURE_LABELS[feat]
    return f"{task} {label[0].lower()}{label[1:]}"

# ---------------------------------------

def partial_spearman(x, y, covar):
    d = pd.DataFrame({"x": x, "y": y, "c": covar}).dropna()
    n = len(d)
    C = np.column_stack([np.ones(n), pd.get_dummies(d["c"], drop_first=True, dtype=float).to_numpy()])
    k = C.shape[1] - 1
    if n - 2 - k < 1:
        return np.nan, np.nan, n
    resid = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
    rx, ry = resid(stats.rankdata(d["x"])), resid(stats.rankdata(d["y"]))
    r = np.corrcoef(rx, ry)[0, 1]
    dof = n - 2 - k
    p = 2 * stats.t.sf(abs(r) * np.sqrt(dof / max(1 - r**2, 1e-12)), dof)
    return r, p, n

def composite_correlation_table(wide_df, mapping): # supp table 4
    composites, feat_groups = build_feature_composites(wide_df, mapping)
    rows = []
    for feat, groups in feat_groups.items():
        r, p, n = partial_spearman(composites[f"{feat}__composite_ff"], wide_df[feat], wide_df["clinical_diagnosis"])
        rows.append({"feature": feat, "label": feature_label(feat),
                     "muscle_groups": join_groups(groups),
                     "n": n, "r_partial": r, "p": p})
    res = pd.DataFrame(rows)
    res["p_fdr"] = multipletests(res["p"], method="fdr_bh")[1]
    exp = mapping.set_index("opencap_variable")
    res["task"] = res["feature"].map(exp["task"])
    res["expected"] = res["feature"].map(exp["expected_sign"]).map({1: "+", -1: "−"})
    res["concordant"] = np.sign(res["r_partial"]) == res["feature"].map(exp["expected_sign"])
    res = (res.assign(_task=res["task"].astype(pd.CategoricalDtype(TASK_ORDER, ordered=True)))
              .sort_values(["_task", "p"], na_position="last", kind="stable")
              .drop(columns="_task").reset_index(drop=True))
    return res[["task", "feature", "label", "muscle_groups", "n", "r_partial", "p", "p_fdr", "expected", "concordant"]]

# ---------------------------------------

def scatter_dx_adjusted(ax, x, y, dx):
    # scatters colored by diagnosis, pooled OLS line of best fit with 95% CI
    d = pd.DataFrame({"x": x, "y": y, "dx": dx}).dropna()
    for level, g in d.groupby("dx"):
        ax.scatter(g["x"], g["y"], color=DIAGNOSIS_COLORS.get(level, "grey"), linewidth=0.5, s=40, marker=DIAGNOSIS_MARKERS.get(level, "o"), label=level, zorder=3)
    X = np.column_stack([np.ones(len(d)), d["x"]])
    coef = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    dof = len(d) - 2
    xs = np.linspace(d["x"].min(), d["x"].max(), 100)
    V = np.column_stack([np.ones_like(xs), xs])
    fit = V @ coef
    if dof > 0:
        s2 = np.sum((d["y"] - X @ coef) ** 2) / dof
        se = np.sqrt(np.einsum("ij,jk,ik->i", V, s2 * np.linalg.pinv(X.T @ X), V))
        t_crit = stats.t.ppf(0.975, dof)
        ax.fill_between(xs, fit - t_crit * se, fit + t_crit * se, color="lightgrey", alpha=0.6, linewidth=0, zorder=1)
    ax.plot(xs, fit, color="#36454F", linewidth=1.6, zorder=2)

def plot_composite_scatters(wide_df, mapping, res, alpha=0.05):
    composites, _ = build_feature_composites(wide_df, mapping)
    sig = res[res["p_fdr"] < alpha].sort_values("p")
    fig, axes = plt.subplots(1, len(sig), figsize=(len(sig) * 2.5, 2.5), squeeze=False)
    axes = axes.flatten()
    for ax, row in zip(axes, sig.itertuples()):
        scatter_dx_adjusted(ax, composites[f"{row.feature}__composite_ff"], wide_df[row.feature], wide_df["clinical_diagnosis"])
        p_str = "< 0.001" if row.p_fdr < 0.001 else f"= {row.p_fdr:.3f}"
        ax.set_title(f"{feature_label(row.feature, with_task=True)}\npartial ρ = {row.r_partial:.2f}, p {p_str}, n = {row.n}", fontsize=7)
        ax.set_xlabel(f"FF (%): {row.muscle_groups}", fontsize=6)
        ax.tick_params(labelsize=6)
        sns.despine(ax=ax)
    handles = [mlines.Line2D([], [], color=DIAGNOSIS_COLORS[d], marker=DIAGNOSIS_MARKERS[d], linestyle="", label=d)
               for d in DIAGNOSIS_COLORS if d in set(wide_df["clinical_diagnosis"])]
    axes[0].legend(handles=handles, loc="upper right", frameon=True, fontsize=6, handletextpad=0.2, borderpad=0.4)
    fig.tight_layout()
    return fig

# ---------------------------------------

def tft_rhos(vals, codes, eye, idx): 
    # partial Spearman rhos for rows 'idx' of vals. cols: composite FF, OpenCap feature, TFT, last one controls for the (ranked) TFT
    v, C = vals[idx], np.column_stack([np.ones(len(idx)), eye[codes[idx]][:, 1:]])
    ff, oc, tf = (resid_rank(v[:, j], C) for j in range(3))
    C2 = np.column_stack([C, stats.rankdata(v[:, 2])])
    return partial_r(ff, oc), partial_r(ff, tf), partial_r(resid_rank(v[:, 0], C2), resid_rank(v[:, 1], C2))

def tft_comparison_stats(wide_df, mapping, tasks=("5xSTS", "10MWRT"), n_boot=10000, seed=0):
    """
    One row per OpenCap feature of each task, each against composite FF of its clinician-mapped muscle groups
    - every correlation is a partial Spearman rho given diagnosis,
    - one bootstrap per feature (participants resampled with replacement within each diagnosis, n_boot times)
    """
    composites, feat_groups = build_feature_composites(wide_df, mapping)
    df = wide_df.merge(composites.drop(columns="clinical_diagnosis"), on="participant_id", validate="one_to_one")
    rng = np.random.default_rng(seed)
    rows = []
    for task in tasks:
        tft = TFT_FOR_TASK[task]
        for feat in mapping.loc[mapping["task"] == task, "opencap_variable"]:
            d = df[["clinical_diagnosis", f"{feat}__composite_ff", feat, tft]].dropna()
            vals, codes = d.iloc[:, 1:].to_numpy(float), pd.factorize(d["clinical_diagnosis"])[0]
            n, eye = len(d), np.eye(codes.max() + 1)
            strata = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
            k = len(strata) - 1  # diagnosis dummies
            obs = tft_rhos(vals, codes, eye, np.arange(n))
            boot = np.array([tft_rhos(vals, codes, eye, np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])) for _ in range(n_boot)])
            ok = ~np.isnan(boot[:, :2]).any(axis=1)  # a resample is unusable if a rank column was constant
            lo, hi = np.percentile(boot[ok, :2], [2.5, 97.5], axis=0)
            dlt = np.abs(boot[ok, 0]) - np.abs(boot[ok, 1])
            g_lo, g_hi = np.nanpercentile(boot[:, 2], [2.5, 97.5])
            rows.append({
                "task": task, "feature": feat, "label": feature_label(feat), "tft": tft,
                "muscle_groups": join_groups(feat_groups[feat]), "n": n,
                "rho_oc": obs[0], "rho_oc_lo": lo[0], "rho_oc_hi": hi[0], "p_oc": p_from_r(obs[0], n, k),
                "rho_tft": obs[1], "rho_tft_lo": lo[1], "rho_tft_hi": hi[1], "p_tft": p_from_r(obs[1], n, k),
                "delta_median": np.median(dlt), "delta_lo": np.percentile(dlt, 2.5), "delta_hi": np.percentile(dlt, 97.5),
                "p_delta": min(1.0, 2 * min((dlt <= 0).mean(), (dlt >= 0).mean())),
                "rho_oc_given_tft": obs[2], "rho_oc_given_tft_lo": g_lo, "rho_oc_given_tft_hi": g_hi,
                "p_oc_given_tft": p_from_r(obs[2], n, k + 1)})
    res = pd.DataFrame(rows)
    for col in ("p_delta", "p_oc_given_tft"):
        res[f"{col}_fdr"] = res.groupby("task")[col].transform(bh)
    return res

def tft_comparison_table(res):
    res = res.reset_index(drop=True)
    return pd.DataFrame({
        "Task": res["task"], "Kinematic feature": res["label"], "Mapped muscle groups": res["muscle_groups"], "n": res["n"],
        "ρ_OpenCap,FF [95% CI]": fmt_ci(res["rho_oc"], res["rho_oc_lo"], res["rho_oc_hi"]),
        "ρ_TFT,FF [95% CI]": fmt_ci(res["rho_tft"], res["rho_tft_lo"], res["rho_tft_hi"]),
        "Δ|ρ| [95% CI]": fmt_ci(res["delta_median"], res["delta_lo"], res["delta_hi"]),
        "P-value": res["p_delta_fdr"].map(fmt_p)})

def tft_adjusted_table(res):
    res = res.reset_index(drop=True)
    return pd.DataFrame({
        "Task": res["task"], "Kinematic feature": res["label"], "n": res["n"],
        "ρ (OC, FF | diagnosis)": res["rho_oc"].map(fmt),
        "ρ (OC, FF | diagnosis, TFT)": res["rho_oc_given_tft"].map(fmt),
        "95% CI": [f"[{fmt(a)}, {fmt(b)}]" for a, b in zip(res["rho_oc_given_tft_lo"], res["rho_oc_given_tft_hi"])],
        "P-value": res["p_oc_given_tft_fdr"].map(fmt_p)})

# ---------------------------------------

def plot_tft_vs_opencap_forest(res, order=None, tasks=("5xSTS", "10MWRT"), width=FIG_W_SINGLE, row_h=0.27, oc_color="#b13d3d"):

    rc = {"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
          "legend.fontsize": 7, "svg.fonttype": "none", "axes.linewidth": 0.6, "xtick.major.width": 0.6,
          "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5}
    
    def err(est, lo, hi):
        return [np.clip(est - lo, 0, None), np.clip(hi - est, 0, None)]
    
    def label_unit(label): # format [ unit ] to (unit) for this fig
        name, unit = label.rsplit(" [", 1)
        unit = f"({unit.rstrip(']').strip()})"
        label = f"{name} {unit}"
        return label

    panels = []
    for t in tasks:
        r = res[res["task"] == t]
        if order is not None:
            pos = {f: i for i, f in enumerate(order)}
            r = r.assign(_o=r["feature"].map(pos)).sort_values("_o", kind="stable").drop(columns="_o")
        r = r.reset_index(drop=True)
        sgn = np.where(r["rho_oc"] < 0, -1.0, 1.0)
        r["oc_est"] = r["rho_oc"] * sgn
        r["oc_lo"] = np.minimum(r["rho_oc_lo"] * sgn, r["rho_oc_hi"] * sgn)
        r["oc_hi"] = np.maximum(r["rho_oc_lo"] * sgn, r["rho_oc_hi"] * sgn)
        r["arrow"] = np.where(sgn < 0, "↓", "↑")
        panels.append((t, r))

    lo_all = pd.concat([r[c] for _, r in panels for c in ("oc_lo", "rho_tft_lo")])
    hi_all = pd.concat([r[c] for _, r in panels for c in ("oc_hi", "rho_tft_hi")])
    xlo = max(np.floor(lo_all.min() * 4) / 4, -1.0)
    xhi = min(np.ceil(hi_all.max() * 4) / 4, 1.0)
    tft_color, off = "#9A9A9A", 0.17

    with plt.rc_context(rc):
        n_rows = [len(r) for _, r in panels]
        top_in, bot_in, left_in, right_in, gap_in = 0.42, 0.55, 1.52, 0.10, 0.30
        fig_h = row_h * sum(n_rows) + top_in + bot_in + gap_in * (len(panels) - 1)
        fig, axes = plt.subplots(len(panels), 1, figsize=(width, fig_h), sharex=True, gridspec_kw={"height_ratios": n_rows})
        axes = np.atleast_1d(axes)
        for ax, (t, r) in zip(axes, panels):
            y = np.arange(len(r))[::-1]
            ax.errorbar(r["oc_est"], y + off, xerr=err(r["oc_est"], r["oc_lo"], r["oc_hi"]), fmt="o", color=oc_color, ms=3.2, elinewidth=0.8, capsize=0, zorder=3)
            ax.errorbar(r["rho_tft"], y - off, xerr=err(r["rho_tft"], r["rho_tft_lo"], r["rho_tft_hi"]), fmt="s", color=tft_color, ms=3.0, elinewidth=0.8, capsize=0, zorder=3)
            ax.axvline(0, color="0.5", linestyle="--", linewidth=0.6, zorder=1)
            ax.set_ylim(-0.5, len(r) - 0.5)
            ax.set_yticks(y, [f"{label_unit(feature_label(f))} {a}" for f, a in zip(r["feature"], r["arrow"])])
            print(f"{t}, n = {r['n'].max()}")
            ax.set_xlim(xlo, xhi)
            sns.despine(ax=ax)
        bottom = axes[-1]
        bottom.set_xticks(np.arange(np.ceil(xlo * 2) / 2, xhi + 1e-9, 0.5))
        bottom.set_xlabel("Partial Spearman ρ, sign-aligned")
        handles = [mlines.Line2D([], [], color=oc_color, marker="o", ms=3.2, linestyle="", label="OpenCap feature"),
                   mlines.Line2D([], [], color=tft_color, marker="s", ms=3.0, linestyle="", label="Same-task completion time")]
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handletextpad=0.3)
        ax_h = (fig_h - top_in - bot_in - gap_in * (len(panels) - 1)) / sum(n_rows) * np.mean(n_rows)
        fig.subplots_adjust(left=left_in / width, right=1 - right_in / width, top=1 - top_in / fig_h, bottom=bot_in / fig_h, hspace=gap_in / ax_h)
    
    return fig

# ---------------------------------------

def ff_group_comparison(wide_df, diagnoses=("FSHD", "GNE"), require=None):
    if require:
        wide_df = wide_df.dropna(subset=list(require))
    a_dx, b_dx = diagnoses
    dx = wide_df["clinical_diagnosis"]
    rows = []
    for g, muscles in MUSCLE_GROUPS.items():
        ff = volume_weighted_ff(wide_df, muscles)
        a, b = ff[dx == a_dx].dropna(), ff[dx == b_dx].dropna()
        U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        row = {"muscle_group": MUSCLE_GROUP_LABELS[g]}
        for d, s in ((a_dx, a), (b_dx, b)):
            row |= {f"{d}_median": s.median(), f"{d}_q1": s.quantile(.25), f"{d}_q3": s.quantile(.75), f"n_{d}": len(s)}
        rows.append(row | {"rank_biserial": 1 - 2 * U / (len(a) * len(b)), "p": p}) # rank_biserial > 0 means second diagnosis has higher FF
    out = pd.DataFrame(rows)
    out["q_bh"] = multipletests(out["p"], method="fdr_bh")[1]
    return out

# ---------------------------------------

def spearman_se_ci(r, n, alpha=0.05):
    # Fisher-z CI for Spearman rho with Bonett & Wright (2000) SE, returns (lo, hi, se)
    if n <= 3 or np.isnan(r):
        return np.nan, np.nan, np.nan
    se = np.sqrt((1 + r**2 / 2) / (n - 3))
    z, q = np.arctanh(np.clip(r, -0.999999, 0.999999)), stats.norm.ppf(1 - alpha / 2)
    return np.tanh(z - q * se), np.tanh(z + q * se), se

def diff_independent_rho(r1, n1, r2, n2, alpha=0.05):
    # rho1 - rho2 for independent groups with Zou (2007) CI from each group's Fisher-z CI
    # p from z-test on Fisher-z with Bonett-Wright SE
    l1, u1, se1 = spearman_se_ci(r1, n1, alpha)
    l2, u2, se2 = spearman_se_ci(r2, n2, alpha)
    d = r1 - r2
    lo, hi = d - np.sqrt((r1 - l1) ** 2 + (u2 - r2) ** 2), d + np.sqrt((u1 - r1) ** 2 + (r2 - l2) ** 2)
    z = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(se1**2 + se2**2)
    return d, lo, hi, 2 * stats.norm.sf(abs(z))

def within_dx_coupling(df, pairs, diagnoses=("FSHD", "GNE"), n_perm=10_000, seed=0):
    # rho within each diagnosis (Fisher-z CI), rho_first - rho_second with Zou CI and z-test p, and permutation p
    a_dx, b_dx = diagnoses
    rng = np.random.default_rng(seed)
    rows = []
    for label, x_col, y_col in pairs:
        d = df.loc[df["clinical_diagnosis"].isin(diagnoses), [x_col, y_col, "clinical_diagnosis"]].dropna()
        row, r = {"pair": label}, {}
        for g in diagnoses:
            s = d[d["clinical_diagnosis"] == g]
            r[g] = (stats.spearmanr(s[x_col], s[y_col])[0], len(s))
            lo, hi, _ = spearman_se_ci(*r[g])
            row |= {f"rho_{g}": r[g][0], f"lo_{g}": lo, f"hi_{g}": hi, f"n_{g}": r[g][1]}
        diff, lo, hi, p_z = diff_independent_rho(*r[a_dx], *r[b_dx])
        lab, x, y = d["clinical_diagnosis"].to_numpy(), d[x_col].to_numpy(), d[y_col].to_numpy()
        null = np.empty(n_perm)
        for i in range(n_perm):
            pl = rng.permutation(lab)
            null[i] = (stats.spearmanr(x[pl == a_dx], y[pl == a_dx])[0] - stats.spearmanr(x[pl == b_dx], y[pl == b_dx])[0])
        rows.append(row | {"diff": diff, "diff_lo": lo, "diff_hi": hi, "p_z": p_z,
                           "p_perm": (1 + np.nansum(np.abs(null) >= abs(diff))) / (1 + n_perm)})
    return pd.DataFrame(rows)

# ---------------------------------------

def disease_coupling(wide_df, mapping, tasks=("5xSTS",), diagnoses=("FSHD", "GNE"), n_perm=10_000, seed=0):
    # within-disease rho(feature, mapped composite FF), FSHD - GNE difference (Zou CI, z-test) and permutation p
    composites, _ = build_feature_composites(wide_df, mapping)
    d = wide_df[["clinical_diagnosis"]].copy()
    pairs = []
    for f in mapping.loc[mapping["task"].isin(tasks), "opencap_variable"]:
        d[f], d[f"{f}__comp"] = wide_df[f], composites[f"{f}__composite_ff"]
        pairs.append((feature_label(f), f, f"{f}__comp"))
    return within_dx_coupling(d, pairs, diagnoses, n_perm, seed)

def ke_rest_coupling(wide_df, diagnoses=("FSHD", "GNE"), n_perm=10_000, seed=0, require=None):
    # last row of Supp Table 8: knee-extensor FF vs volume-weighted FF of the other eight groups, within each disease
    if require:
        wide_df = wide_df.dropna(subset=list(require))
    rest = [m for g, ms in MUSCLE_GROUPS.items() if g != "knee_extensors" for m in ms]
    d = wide_df[["clinical_diagnosis"]].copy()
    d["ke_ff"] = volume_weighted_ff(wide_df, MUSCLE_GROUPS["knee_extensors"])
    d["rest_ff"] = volume_weighted_ff(wide_df, rest)
    return within_dx_coupling(d, [("Knee-extensor FF vs FF of the other eight groups", "ke_ff", "rest_ff")], diagnoses, n_perm, seed)

# ---------------------------------------

def plot_disease_coupling(res, diagnoses=("FSHD", "GNE"), figsize=None):
    # within-disease Spearman rho with Fisher-z (Bonett-Wright) 95% CIs, * means 95% CI excludes 0
    res = res.reset_index(drop=True)
    n = len(res)
    fig, ax = plt.subplots(figsize=figsize or (FIG_W_DOUBLE, 0.55 * n + 0.8))
    y, off, h = np.arange(n)[::-1].astype(float), 0.18, 0.32
    for i, d in enumerate(diagnoses):
        yy, c = y + off * (1 - 2 * i), DIAGNOSIS_COLORS[d]
        ax.barh(yy, res[f"rho_{d}"], h, color=c, zorder=2, label=f"{d} (n = {res[f'n_{d}'].max()})")
        ax.hlines(yy, res[f"lo_{d}"], res[f"hi_{d}"], color=c, linewidth=1, zorder=1)
        for yi, r, lo, hi in zip(yy, res[f"rho_{d}"], res[f"lo_{d}"], res[f"hi_{d}"]):
            if lo > 0 or hi < 0:
                ax.text(hi + 0.03 if r > 0 else lo - 0.03, yi, "*", ha="left" if r > 0 else "right", va="center", fontsize=10)
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8, zorder=0)
    ax.set_xlim(-1.15, 1.15)
    ax.tick_params(labelsize=7)
    ax.tick_params(axis="y", length=0)
    sns.despine(ax=ax, left=True)
    ax.set_yticks(y, res["pair"], fontsize=7)
    ax.set_xlabel("Spearman ρ with mapped composite FF", fontsize=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(diagnoses), frameon=False, fontsize=8)
    fig.tight_layout()
    return fig