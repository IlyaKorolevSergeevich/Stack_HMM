import os
import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

FRAME_CSV = "./data/frame_features_train.csv"
OUTPUT_DIR = "./results/model_inspection"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HMM_FEATURES = [
    "head_area_norm", "head_len_norm", "ear_asym_norm",
    "head_angle_sin", "head_angle_cos",
    "head_body_diff_sin", "head_body_diff_cos",
    "hb_speed", "angular_speed",
]

K_TOP = 4
K_SUB = 2
MIN_RUN_FRAMES = 10
MIN_SUB_FRAMES = 200
CLIP_Z = 3.0
COV_TYPE = "diag"
N_ITER = 500
TOL = 1e-4
MIN_COVAR = 0.05
N_SEEDS = 10

def decode_blocks(model, X, lengths):
    out, i = [], 0
    for L in lengths:
        _, s = model.decode(X[i:i + L], algorithm="viterbi")
        out.append(s)
        i += L
    return np.concatenate(out)

def run_bounds(labels, codes):
    change = np.r_[True, (labels[1:] != labels[:-1]) | (codes[1:] != codes[:-1])]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(labels))
    return starts, ends

def smooth_short_runs(labels, codes, min_len, max_iter=10):
    labels = labels.copy()
    for _ in range(max_iter):
        starts, ends = run_bounds(labels, codes)
        lens = ends - starts
        changed = False
        for i in np.flatnonzero(lens < min_len):
            cands = []
            if i > 0 and codes[starts[i - 1]] == codes[starts[i]]: 
                cands.append(i - 1)
            if i < len(starts) - 1 and codes[starts[i + 1]] == codes[starts[i]]: 
                cands.append(i + 1)
            if not cands: 
                continue
            j = max(cands, key=lambda c: lens[c])
            labels[starts[i]:ends[i]] = labels[starts[j]]
            changed = True
        if not changed: 
            break
    return labels

def fit_best_model(X, lengths, K):
    best, best_ll = None, -np.inf
    for seed in range(N_SEEDS):
        m = GaussianHMM(n_components=K, covariance_type=COV_TYPE, n_iter=N_ITER,
                        tol=TOL, min_covar=MIN_COVAR, random_state=seed)
        try:
            m.fit(X, lengths)
            ll = m.score(X, lengths)
            if ll > best_ll: 
                best, best_ll = m, ll
        except Exception:
            continue
    return best, best_ll

print("=== LOADING DATA ===")
df = pd.read_csv(FRAME_CSV, sep=";", decimal=",")
df = df.dropna(subset=HMM_FEATURES + ["mouse_parsed", "video", "frame"])

df[HMM_FEATURES] = (df.groupby("mouse_parsed")[HMM_FEATURES]
                    .transform(lambda s: (s - s.mean()) / s.std()))
df[HMM_FEATURES] = df[HMM_FEATURES].clip(-CLIP_Z, CLIP_Z)
df = df.sort_values(["mouse_parsed", "video", "frame"]).reset_index(drop=True)

X = df[HMM_FEATURES].values
lengths = df.groupby(["mouse_parsed", "video"], sort=False).size().values
codes = pd.factorize(df["mouse_parsed"] + "|" + df["video"])[0]

print("=== TRAINING MACRO-STATES ===")
top_model, _ = fit_best_model(X, lengths, K_TOP)

speed_idx = HMM_FEATURES.index('hb_speed')
sort_idx = np.argsort(top_model.means_[:, speed_idx])
top_model.means_ = top_model.means_[sort_idx]
top_model.transmat_ = top_model.transmat_[sort_idx, :][:, sort_idx]
top_model.startprob_ = top_model.startprob_[sort_idx]

raw_top = decode_blocks(top_model, X, lengths)
top = smooth_short_runs(raw_top, codes, MIN_RUN_FRAMES)

print("=== TRAINING MICRO-STATES ===")
run_starts, run_ends = run_bounds(top, codes)
run_top, run_len = top[run_starts], run_ends - run_starts
run_id = np.repeat(np.arange(len(run_starts)), run_len)

sub_models = {}
for k in range(K_TOP):
    good_runs = np.flatnonzero(run_top == k)
    n_frames = run_len[good_runs].sum()
    if n_frames < MIN_SUB_FRAMES:
        sub_models[k] = (1, None)
        continue

    X_k = X[np.isin(run_id, good_runs)]
    m, _ = fit_best_model(X_k, run_len[good_runs], K_SUB)

    if m is None:
        sub_models[k] = (1, None)
        continue

    sub_sort_idx = np.argsort(m.means_[:, speed_idx])
    m.means_ = m.means_[sub_sort_idx]
    m.transmat_ = m.transmat_[sub_sort_idx, :][:, sub_sort_idx]
    m.startprob_ = m.startprob_[sub_sort_idx]
    sub_models[k] = (K_SUB, m)

print("=== SAVING MODELS AND PARAMETERS ===")
K_SUB_dict = {k: sub_models[k][0] for k in range(K_TOP)}
model_dict = {
    "top": top_model,
    "sub": {k: sub_models[k][1] for k in range(K_TOP)},
    "K_TOP": K_TOP, 
    "K_SUB": K_SUB_dict, 
    "features": HMM_FEATURES
}
joblib.dump(model_dict, os.path.join(OUTPUT_DIR, "frozen_hhmm_model.pkl"))

pd.DataFrame(top_model.means_, columns=HMM_FEATURES, index=[f"T{k}" for k in range(K_TOP)]).round(3).to_csv(
    os.path.join(OUTPUT_DIR, "level1_macro_emissions.csv"), sep=";", decimal=",")
pd.DataFrame(top_model.transmat_, index=[f"T{k}" for k in range(K_TOP)], columns=[f"T{k}" for k in range(K_TOP)]).round(3).to_csv(
    os.path.join(OUTPUT_DIR, "level1_macro_transitions.csv"), sep=";", decimal=",")

for k in range(K_TOP):
    K_sub_val, m = sub_models[k]
    if m is None: 
        continue
    names = [f"T{k}.S{j}" for j in range(K_sub_val)]
    pd.DataFrame(m.means_, columns=HMM_FEATURES, index=names).round(3).to_csv(
        os.path.join(OUTPUT_DIR, f"level2_T{k}_emissions.csv"), sep=";", decimal=",")
    pd.DataFrame(m.transmat_, index=names, columns=names).round(3).to_csv(
        os.path.join(OUTPUT_DIR, f"level2_T{k}_transitions.csv"), sep=";", decimal=",")

print(f"All files successfully saved to: {OUTPUT_DIR}")