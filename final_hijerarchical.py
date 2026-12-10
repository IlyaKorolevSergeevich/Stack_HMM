import os
import glob
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

NEW_DATA_FOLDER = "./data/short_protocol_features"
OUTPUT_CSV = "./results/short_protocol/new_mice_states_hier.csv"
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

HMM_FEATURES = [
    "head_area_norm", "head_len_norm", "ear_asym_norm",
    "head_angle_sin", "head_angle_cos",
    "head_body_diff_sin", "head_body_diff_cos",
    "hb_speed", "angular_speed",
]

K_TOP = 4
K_SUB = 2
CLIP_Z = 3.0
MIN_RUN_FRAMES = 10

print("=== LOADING SHORT-PROTOCOL DATA ===")
csv_files = glob.glob(os.path.join(NEW_DATA_FOLDER, "*.csv"))
dfs = []
for f in csv_files:
    df_temp = pd.read_csv(f, sep=";", decimal=",")
    file_id = os.path.basename(f).replace("frame_features_", "").replace("_v2", "").replace(".csv", "")
    df_temp["mouse_parsed"] = file_id
    dfs.append(df_temp)

df = pd.concat(dfs, ignore_index=True)
df = df.dropna(subset=HMM_FEATURES + ["mouse_parsed", "video", "frame"])

df[HMM_FEATURES] = (df.groupby("mouse_parsed")[HMM_FEATURES]
                    .transform(lambda s: (s - s.mean()) / s.std()))
df[HMM_FEATURES] = df[HMM_FEATURES].clip(-CLIP_Z, CLIP_Z)
df = df.sort_values(["mouse_parsed", "video", "frame"]).reset_index(drop=True)

X = df[HMM_FEATURES].values
lengths = df.groupby(["mouse_parsed", "video"], sort=False).size().values
codes = pd.factorize(df["mouse_parsed"] + "|" + df["video"])[0]

print("=== TRAINING LEVEL 1: MACRO-STATES ===")
best_top, best_ll = None, -np.inf
for seed in range(10):
    m = GaussianHMM(n_components=K_TOP, covariance_type="diag", n_iter=500, tol=1e-4, random_state=seed)
    try:
        m.fit(X, lengths)
        ll = m.score(X, lengths)
        if ll > best_ll: 
            best_top, best_ll = m, ll
    except Exception:
        continue

speed_idx = HMM_FEATURES.index('hb_speed')
sort_idx = np.argsort(best_top.means_[:, speed_idx])
best_top.means_ = best_top.means_[sort_idx]
best_top.transmat_ = best_top.transmat_[sort_idx, :][:, sort_idx]
best_top.startprob_ = best_top.startprob_[sort_idx]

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

raw_top = decode_blocks(best_top, X, lengths)
top = raw_top.copy()

for _ in range(10):
    starts, ends = run_bounds(top, codes)
    lens = ends - starts
    changed = False
    for i in np.flatnonzero(lens < MIN_RUN_FRAMES):
        cands = []
        if i > 0 and codes[starts[i - 1]] == codes[starts[i]]: 
            cands.append(i - 1)
        if i < len(starts) - 1 and codes[starts[i + 1]] == codes[starts[i]]: 
            cands.append(i + 1)
        if not cands: 
            continue
        j = max(cands, key=lambda c: lens[c])
        top[starts[i]:ends[i]] = top[starts[j]]
        changed = True
    if not changed: 
        break

print("=== TRAINING LEVEL 2: MICRO-STATES ===")
run_starts, run_ends = run_bounds(top, codes)
run_top = top[run_starts]
run_len = run_ends - run_starts
run_id = np.repeat(np.arange(len(run_starts)), run_len)

sub_models = {}
for k in range(K_TOP):
    good_runs = np.flatnonzero(run_top == k)
    if run_len[good_runs].sum() < 200:
        sub_models[k] = (1, None)
        continue

    X_k = X[np.isin(run_id, good_runs)]
    m_sub = GaussianHMM(n_components=K_SUB, covariance_type="diag", n_iter=500, random_state=42)
    m_sub.fit(X_k, run_len[good_runs])

    sub_sort = np.argsort(m_sub.means_[:, speed_idx])
    m_sub.means_ = m_sub.means_[sub_sort]
    m_sub.transmat_ = m_sub.transmat_[sub_sort, :][:, sub_sort]
    sub_models[k] = (K_SUB, m_sub)

print("=== DECODING AND SAVING ===")
sub_label = np.zeros(len(df), dtype=int)
for r in range(len(run_starts)):
    k = run_top[r]
    model = sub_models[k][1]
    if model is None: 
        continue
    s, e = run_starts[r], run_ends[r]
    _, js = model.decode(X[s:e], algorithm="viterbi")
    sub_label[s:e] = js

df_out = df.copy()
df_out["top_state"] = top
df_out["hier_state"] = [f"T{t}.S{j}" for t, j in zip(top, sub_label)]

df_out.to_csv(OUTPUT_CSV, sep=";", decimal=",", index=False)
print(f"Saved: {OUTPUT_CSV}")