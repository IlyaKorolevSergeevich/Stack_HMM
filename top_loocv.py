import os
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import f1_score, confusion_matrix
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

TRAIN_CSV = "./data/frame_features_train.csv"
OUTPUT_DIR = "./results/loocv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HMM_FEATURES = [
    "head_area_norm", "head_len_norm", "ear_asym_norm", 
    "head_angle_sin", "head_angle_cos",
    "head_body_diff_sin", "head_body_diff_cos", 
    "hb_speed", "angular_speed"
]
K_TOP = 4
K_SUB = 2
CLIP_Z = 3.0
MIN_RUN_FRAMES = 10

def run_bounds(labels, codes):
    change = np.r_[True, (labels[1:] != labels[:-1]) | (codes[1:] != codes[:-1])]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(labels))
    return starts, ends

def smooth_short_runs(labels, codes, min_len):
    labels = labels.copy()
    for _ in range(10):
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

def train_model(df_train, K, is_flat=False):
    X = df_train[HMM_FEATURES].values
    lengths = df_train.groupby(["mouse_parsed", "video"], sort=False).size().values
    codes = pd.factorize(df_train["mouse_parsed"] + "|" + df_train["video"])[0]

    top_model = GaussianHMM(n_components=K, covariance_type="diag", n_iter=500, random_state=42)
    top_model.fit(X, lengths)

    speed_idx = HMM_FEATURES.index('hb_speed')
    sort_idx = np.argsort(top_model.means_[:, speed_idx])
    top_model.means_ = top_model.means_[sort_idx]
    top_model.transmat_ = top_model.transmat_[sort_idx, :][:, sort_idx]
    top_model.startprob_ = top_model.startprob_[sort_idx]

    out, i = [], 0
    for L in lengths:
        _, s = top_model.decode(X[i:i + L], algorithm="viterbi")
        out.append(s)
        i += L
    raw_top = np.concatenate(out)
    top = smooth_short_runs(raw_top, codes, MIN_RUN_FRAMES)

    if is_flat: 
        return top

    run_starts, run_ends = run_bounds(top, codes)
    run_top = top[run_starts]
    run_len = run_ends - run_starts
    run_id = np.repeat(np.arange(len(run_starts)), run_len)

    sub_models = {}
    for k in range(K):
        good_runs = np.flatnonzero(run_top == k)
        if run_len[good_runs].sum() < 100:
            sub_models[k] = None
            continue
        X_k = X[np.isin(run_id, good_runs)]
        m_sub = GaussianHMM(n_components=K_SUB, covariance_type="diag", n_iter=500, random_state=42)
        m_sub.fit(X_k, run_len[good_runs])
        sub_sort = np.argsort(m_sub.means_[:, speed_idx])
        m_sub.means_ = m_sub.means_[sub_sort]
        m_sub.transmat_ = m_sub.transmat_[sub_sort, :][:, sub_sort]
        sub_models[k] = m_sub

    return {"top_model": top_model, "sub_models": sub_models}

def predict_model(models, df_test):
    X = df_test[HMM_FEATURES].values
    lengths = df_test.groupby(["mouse_parsed", "video"], sort=False).size().values
    codes = pd.factorize(df_test["mouse_parsed"] + "|" + df_test["video"])[0]

    out, i = [], 0
    for L in lengths:
        _, s = models["top_model"].decode(X[i:i + L], algorithm="viterbi")
        out.append(s)
        i += L
    top = smooth_short_runs(np.concatenate(out), codes, MIN_RUN_FRAMES)

    run_starts, run_ends = run_bounds(top, codes)
    run_top = top[run_starts]
    sub_label = np.zeros(len(df_test), dtype=int)

    for r in range(len(run_starts)):
        k = run_top[r]
        model = models["sub_models"].get(k)
        if model is None: 
            continue
        s, e = run_starts[r], run_ends[r]
        _, js = model.decode(X[s:e], algorithm="viterbi")
        sub_label[s:e] = js

    return top * K_SUB + sub_label

print("=== LOADING AND PREPARING DATA ===")
df = pd.read_csv(TRAIN_CSV, sep=";", decimal=",")
df = df.dropna(subset=HMM_FEATURES + ["mouse_parsed", "video", "frame"])

g_mean = df[HMM_FEATURES].mean()
g_std = df[HMM_FEATURES].std()
df[HMM_FEATURES] = (df[HMM_FEATURES] - g_mean) / g_std
df[HMM_FEATURES] = df[HMM_FEATURES].clip(-CLIP_Z, CLIP_Z)
df = df.sort_values(["mouse_parsed", "video", "frame"]).reset_index(drop=True)
mice = df["mouse_parsed"].unique()

print("=== TRAINING REFERENCE MODEL ===")
ref_models = train_model(df, K_TOP, is_flat=False)
df["ref_hier_id"] = predict_model(ref_models, df)
df["ref_top"] = df["ref_hier_id"] // K_SUB

results = []
f1_hier_list = []
f1_flat_list = []

print("=== RUNNING LOOCV AND CALCULATING METRICS ===")
for test_mouse in mice:
    print(f"Testing held-out animal: {test_mouse}...")
    train_df = df[df["mouse_parsed"] != test_mouse].copy()
    test_df = df[df["mouse_parsed"] == test_mouse].copy()
    ref_top = test_df["ref_top"].values

    models_hier = train_model(train_df, K_TOP, is_flat=False)
    pred_hier = predict_model(models_hier, test_df)
    pred_hier_top = pred_hier // K_SUB

    cm_h = confusion_matrix(ref_top, pred_hier_top, labels=range(K_TOP))
    row_ind, col_ind = linear_sum_assignment(-cm_h)
    map_h = {col: row for row, col in zip(row_ind, col_ind)}
    pred_h_aligned = np.array([map_h.get(p, p) for p in pred_hier_top])

    t2_pct = (pred_hier_top == 2).mean() * 100

    ref_frac = pd.Series(ref_top).value_counts(normalize=True).reindex(range(K_TOP), fill_value=0)
    pred_frac = pd.Series(pred_h_aligned).value_counts(normalize=True).reindex(range(K_TOP), fill_value=0)
    mae_h = np.sum(np.abs(ref_frac - pred_frac)) / 3 * 100

    f1_h = f1_score(ref_top, pred_h_aligned, average='macro', labels=range(K_TOP), zero_division=0)

    X_train = train_df[HMM_FEATURES].values
    lengths_train = train_df.groupby(["mouse_parsed", "video"], sort=False).size().values
    flat_model = GaussianHMM(n_components=4, covariance_type="diag", n_iter=500, random_state=42)
    flat_model.fit(X_train, lengths_train)

    X_test = test_df[HMM_FEATURES].values
    lengths_test = test_df.groupby(["mouse_parsed", "video"], sort=False).size().values
    out, i = [], 0
    for L in lengths_test:
        _, s = flat_model.decode(X_test[i:i + L], algorithm="viterbi")
        out.append(s)
        i += L
    flat_pred = np.concatenate(out)

    cm_f = confusion_matrix(ref_top, flat_pred, labels=range(4))
    row_ind, col_ind = linear_sum_assignment(-cm_f)
    map_f = {col: row for row, col in zip(row_ind, col_ind)}
    flat_al = np.array([map_f.get(p, p) for p in flat_pred])

    pred_frac_f = pd.Series(flat_al).value_counts(normalize=True).reindex(range(4), fill_value=0)
    mae_f = np.sum(np.abs(ref_frac - pred_frac_f)) / 3 * 100

    f1_f = f1_score(ref_top, flat_al, average='macro', labels=range(4), zero_division=0)

    f1_hier_list.append(f1_h)
    f1_flat_list.append(f1_f)

    results.append({
        "Mouse": test_mouse, 
        "T2_pct": round(t2_pct, 1),
        "F1_H": round(f1_h, 3), 
        "F1_F": round(f1_f, 3),
        "MAE_H": round(mae_h, 1), 
        "MAE_F": round(mae_f, 1)
    })

res_df = pd.DataFrame(results)
print("\n=== FINAL TABLE ===")
print(res_df.to_string(index=False))

stat, p_val = wilcoxon(f1_hier_list, f1_flat_list, alternative='greater')
print(f"\nWilcoxon signed-rank test (F1_H > F1_F): p = {p_val:.4f}")

res_df.to_csv(os.path.join(OUTPUT_DIR, "final_metrics_table.csv"), index=False)
print(f"Results saved to: {OUTPUT_DIR}/final_metrics_table.csv")