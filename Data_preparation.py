import os
import glob
import re
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

# === SECTION 1: CONFIGURATION ===
ROOT_DLC_FOLDER = "./data/raw_dlc"
OUTPUT_CSV = "./data/processed/final_frame_features.csv"
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

FPS = 30
LIKELIHOOD_THRESHOLD = 0.70
SMOOTH_WINDOW = 5
POS_SMOOTH_WINDOW = 7
EPS = 1e-6

REQUIRED_BODYPARTS = ["left_ear_base", "right_ear_base", "head_base", "tail_base"]

GROUP_BY_PREFIX = {"c3h": "blind", "cba": "sighted"}

VIDEO_MOUSE_OVERRIDES = {
    "cbalong3_black_002": "cbalong4", "cbalong3_black_004": "cbalong4", 
    "cbalong3_black_006": "cbalong4", "cbalong3_black_008": "cbalong4", 
    "cbalong3_black_010": "cbalong4", "cbalong3_black_012": "cbalong4",
    "cbalong3_stim001_0_200_left_20261123_184022": "cbalong4",
    "cbalong3_stim002_0_200_right_20261123_184138": "cbalong4",
    "cbalong3_stim003_0_200_left_20261123_184253": "cbalong4",
    "cbalong3_stim004_0_200_right_20261123_184409": "cbalong4",
    "cbalong3_stim005_0_200_left_20261123_184524": "cbalong4",
    "cbalong3_stim006_0_200_right_20261123_184640": "cbalong4",
}

# === SECTION 2: HELPER FUNCTIONS ===
def wrap_angle(a):
    return (a + 180) % 360 - 180

def rolling_mean(series, w):
    return series.rolling(w, center=True, min_periods=1).mean()

def smooth_array(x, w):
    return rolling_mean(pd.Series(x), w).values

def detect_separator(file_path):
    try:
        with open(file_path, "r", encoding="utf-8-sig") as f:
            first_line = f.readline()
    except UnicodeDecodeError:
        with open(file_path, "r", encoding="utf-8") as f:
            first_line = f.readline()
    return ";" if first_line.count(";") > first_line.count(",") else ","

def detect_header_levels(file_path, sep):
    for levels in [3, 2, 1]:
        try:
            if levels == 1:
                df = pd.read_csv(file_path, sep=sep, header=0, nrows=5)
            else:
                df = pd.read_csv(file_path, sep=sep, header=list(range(levels)), nrows=5)
            col_strings = [str(c).lower() for c in df.columns]
            if any(("x" in c or "likelihood" in c) for c in col_strings):
                return levels
        except Exception:
            continue
    return 1

def flatten_columns(df):
    new_cols = []
    for col in df.columns:
        if isinstance(col, str):
            new_cols.append(col)
            continue
        parts = [str(p) for p in col if str(p).lower() not in ("nan", "none", "")]
        bodypart, coord = None, None
        for p in parts:
            pl = p.lower()
            if pl in ("x", "y", "likelihood"):
                coord = pl
            elif pl == "coords":
                coord = "coords"
            elif pl == "bodyparts" or pl.startswith("dlc") or pl.startswith("resnet") or pl.startswith("snapshot"):
                continue
            else:
                if bodypart is None:
                    bodypart = p
        if bodypart is None:
            new_cols.append("_".join(parts) if parts else "unnamed")
        elif coord is None:
            new_cols.append(bodypart)
        else:
            new_cols.append(f"{bodypart}_{coord}")
    df.columns = new_cols
    return df

def get_mouse_id(video_name):
    v = str(video_name).strip().lower()
    for pat, m in VIDEO_MOUSE_OVERRIDES.items():
        if v.startswith(pat): 
            return m
    base = v.split("_")[0]
    if base.startswith("top"): 
        base = base[3:]
    return base if base else "unknown"

def get_group(mouse_parsed):
    m = str(mouse_parsed).lower()
    for prefix, group in GROUP_BY_PREFIX.items():
        if m.startswith(prefix):
            return group
    return "unknown"

# === SECTION 3: LOAD AND MERGE RAW DLC DATA ===
print("=== LOADING AND MERGING DLC DATA ===")
files = sorted(glob.glob(os.path.join(ROOT_DLC_FOLDER, "**", "*filtered.csv"), recursive=True))
if not files:
    raise FileNotFoundError(f"No DLC filtered files found in {ROOT_DLC_FOLDER}")

all_raw_data = []
for file in files:
    sep = detect_separator(file)
    levels = detect_header_levels(file, sep)
    
    try:
        if levels == 1:
            df = pd.read_csv(file, sep=sep, header=0)
        else:
            df = pd.read_csv(file, sep=sep, header=list(range(levels)))
    except Exception as e:
        print(f"Skipping {os.path.basename(file)}: {e}")
        continue

    df = flatten_columns(df)
    
    if "bodyparts_coords" in df.columns:
        df = df[df["bodyparts_coords"].astype(str).str.lower() != "coords"].reset_index(drop=True)

    raw_name = os.path.splitext(os.path.basename(file))[0]
    video_name = re.split(r"DLC_", raw_name, maxsplit=1, flags=re.IGNORECASE)[0]
    video_name = re.sub(r"_filtered$", "", video_name, flags=re.IGNORECASE)

    if "video" in df.columns: df = df.drop(columns=["video"])
    if "frame" in df.columns: df = df.drop(columns=["frame"])

    df.insert(0, "video", video_name)
    df.insert(1, "frame", range(len(df)))
    all_raw_data.append(df)

merged_raw = pd.concat(all_raw_data, ignore_index=True, sort=False)
merged_raw["mouse_parsed"] = merged_raw["video"].apply(get_mouse_id)
merged_raw["group"] = merged_raw["mouse_parsed"].apply(get_group)

print(f"Merged {len(files)} files. Total rows: {len(merged_raw)}")

for col in merged_raw.columns:
    if col not in ("video", "mouse_parsed", "group"):
        if merged_raw[col].dtype == object:
            merged_raw[col] = pd.to_numeric(merged_raw[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")

# === SECTION 4: FEATURE EXTRACTION ===
print("\n=== EXTRACTING KINEMATIC FEATURES ===")
all_frames = []

for video in merged_raw["video"].unique():
    d = merged_raw[merged_raw["video"] == video].copy().sort_values("frame").reset_index(drop=True)
    n_raw = len(d)
    if n_raw == 0:
        continue

    interp_mask = np.zeros(n_raw, dtype=bool)
    n_low_conf = np.zeros(n_raw, dtype=int)

    for bp in REQUIRED_BODYPARTS:
        lk_col = f"{bp}_likelihood"
        if lk_col not in d.columns:
            continue
        bad = (d[lk_col] < LIKELIHOOD_THRESHOLD).values
        interp_mask |= bad
        n_low_conf += bad.astype(int)
        for ax in ("x", "y"):
            col = f"{bp}_{ax}"
            if col in d.columns:
                d.loc[bad, col] = np.nan
                d[col] = d[col].interpolate(limit_direction="both")

    frame_valid = (n_low_conf <= 1)
    lk_cols = [f"{bp}_likelihood" for bp in REQUIRED_BODYPARTS if f"{bp}_likelihood" in d.columns]
    mean_likelihood = d[lk_cols].mean(axis=1).values if lk_cols else np.full(n_raw, np.nan)

    def pos(name):
        return smooth_array(d[name].values, POS_SMOOTH_WINDOW)

    Lx, Ly = pos("left_ear_base_x"), pos("left_ear_base_y")
    Rx, Ry = pos("right_ear_base_x"), pos("right_ear_base_y")
    Hx, Hy = pos("head_base_x"), pos("head_base_y")
    Tx, Ty = pos("tail_base_x"), pos("tail_base_y")

    t = d["frame"].values.astype(float) / FPS

    ear_mid_x, ear_mid_y = (Lx + Rx) / 2.0, (Ly + Ry) / 2.0
    ear_dx, ear_dy = Rx - Lx, Ry - Ly
    head_dx, head_dy = -ear_dy, ear_dx

    angle_raw = np.degrees(np.arctan2(head_dy, head_dx))
    body_angle = np.degrees(np.arctan2(Hy - Ty, Hx - Tx))

    diff1 = np.abs(wrap_angle(angle_raw - body_angle))
    diff2 = np.abs(wrap_angle(angle_raw + 180 - body_angle))
    head_angle = np.where(diff1 < diff2, angle_raw, wrap_angle(angle_raw + 180))

    ha_rad = np.radians(head_angle)
    head_angle_sin = np.sin(ha_rad)
    head_angle_cos = np.cos(ha_rad)

    hbd_rad = np.radians(wrap_angle(head_angle - body_angle))
    head_body_diff_sin = np.sin(hbd_rad)
    head_body_diff_cos = np.cos(hbd_rad)

    head_area = 0.5 * np.abs((Lx - Hx) * (Ry - Hy) - (Rx - Hx) * (Ly - Hy))
    ear_line = np.sqrt((Rx - Lx) ** 2 + (Ry - Ly) ** 2) + EPS
    head_len = np.sqrt((ear_mid_x - Hx) ** 2 + (ear_mid_y - Hy) ** 2) + EPS

    head_area_norm = head_area / (ear_line * head_len)
    head_len_norm = head_len / ear_line

    d_L = np.sqrt((Lx - Hx) ** 2 + (Ly - Hy) ** 2)
    d_R = np.sqrt((Rx - Hx) ** 2 + (Ry - Hy) ** 2)
    ear_asym_norm = (d_L - d_R) / (d_L + d_R + EPS)

    hb_vx = np.gradient(Hx, t)
    hb_vy = np.gradient(Hy, t)
    hb_speed = np.sqrt(hb_vx ** 2 + hb_vy ** 2)

    d_angle = wrap_angle(np.diff(np.concatenate([[head_angle[0]], head_angle])))
    dt = np.diff(np.concatenate([[t[0]], t]))
    dt = np.where(dt > 0, dt, 1.0 / FPS)
    angular_speed = d_angle / dt

    out = pd.DataFrame({
        "video": video,
        "mouse_parsed": d["mouse_parsed"].iloc[0],
        "group": d["group"].iloc[0],
        "frame": d["frame"].values,
        "time_s": t,
        "head_area_norm": head_area_norm,
        "head_len_norm": head_len_norm,
        "ear_asym_norm": ear_asym_norm,
        "head_angle_sin": head_angle_sin,
        "head_angle_cos": head_angle_cos,
        "head_body_diff_sin": head_body_diff_sin,
        "head_body_diff_cos": head_body_diff_cos,
        "hb_speed": hb_speed,
        "angular_speed": angular_speed,
        "mean_likelihood": mean_likelihood,
        "n_low_conf": n_low_conf,
        "interp_mask": interp_mask,
        "frame_valid": frame_valid,
    })
    all_frames.append(out)
    print(f"  {video}: {n_raw} frames processed")

# === SECTION 5: SMOOTHING AND SAVING ===
if not all_frames:
    raise SystemExit("Nothing extracted.")

frames_df = pd.concat(all_frames, ignore_index=True)

SMOOTH_COLS = [
    "head_area_norm", "head_len_norm", "ear_asym_norm",
    "head_angle_sin", "head_angle_cos",
    "head_body_diff_sin", "head_body_diff_cos",
    "hb_speed", "angular_speed",
]

for c in SMOOTH_COLS:
    frames_df[c] = (
        frames_df.groupby("video", sort=False)[c]
        .transform(lambda s: rolling_mean(s, SMOOTH_WINDOW))
    )

frames_df["condition"] = np.select(
    [frames_df["video"].str.contains("_black_", case=False, regex=False),
     frames_df["video"].str.contains("_stim", case=False, regex=False)],
    ["baseline", "stim"], default="other")

frames_df["stim_dir"] = np.select(
    [frames_df["video"].str.endswith("_left"), frames_df["video"].str.endswith("_right")],
    ["left", "right"], default="")

frames_df.to_csv(OUTPUT_CSV, sep=";", decimal=",", index=False)
print(f"\nFinal dataset saved: {OUTPUT_CSV}")
print(f"Total rows: {len(frames_df)}")
print(f"Mice counts: {frames_df['mouse_parsed'].value_counts().to_dict()}")