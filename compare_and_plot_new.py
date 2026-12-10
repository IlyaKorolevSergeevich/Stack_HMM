import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import ols
from scipy.stats import wilcoxon
import pingouin as pg

FILE = "./results/short_protocol/new_mice_states_hier.csv"
OUTPUT_DIR = "./results/short_protocol/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=== LOADING DATA ===")
df = pd.read_csv(FILE, sep=";", decimal=",")

df["condition"] = np.select(
    [df["video"].str.contains("_black_", case=False, regex=False),
     df["video"].str.contains("_stim", case=False, regex=False)],
    ["baseline", "stim"], default="other")

def get_group(video_name):
    name = str(video_name).strip().lower()
    if name.startswith("top"): 
        name = name[3:]
    if name.startswith("c3h"): 
        return "blind"
    if name.startswith("cba"): 
        return "sighted"
    return "unknown"

df["group"] = df["video"].apply(get_group)

state_counts = df.groupby(['mouse_parsed', 'video', 'group', 'condition', 'top_state']).size().unstack(fill_value=0)

for state in range(6):
    if state not in state_counts.columns:
        state_counts[state] = 0

state_counts = state_counts[sorted(state_counts.columns)]
state_fracs = state_counts.div(state_counts.sum(axis=1), axis=0)
state_fracs.columns = [f"frac_T{c}" for c in state_fracs.columns]

video_summary = state_fracs.reset_index()
df_mouse = video_summary.groupby(['mouse_parsed', 'group', 'condition']).mean(numeric_only=True).reset_index()

def cohens_dz(x, y):
    diff = y - x
    return np.mean(diff) / np.std(diff, ddof=1)

def analyze_group(group_name):
    print(f"\n{'=' * 50}\nANALYZING GROUP: {group_name}\n{'=' * 50}")
    df_g = df_mouse[df_mouse["group"] == group_name]
    if df_g.empty:
        return

    mice_dark = set(df_g[df_g['condition'] == 'baseline']['mouse_parsed'])
    mice_light = set(df_g[df_g['condition'] == 'stim']['mouse_parsed'])
    common_mice = list(mice_dark.intersection(mice_light))

    if len(common_mice) < 1:
        return

    df_pair = df_g[df_g['mouse_parsed'].isin(common_mice)].copy()
    df_dark = df_pair[df_pair['condition'] == 'baseline'].set_index('mouse_parsed')
    df_light = df_pair[df_pair['condition'] == 'stim'].set_index('mouse_parsed')

    features = [c for c in df_mouse.columns if c.startswith('frac_T')]
    results = []

    for feat in features:
        a = df_dark.loc[common_mice, feat].values
        b = df_light.loc[common_mice, feat].values

        if np.all(a == 0) and np.all(b == 0):
            p_val = np.nan
        else:
            try:
                if feat == "frac_T0":
                    _, p_val = wilcoxon(a, b, alternative='greater')
                else:
                    _, p_val = wilcoxon(a, b, alternative='less')
            except ValueError:
                p_val = np.nan

        results.append({"feature": feat, "p_value": p_val})

    res_df = pd.DataFrame(results)

    all_states = [c for c in df_pair.columns if c.startswith('frac_T')]

    for feat in all_states:
        state_name = feat.replace('frac_', '')
        title = f"Share of {state_name}"

        plt.figure(figsize=(6, 5))
        df_plot = df_pair.copy()
        df_plot['condition_ru'] = df_plot['condition'].map({'baseline': 'Darkness', 'stim': 'Light'})

        sns.lineplot(data=df_plot, x="condition_ru", y=feat, hue="mouse_parsed",
                     palette="tab10", marker="o", markersize=10, linewidth=2, legend=False)
        sns.scatterplot(data=df_plot, x="condition_ru", y=feat, hue="mouse_parsed",
                        palette="tab10", s=150, edgecolor="black", linewidth=1, legend=False)

        medians = df_plot.groupby("condition_ru")[feat].median()
        for i, cond in enumerate(["Darkness", "Light"]):
            if cond in medians:
                med = medians[cond]
                plt.plot([i - 0.15, i + 0.15], [med, med], color="black", linewidth=4, zorder=10)

        p_val_series = res_df[res_df['feature'] == feat]['p_value']
        p_val = p_val_series.values[0] if not p_val_series.empty else np.nan

        plt.title(f"{group_name.capitalize()}: {title}\np = {p_val:.4f}")
        plt.xlabel("")
        plt.ylabel("Average fraction of time")
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"paired_{group_name}_{feat}.png"), dpi=300)
        plt.close()

analyze_group("sighted")
analyze_group("blind")

print("\n=== MIXED ANOVA AND EFFECT SIZES ===")
for feat in ["frac_T0", "frac_T1"]:
    df_anova = df_mouse.dropna(subset=[feat]).copy()
    aov = pg.mixed_anova(data=df_anova, dv=feat, within='condition', between='group', subject='mouse_parsed')
    print(f"\nResults for {feat}:\n{aov.round(4)}")

print("\n=== COHEN'S D_Z ===")
for group_name in ["sighted", "blind"]:
    df_g = df_mouse[df_mouse["group"] == group_name]
    mice_dark = set(df_g[df_g['condition'] == 'baseline']['mouse_parsed'])
    mice_light = set(df_g[df_g['condition'] == 'stim']['mouse_parsed'])
    common = list(mice_dark.intersection(mice_light))
    if not common:
        continue
    
    df_dark = df_g[df_g['condition'] == 'baseline'].set_index('mouse_parsed').loc[common]
    df_light = df_g[df_g['condition'] == 'stim'].set_index('mouse_parsed').loc[common]

    for feat in ["frac_T0", "frac_T1"]:
        d = cohens_dz(df_dark[feat].values, df_light[feat].values)
        print(f"{group_name.capitalize()} - {feat}: Cohen's d_z = {d:.2f}")

print(f"\nPlots saved to: {OUTPUT_DIR}")