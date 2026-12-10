# Two-Level Hidden Markov Model Pipeline for Behavioral Segmentation

This repository contains a Python-based pipeline for analyzing animal behavior from pose-estimation data. It converts raw DeepLabCut (DLC) coordinates into biologically meaningful behavioral states using a two-level Gaussian Hidden Markov Model (H-HMM). 

The pipeline includes data preparation, feature engineering, model training, cross-validation, and statistical analysis of behavioral states across different experimental conditions (e.g., light vs. darkness).

## Repository Structure & Workflow

The scripts are designed to be run sequentially, though they can be used independently depending on your goal:

1. **`Data_preparation.py`** — Reads raw DeepLabCut files (`*filtered.csv`), flattens multi-index headers, interpolates missing data, and extracts 9 kinematic features (head geometry, orientation, and movement speed). Outputs a clean feature dataset.
2. **`stack.py`** — Trains the two-level H-HMM. It identifies broad macro-states (Level 1) and fine-grained micro-states (Level 2). It saves the trained model (`.pkl`) and exports the state emission and transition matrices for inspection.
3. **`top_loocv.py`** — Performs Leave-One-Out Cross-Validation (LOOCV) to evaluate model generalizability. It compares the H-HMM against a flat HMM using macro-F1 and mean absolute error (MAE), applying the Hungarian algorithm for label alignment.
4. **`final_hijerarchical.py`** — Applies the trained model to a new dataset (e.g., a different cohort or protocol) to generate frame-by-frame state predictions and saves them to a CSV file.
5. **`compare_and_plot_new.py`** — Performs statistical analysis on the predicted states. It calculates state occupancy, runs two-way mixed ANOVA and one-sided Wilcoxon signed-rank tests, and generates paired plots to visualize behavioral shifts between conditions.

## Requirements

The code was written in Python 3.10+. To install the required dependencies, run:

```bash
pip install pandas numpy scipy hmmlearn matplotlib seaborn statsmodels pingouin scikit-learn
