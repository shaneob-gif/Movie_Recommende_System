#!/usr/bin/env python3
import os
import sys
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid", context="notebook")

ROOT = Path("/workspace/UserBasedCF_24293753_Code")
RESULTS = ROOT / "results"
GRAPHS = ROOT / "graphs"
REPORTS = ROOT / "reports"
GRAPHS.mkdir(parents=True, exist_ok=True)
(REPORTS).mkdir(parents=True, exist_ok=True)

report_lines = []

def add(md):
    report_lines.append(md)

# Header
add("## Academic Report: Collaborative Filtering and Top-N Ensemble\n")
add("**Repository**: `UserBasedCF_24293753_Code`\n\n")
add("**Abstract**: This report documents user-based and item-based CF models and a Top-N ensemble recommender. We analyze ensemble weight sensitivity, diversity control, and similarity metrics. Figures summarize performance and guide model choices.\n\n")

# Repository overview
add("### Repository Overview\n")
add("- **Key modules**: `rec.cf.nn.*`, `rec.cf.topn.*`, `rec.cf.evaluator.CFEvaluator`, `expts_ib.*`, `expts_ub.*`, `expts_topn.*`\n")
add("- **Artifacts used** (from `results/`): `grid_search_results.csv`, `threshold_analysis.csv`, `similarity_distribution.csv`, `per_item_rmse_comparison.csv`, and Top-N prediction files.\n\n")

# Load grid search
grid_path = RESULTS / "grid_search_results.csv"
if grid_path.exists():
    grid = pd.read_csv(grid_path)
    # Best configuration
    best_idx = grid['f1'].idxmax()
    best = grid.loc[best_idx]
    add("### Top-N Ensemble Weight Search\n")
    add("- Best by F1: w1={w1:.2f}, w2={w2:.2f}, w3={w3:.2f}, w4={w4:.2f}, w5={w5:.2f} → Precision={p:.4f}, Recall={r:.4f}, F1={f1:.4f}\n".format(
        w1=best['w1'], w2=best['w2'], w3=best['w3'], w4=best['w4'], w5=best['w5'], p=best['precision'], r=best['recall'], f1=best['f1']))
    # Save figures
    plt.figure(figsize=(6,5))
    sns.scatterplot(data=grid, x='precision', y='recall', s=18, alpha=0.6)
    plt.title('Precision vs Recall across ensemble weights')
    pr_path = GRAPHS / 'precision_recall_scatter.png'
    plt.savefig(pr_path, dpi=180, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(6,4))
    sns.histplot(grid['f1'], bins=30)
    plt.title('F1 distribution across weights')
    f1_path = GRAPHS / 'f1_hist.png'
    plt.savefig(f1_path, dpi=180, bbox_inches='tight')
    plt.close()

    # Weight sensitivity
    fig, axes = plt.subplots(1, 3, figsize=(15,4))
    for i, metric in enumerate(['precision','recall','f1']):
        for w in ['w1','w2','w3','w4','w5']:
            d = grid.groupby(w, as_index=False)[metric].mean()
            axes[i].plot(d[w], d[metric], marker='o', label=w)
        axes[i].set_title(f'{metric} vs weight value (marginal means)')
        axes[i].set_xlabel('weight')
        axes[i].set_ylabel(metric)
        axes[i].legend()
    ws_path = GRAPHS / 'weight_sensitivity.png'
    plt.tight_layout(); plt.savefig(ws_path, dpi=180, bbox_inches='tight'); plt.close()

    add(f"![](../graphs/{pr_path.name})\n\n")
    add(f"![](../graphs/{f1_path.name})\n\n")
    add(f"![](../graphs/{ws_path.name})\n\n")

else:
    add("### Top-N Ensemble Weight Search\n")
    add("- grid_search_results.csv not found.\n\n")

# Threshold analysis
th_path = RESULTS / "threshold_analysis.csv"
if th_path.exists():
    th = pd.read_csv(th_path)
    th['has_error'] = th['squaredError'].notna().astype(int)
    agg = th.groupby('threshold', as_index=False).agg(
        mean_squared_error=('squaredError','mean'),
        coverage=('has_error','mean'),
        mean_neighbours=('numNeighbours','mean')
    )
    fig, axes = plt.subplots(1,2, figsize=(12,4))
    sns.lineplot(data=agg, x='threshold', y='mean_squared_error', marker='o', ax=axes[0])
    axes[0].set_title('MSE vs similarity threshold')
    sns.lineplot(data=agg, x='threshold', y='coverage', marker='o', ax=axes[1])
    axes[1].set_title('Coverage vs similarity threshold')
    th_fig = GRAPHS / 'threshold_mse_coverage.png'
    plt.tight_layout(); plt.savefig(th_fig, dpi=180, bbox_inches='tight'); plt.close()
    add("### Threshold Analysis (Item Neighbourhood)\n")
    add("- Higher thresholds reduce coverage and can reduce error up to a point.\n\n")
    add(f"![](../graphs/{th_fig.name})\n\n")

# Similarity distribution
sim_path = RESULTS / "similarity_distribution.csv"
if sim_path.exists():
    sim = pd.read_csv(sim_path)
    fig, axes = plt.subplots(1,2, figsize=(12,4))
    samp = sim.sample(min(len(sim), 1000), random_state=42)
    sns.scatterplot(data=samp, x='cosine', y='msd', s=12, alpha=0.5, ax=axes[0])
    axes[0].set_title('Cosine vs MSD similarities (sample)')
    try:
        sns.kdeplot(data=sim, x='cosine', y='msd', fill=True, thresh=0.05, levels=50, cmap='mako', ax=axes[1])
    except Exception:
        sns.kdeplot(data=samp, x='cosine', y='msd', fill=True, thresh=0.05, levels=50, cmap='mako', ax=axes[1])
    axes[1].set_title('Density: Cosine vs MSD')
    sim_fig = GRAPHS / 'similarity_cosine_msd.png'
    plt.tight_layout(); plt.savefig(sim_fig, dpi=180, bbox_inches='tight'); plt.close()
    add("### Similarity Metric Comparison\n")
    add("- Cosine and MSD are correlated but differ in tails; each can favour different items.\n\n")
    add(f"![](../graphs/{sim_fig.name})\n\n")

# Per-item RMSE comparison
rmse_path = RESULTS / "per_item_rmse_comparison.csv"
if rmse_path.exists():
    rmse = pd.read_csv(rmse_path)
    melted = rmse.melt(id_vars=['itemId'], value_vars=['cosineSquaredError','msdSquaredError'], var_name='metric', value_name='sqerr')
    fig, axes = plt.subplots(1,2, figsize=(12,4))
    sns.boxplot(data=melted, x='metric', y='sqerr', ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Squared error distribution (log scale)')
    both = rmse.dropna(subset=['cosineSquaredError','msdSquaredError']).copy()
    both['diff'] = both['cosineSquaredError'] - both['msdSquaredError']
    sns.histplot(both['diff'], bins=50, ax=axes[1])
    axes[1].set_title('cos^2 error - msd^2 error')
    rmse_fig = GRAPHS / 'per_item_error_comparison.png'
    plt.tight_layout(); plt.savefig(rmse_fig, dpi=180, bbox_inches='tight'); plt.close()
    add("### Per-item Error Comparison\n")
    add(f"![](../graphs/{rmse_fig.name})\n\n")

# Evaluate available Top-N prediction files
add("### Top-N Predictions Evaluation (Test Set)\n")

def load_test_set(path: Path):
    test_data = defaultdict(set)
    with open(path, 'r') as f:
        next(f)
        for line in f:
            user_id, item_id, rating = map(str.strip, line.strip().split(','))
            if float(rating) >= 4.0:
                test_data[int(user_id)].add(int(item_id))
    return test_data

def load_recs(path: Path):
    recs = {}
    with open(path, 'r') as f:
        for line in f:
            parts = list(map(int, line.strip().split()))
            user_id, items = parts[0], parts[1:]
            recs[user_id] = items
    return recs


def evaluate_topn(test_data, recs, N=10):
    total_p, total_r, count = 0.0, 0.0, 0
    for u, items in recs.items():
        if u not in test_data:
            continue
        recommended = set(items[:N])
        relevant = test_data[u]
        tp = len(recommended & relevant)
        total_p += tp / N
        total_r += tp / len(relevant) if relevant else 0
        count += 1
    p = total_p / count if count else 0
    r = total_r / count if count else 0
    f1 = (2*p*r/(p+r)) if (p+r) > 0 else 0
    return p, r, f1

TEST = ROOT/"ml-2024-2025"/"test.txt"
rows = []
if TEST.exists():
    cand = []
    cand += list(RESULTS.glob("topn_best_predictions_*.txt"))
    cand += list(RESULTS.glob("best_topn_w1*.txt"))
    for p in cand:
        try:
            test = load_test_set(TEST)
            recs = load_recs(p)
            pr, rc, f1 = evaluate_topn(test, recs)
            rows.append({"file": p.name, "precision": pr, "recall": rc, "f1": f1})
        except Exception:
            pass
    if rows:
        df = pd.DataFrame(rows).sort_values('f1', ascending=False)
        add(df.to_markdown(index=False) + "\n\n")
else:
    add("- Test set not found; skipping Top-N evaluation.\n\n")

# Include pre-rendered figures if present
pre_figs = [
    ROOT/"graphs"/"Expt_1"/"RMSE.png",
    ROOT/"graphs"/"Expt_1"/"Coverage.png",
    ROOT/"graphs"/"Expt_2.png",
    ROOT/"graphs"/"Expt 3 .png",
]
existing = [p for p in pre_figs if p.exists()]
if existing:
    add("### Additional Figures\n")
    for p in existing:
        add(f"![](../graphs/{p.relative_to(ROOT/'graphs')})\n\n")

# Discussion
add("### Discussion and Future Work\n")
add("- Calibrate predicted-rating component and explore richer content features (e.g., text embeddings).\n")
add("- Jointly tune λ with weights (`w1..w5`) via Bayesian optimization.\n")
add("- Consider user-personalized weights and evaluate NDCG, novelty, diversity.\n")

# Write report
out_path = REPORTS / "Academic_Report.md"
with open(out_path, 'w') as f:
    f.write('\n'.join(report_lines))
print("Wrote report:", out_path)
print("Figures saved under:", GRAPHS)