## Academic Report: Collaborative Filtering and Top-N Ensemble

**Repository**: `UserBasedCF_24293753_Code`


**Abstract**: This report documents user-based and item-based CF models and a Top-N ensemble recommender. We analyze ensemble weight sensitivity, diversity control, and similarity metrics. Figures summarize performance and guide model choices.


### Repository Overview

- **Key modules**: `rec.cf.nn.*`, `rec.cf.topn.*`, `rec.cf.evaluator.CFEvaluator`, `expts_ib.*`, `expts_ub.*`, `expts_topn.*`

- **Artifacts used** (from `results/`): `grid_search_results.csv`, `threshold_analysis.csv`, `similarity_distribution.csv`, `per_item_rmse_comparison.csv`, and Top-N prediction files.


### Top-N Ensemble Weight Search

- Best by F1: w1=0.80, w2=0.10, w3=0.00, w4=0.04, w5=0.06 → Precision=0.0712, Recall=0.2504, F1=0.1109

![](../graphs/precision_recall_scatter.png)


![](../graphs/f1_hist.png)


![](../graphs/weight_sensitivity.png)


### Threshold Analysis (Item Neighbourhood)

- Higher thresholds reduce coverage and can reduce error up to a point.


![](../graphs/threshold_mse_coverage.png)


### Similarity Metric Comparison

- Cosine and MSD are correlated but differ in tails; each can favour different items.


![](../graphs/similarity_cosine_msd.png)


### Per-item Error Comparison

![](../graphs/per_item_error_comparison.png)


### Top-N Predictions Evaluation (Test Set)

| file                                               |   precision |    recall |        f1 |
|:---------------------------------------------------|------------:|----------:|----------:|
| topn_best_predictions_alpha0.95_lambda0.05_k25.txt |   0.0714634 | 0.251463  | 0.111297  |
| topn_best_predictions_alpha0.95_lambda0.05.txt     |   0.0716129 | 0.24889   | 0.111224  |
| topn_best_predictions_alpha0.95_lambda0.03.txt     |   0.068374  | 0.241606  | 0.106585  |
| topn_best_predictions_alpha1.00_lambda0.03.txt     |   0.0680488 | 0.240714  | 0.106103  |
| topn_best_predictions_alpha1.00_lambda0.01.txt     |   0.0647154 | 0.226057  | 0.100624  |
| topn_best_predictions_alpha1.00_lambda0.00.txt     |   0.0636585 | 0.220244  | 0.0987692 |
| best_topn_w10.2_w20.0_w30.8.txt                    |   0.0128455 | 0.0399403 | 0.0194391 |
| best_topn_w10.15_w20.0_w30.85.txt                  |   0.0117073 | 0.0371889 | 0.0178084 |
| best_topn_w10.1_w20.0_w30.9.txt                    |   0.0113008 | 0.0360062 | 0.0172025 |
| best_topn_w10.05_w20.0_w30.95.txt                  |   0.010813  | 0.0354519 | 0.0165716 |
| best_topn_w10.0_w20.0_w31.0.txt                    |   0.0102439 | 0.0333246 | 0.0156707 |


### Additional Figures

![](../graphs/Expt_1/RMSE.png)


![](../graphs/Expt_1/Coverage.png)


![](../graphs/Expt_2.png)


![](../graphs/Expt 3 .png)


### Discussion and Future Work

- Calibrate predicted-rating component and explore richer content features (e.g., text embeddings).

- Jointly tune λ with weights (`w1..w5`) via Bayesian optimization.

- Consider user-personalized weights and evaluate NDCG, novelty, diversity.
