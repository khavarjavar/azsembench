# Azerbaijani PAWS-Wiki with frozen encoders

Five frozen encoders scored Azerbaijani paraphrase pairs by cosine similarity. Each threshold maximized paraphrase-class F1 on dev. On 4,980 held-out pairs, E5-large led on ROC-AUC (0.6853) and multilingual MPNet led on paraphrase-class F1 (0.6167). [Metrics](paraphrase_detection_results.csv)

[Dev thresholds](paraphrase_detection_thresholds.csv) · [Per-pair predictions](paraphrase_detection_predictions.csv.gz) · [Evaluation notebook](../../notebooks/historical/evaluate_paraphrase.ipynb)
