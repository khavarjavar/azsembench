# Azerbaijani STS-B with frozen encoders

Graded Azerbaijani sentence similarity on a 0–5 scale. The run compares lexical scores and frozen sentence embeddings on 1,378 held-out pairs. With cosine, E5-large led on Pearson (0.7688) and LocalDoc MiniLM-L6 led on Spearman (0.7731). [Metrics](semantic_similarity_all_metrics.csv)

[Embedding predictions](semantic_similarity_embedding_predictions.csv) · [Lexical predictions](semantic_similarity_lexical_predictions.csv) · [Evaluation notebook](../../notebooks/historical/evaluate_sts.ipynb)
