# Azerbaijani STS-B with four fine-tuned models

Supplied train, dev, and test regression metrics for multilingual DistilBERT, multilingual BERT, XLM-RoBERTa, and mDeBERTa. On 1,378 held-out pairs, mDeBERTa-v3-base reached 0.8666 Pearson and 0.8627 Spearman. The CSV also includes error metrics and auxiliary binary metrics at similarity ≥4. [Metrics](sts_finetuned_all_metrics.csv)

[Fine-tuning notebook](../../notebooks/historical/finetune_sts.ipynb) · [Separate Kaggle DistilBERT run](../sts_distilbert_kaggle_v2/README.md)
