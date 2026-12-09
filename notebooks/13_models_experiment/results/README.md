# PAWS-X 13-model results

These tables record test ROC-AUC and macro F1 for the eight languages on 1,531 shared test pairs per language. All runs verified the repaired workbook with SHA-256 `e95444c5fb022297ac14097c9d6aefdfc629aac4a06539da85010bf3eae8ba55`.

| Model | Local test scores | Source |
| --- | --- | --- |
| Multilingual E5-large | [08_e5_large_existing.csv](08_e5_large_existing.csv) | [Notebook 08](../08_e5_large_existing.ipynb) saved output |
| Multilingual MPNet | [09_multilingual_mpnet_existing.csv](09_multilingual_mpnet_existing.csv) | [Notebook 09](../09_multilingual_mpnet_existing.ipynb) saved output |
| Qwen3-4B zero-shot | [10_qwen3_4b_zero_shot.csv](10_qwen3_4b_zero_shot.csv) | [Notebook 10](../10_qwen3_4b_zero_shot.ipynb) saved output from the completed rerun |
| LocalDoc MiniLM-L6 | [11_localdoc_minilm_existing.csv](11_localdoc_minilm_existing.csv) | [Notebook 11](../11_localdoc_minilm_existing.ipynb) output recovered from VS Code local history |
| LaBSE | [12_labse_existing.csv](12_labse_existing.csv) | [Notebook 12](../12_labse_existing.ipynb) saved output |
| Multilingual MiniLM-L12 | [13_minilm_l12_existing.csv](13_minilm_l12_existing.csv) | [Notebook 13](../13_minilm_l12_existing.ipynb) saved output |

The [partial Qwen3-4B zero-shot scores](10_qwen3_4b_zero_shot_partial.csv) preserve the English and Korean results from the earlier interrupted run. The completed rerun is listed in the table above.

The CSVs preserve the four decimal places printed by the notebooks. The [full Qwen3-4B zero-shot ZIP](10_qwen3_4b_zero_shot.zip) contains the verified per-pair dev and test predictions and full-precision metrics. Save each remaining Colab ZIP here using its notebook’s filename with a `.zip` extension for the [results collector](../00_Collect_Results.ipynb).
