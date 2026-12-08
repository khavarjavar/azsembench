# AzSemBench experiment record

AzSemBench evaluates semantic similarity and paraphrase detection in Azerbaijani. This README records the available experiments, their datasets and evaluation protocols, and the saved evidence for each result. PAWS-X results span the original multilingual workbook and the later Azerbaijani translation repair. STS-B and PAWS-Wiki use the Azerbaijani core dataset. [PAWS-X paper](https://aclanthology.org/D19-1382/)

## Experiment index

| Experiment | Test set | Evidence |
| --- | --- | --- |
| [STS-B lexical and frozen encoders](#sts-b-lexical-and-frozen-encoders) | 1,378 Azerbaijani pairs | Metrics and predictions |
| [STS-B supervised cross-encoders](#sts-b-supervised-cross-encoders) | 1,378 Azerbaijani pairs | Supplied metrics for four models |
| [Kaggle DistilBERT STS-B run](#kaggle-distilbert-sts-b-run) | 1,378 Azerbaijani pairs | Metrics, predictions, training summary, and exported source |
| [PAWS-Wiki frozen encoders](#paws-wiki-frozen-encoders) | 4,980 Azerbaijani pairs | Metrics, thresholds, and predictions |
| [PAWS-Wiki supervised cross-encoders](#paws-wiki-supervised-cross-encoders) | 4,980 Azerbaijani pairs | Supplied metrics for four models |
| [Early PAWS-X experiments](#early-paws-x-experiments) | Varies by run | Screenshot summaries and a partial notebook |
| [PAWS-X cross-lingual zero-shot](#paws-x-cross-lingual-zero-shot) | 1,392 pairs per direction | Executed notebook, metrics, scores, and heatmap |
| [PAWS-X aligned within-language comparison](#paws-x-aligned-within-language-comparison) | 1,389 shared pairs, with a 1,149-pair sensitivity check | Executed notebook, metrics, scores, and review workbook |
| [Azerbaijani translation audit and repair](#azerbaijani-translation-audit-and-repair) | 2,000 workbook test pairs | Original and final workbooks, plus archived 10- and 100-edit snapshots |
| [Azerbaijani similarity pilot](#azerbaijani-similarity-pilot) | Six illustrative pairs | Notebook outputs and a Colab export path |
| [Repaired PAWS-X lexical and E5 run](#repaired-paws-x-lexical-and-e5-run) | 1,823 AZ–AZ pairs | Full metrics, scores, cohort audit, and word-deletion examples |
| [Repaired PAWS-X 18-method comparison across eight languages](#repaired-paws-x-18-method-comparison-across-eight-languages) | 1,531 shared test pairs | Matched cohort, 18 methods per language, and word-deletion examples |
| [Repaired PAWS-X supervised and LLM comparison](#repaired-paws-x-supervised-and-llm-comparison) | 1,823 full AZ–AZ pairs and 1,699 shared-cohort AZ–AZ pairs | Full-cohort metrics and partial Common8 results |
| [Prepared workflows and follow-ups](#prepared-workflows-and-follow-ups) | Varies | Notebooks and execution status |

## Datasets and evaluation

| Dataset | Task | Train | Dev | Test |
| --- | --- | ---: | ---: | ---: |
| Azerbaijani STS-B | Graded semantic similarity on a 0–5 scale | 5,749 | 1,500 | 1,378 |
| Azerbaijani PAWS-Wiki | Binary paraphrase detection | 49,301 | 7,991 | 4,980 |
| PAWS-X workbook before repair | Binary paraphrase detection across eight languages | 49,401 | 2,000 | 2,000 |
| Repaired PAWS-X cohort used for Professor_01 | Binary paraphrase detection in AZ–AZ | 42,649 | 1,747 | 1,823 |

STS-B uses Pearson, Spearman, and Kendall correlations and, where available, MAE, RMSE, and R². Some STS runs report an auxiliary F1 for scores at or above 4. PAWS uses the original binary labels, with `1` for paraphrase. ROC-AUC evaluates score ranking. Macro F1 averages F1 over both classes, while the supplied PAWS-Wiki `f1` column is positive-class F1. The PAWS-X experiments report the evaluation cohort and threshold policy alongside their numbers.

The STS-B and PAWS-Wiki reference data come from the core snapshot. Its accompanying model-ready PAWS-X translation CSV is a separate pipeline snapshot with 18,450 PAWS-X training rows. The experiments in this README use the PAWS-X workbooks and frozen cohort IDs for held-out PAWS-X evaluation. [Core dataset](../data/model_ready/core_model_ready.csv) · [Snapshot manifest](../data/manifest.json) · [Translation and rebuild instructions](../README.md)

## Core benchmark results

### STS-B lexical and frozen encoders

The frozen experiment encoded each sentence independently. For each model it evaluated cosine, dot product, angular, Euclidean-derived, and Manhattan-derived similarities where available. The table reports test cosine for encoders and the native surface similarity for each lexical method. The lexical scores measure overlapping strings, characters, or words. E5-large had the highest cosine Pearson, and LocalDoc MiniLM had the highest cosine Spearman. [Evaluation notebook](../notebooks/historical/evaluate_sts.ipynb) · [All metrics](../results/semantic_similarity/semantic_similarity_all_metrics.csv) · [Embedding predictions](../results/semantic_similarity/semantic_similarity_embedding_predictions.csv) · [Lexical predictions](../results/semantic_similarity/semantic_similarity_lexical_predictions.csv)

| Test method | Pearson | Spearman | Kendall τ |
| --- | ---: | ---: | ---: |
| LocalDoc AZ–EN MiniLM-L6 | 0.7651 | 0.7731 | 0.5897 |
| LaBSE | 0.7181 | 0.7139 | 0.5311 |
| Multilingual MPNet | 0.7428 | 0.7482 | 0.5648 |
| Multilingual E5-large | 0.7688 | 0.7720 | 0.5855 |
| Character 3-gram Jaccard | 0.6879 | 0.6995 | 0.5188 |
| Character 4-gram Jaccard | 0.6727 | 0.6917 | 0.5116 |
| SequenceMatcher | 0.6061 | 0.6016 | 0.4335 |
| Token Dice | 0.5774 | 0.5726 | 0.4147 |
| Token Jaccard | 0.5723 | 0.5726 | 0.4147 |
| Token overlap coefficient | 0.5707 | 0.5683 | 0.4140 |
| Normalized Levenshtein | 0.5326 | 0.5236 | 0.3718 |
| Jaro–Winkler | 0.4863 | 0.4976 | 0.3519 |

### STS-B supervised cross-encoders

The regressors process both Azerbaijani sentences together and learn the 0–5 target. The reproduction notebook selects checkpoints by dev Pearson and evaluates on held-out test. The supplied all-metrics CSV contains 12 rows across the four models and three splits. The reproduction notebook supports raw and clipped predictions. The historical CSV records one row per model and split without a prediction-variant field. [Fine-tuning notebook](../notebooks/historical/finetune_sts.ipynb) · [Supplied metrics](../results/sts_finetuned/sts_finetuned_all_metrics.csv)

| Test model | Pearson | Spearman | Kendall τ | RMSE | MAE | R² | F1 at ≥4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XLM-RoBERTa-base | 0.8359 | 0.8275 | 0.6468 | 0.8452 | 0.6356 | 0.6929 | 0.5413 |
| Multilingual DistilBERT | 0.7872 | 0.7824 | 0.6012 | 0.9482 | 0.7151 | 0.6135 | 0.5618 |
| Multilingual BERT | 0.8099 | 0.7977 | 0.6174 | 0.8969 | 0.6751 | 0.6542 | 0.5600 |
| mDeBERTa-v3-base | 0.8666 | 0.8627 | 0.6890 | 0.7731 | 0.5759 | 0.7430 | 0.6688 |

### Kaggle DistilBERT STS-B run

The separate Kaggle Version 2 archive reports a multilingual DistilBERT cross-encoder trained with mean squared error. It used up to five epochs, a learning rate of `2e-5`, an effective batch size of 16, and 192 maximum tokens. The training summary records about 368 seconds and selects step 900 by dev Pearson. The archived dataset hash matches the repository core CSV after normalizing Windows line endings. The export includes raw and clipped predictions. [Exported Kaggle source](../results/sts_distilbert_kaggle_v2/sts_distilbert_kaggle_v2_source.py) · [Training summary](../results/sts_distilbert_kaggle_v2/sts_training_summary.csv) · [Metrics](../results/sts_distilbert_kaggle_v2/sts_finetuned_all_metrics.csv) · [Predictions](../results/sts_distilbert_kaggle_v2/sts_finetuned_predictions.csv) · [Lexical scores](../results/sts_distilbert_kaggle_v2/sts_lexical_scores.csv)

| Split, clipped to 0–5 | Pearson | Spearman | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Train | 0.9388 | 0.9284 | 0.3895 | 0.5056 |
| Dev | 0.8398 | 0.8357 | 0.6274 | 0.8197 |
| Test | 0.7850 | 0.7770 | 0.7058 | 0.9529 |

On test, the auxiliary ≥4 rule gave accuracy 0.8302, precision 0.7261, recall 0.4941, and F1 0.5880. The test pair “Bu yaxşı fikir deyil.” and “Yaxşı fikir deyil.” received a prediction of 1.24 against a gold score of 5.00. The saved predictions support inspection of individual errors.

### PAWS-Wiki frozen encoders

Each encoder used cosine similarity and selected its classification threshold by positive-class F1 on dev. Multilingual E5-large had the highest ROC-AUC, while multilingual MPNet had the highest F1. The test precision and recall show how frequently these thresholds predict paraphrase. [Evaluation notebook](../notebooks/historical/evaluate_paraphrase.ipynb) · [Metrics](../results/paraphrase_detection/paraphrase_detection_results.csv) · [Dev thresholds](../results/paraphrase_detection/paraphrase_detection_thresholds.csv) · [Predictions](../results/paraphrase_detection/paraphrase_detection_predictions.csv.gz)

| Test model | Dev threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multilingual MiniLM-L12 | 0.7827 | 0.4484 | 0.4458 | 0.9901 | 0.6148 | 0.6540 |
| Multilingual MPNet | 0.8697 | 0.4532 | 0.4480 | 0.9896 | 0.6167 | 0.6786 |
| LaBSE | 0.8592 | 0.4450 | 0.4447 | 0.9986 | 0.6154 | 0.6459 |
| LocalDoc AZ–EN MiniLM-L6 | 0.9102 | 0.4466 | 0.4452 | 0.9937 | 0.6149 | 0.6472 |
| Multilingual E5-large | 0.9197 | 0.4450 | 0.4446 | 0.9968 | 0.6149 | 0.6853 |

### PAWS-Wiki supervised cross-encoders

These four classifiers encode both sentences jointly. The supplied metrics use a probability threshold of 0.5, and the reproduction notebook selects checkpoints on dev F1. The metrics include confusion matrices, calibration loss, and all three splits. Train scores are in-sample. [Fine-tuning notebook](../notebooks/historical/finetune_paws.ipynb) · [Supplied metrics](../results/paws_finetuned/paws_finetuned_all_metrics.csv)

| Test model | Accuracy | Precision | Recall | F1 | Balanced accuracy | MCC | ROC-AUC | Avg. precision | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XLM-RoBERTa-base | 0.9112 | 0.8748 | 0.9341 | 0.9035 | 0.9135 | 0.8230 | 0.9666 | 0.9556 | 0.0754 |
| Multilingual DistilBERT | 0.8627 | 0.8253 | 0.8767 | 0.8502 | 0.8641 | 0.7247 | 0.9346 | 0.9191 | 0.1115 |
| Multilingual BERT | 0.8984 | 0.8555 | 0.9282 | 0.8904 | 0.9014 | 0.7983 | 0.9599 | 0.9443 | 0.0891 |
| mDeBERTa-v3-base | 0.9211 | 0.8899 | 0.9386 | 0.9136 | 0.9228 | 0.8421 | 0.9709 | 0.9603 | 0.0635 |

## PAWS-X before translation repair

### Early PAWS-X experiments

The screenshot summaries preserve the reported outcomes and sample sizes where known. Their exact IDs and configuration are unavailable in the workspace. The separate classifier prototype saves workbook inspection and label counts. Its classifier section stopped because `aligned_pairs.csv` was missing and still requires exact checkpoint IDs. [Classifier prototype](../results/pawsx_workflow_attempts/AzSemBench_PAWSX_Classifier_Prototype.ipynb)

| Evidence | Reported result |
| --- | --- |
| Nov 12 correlation tables, 1,378 STS-B test pairs | LocalDoc MiniLM-L6 angular similarity reported Pearson 0.774 and Spearman 0.773. E5-large cosine reported 0.769 and 0.772. Character 3-gram Jaccard reported 0.688 and 0.700. |
| Nov 15 PAWS-X ROC-AUC chart, 1,403 test pairs | Displayed order by ROC-AUC was E5-large, multilingual MPNet, multilingual MiniLM-L12, LocalDoc MiniLM-L6, then LaBSE. |
| Nov 19 mixed-language table | Pooled ROC-AUC was 0.499 for MPNet and 0.500 for multilingual MiniLM. Both reported pooled accuracy of 0.508. |

### PAWS-X cross-lingual zero-shot

The Nov 20 run scored sentence 1 in one language and sentence 2 in another using the original paraphrase label. Six frozen encoders evaluated 14 directions between Azerbaijani and the other seven languages, plus AZ–AZ and EN–EN controls. All directions shared 1,684 dev and 1,392 test pairs marked `model_ready` with both sentences available in all eight languages. The notebook used cosine, 200 bootstrap resamples for ROC-AUC intervals, and separate dev thresholds for maximum F1 and maximum balanced accuracy. [Executed notebook](../results/pawsx_crosslingual_zeroshot/pawsx_crosslingual_zeroshot_executed.ipynb) · [Metrics, per-pair scores, heatmap, and run configuration](../results/pawsx_crosslingual_zeroshot/pawsx_crosslingual_zeroshot_results.zip)

| Frozen encoder | Mean mixed-language ROC-AUC | Best mixed-language ROC-AUC |
| --- | ---: | ---: |
| BGE-M3 | 0.531 | 0.548 |
| Qwen3-Embedding-0.6B | 0.520 | 0.531 |
| Multilingual E5-large | 0.517 | 0.528 |
| LaBSE | 0.516 | 0.542 |
| Multilingual MPNet | 0.500 | 0.509 |
| Multilingual MiniLM-L12 | 0.499 | 0.508 |

BGE-M3’s best direction was EN→AZ. The max-F1 threshold gave more than 98% positive predictions in 82 of 84 mixed-language model-direction combinations. The notebook found 235 identical AZ–AZ test pairs and two identical EN–EN pairs, all positive. Removing identical pairs within the AZ–AZ control lowered Qwen3-Embedding’s ROC-AUC from 0.759 to 0.639.

### PAWS-X aligned within-language comparison

The Nov 25 archive evaluated the same 1,389 pairs within each of eight languages using frozen multilingual MiniLM and LaBSE. There were 705 positives and 684 negatives. For each model the notebook chose one macro-F1 threshold on 1,997 English dev pairs and carried it across all test languages. The earlier saved attempt stopped at model loading. [Executed notebook](../results/pawsx_aligned_monolingual/pawsx_aligned_monolingual_executed.ipynb) · [Interrupted attempt](../results/pawsx_aligned_monolingual/pawsx_aligned_monolingual_model_load_attempt.ipynb) · [Results and bilingual review ZIP](../results/pawsx_aligned_monolingual/pawsx_aligned_monolingual_results.zip)

| Within-language pairs | MiniLM ROC-AUC | MiniLM macro F1 | LaBSE ROC-AUC | LaBSE macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Azerbaijani | 0.6706 | 0.6117 | 0.6552 | 0.5640 |
| English | 0.6115 | 0.5925 | 0.5851 | 0.5616 |
| German | 0.5655 | 0.5319 | 0.5573 | 0.4980 |
| Spanish | 0.5580 | 0.5261 | 0.5491 | 0.5088 |
| French | 0.5909 | 0.5597 | 0.5762 | 0.5196 |
| Japanese | 0.5025 | 0.4141 | 0.5021 | 0.3934 |
| Korean | 0.5291 | 0.4036 | 0.5319 | 0.4057 |
| Chinese | 0.5468 | 0.4987 | 0.5550 | 0.4926 |

With case and whitespace normalized, the archived 1,389-pair cohort included 240 identical Azerbaijani pairs, including two already identical in English. Excluding pairs identical in either language from every direction kept 1,149 IDs, with 465 positives and 684 negatives. The table recomputes ROC-AUC from the original saved scores. On this common subset, both models ranked English above Azerbaijani.

| Model | EN–EN ROC-AUC | AZ–AZ ROC-AUC | KO–KO ROC-AUC |
| --- | ---: | ---: | ---: |
| Multilingual MiniLM-L12 | 0.550 | 0.503 | 0.516 |
| LaBSE | 0.509 | 0.480 | 0.521 |

The ZIP includes `similarity_results.xlsx`, `similarity_and_classification_summary.csv`, `paired_language_similarity_wide.csv`, and `per_example_similarity_long.csv`. It also preserves retained and excluded IDs, paired error and difference summaries, conflicting gold labels, and the bilingual review workbook.

## Azerbaijani translation audit and repair

The original workbook contains 53,401 rows and eight languages. The join uses `(source_dataset, split, original_id)` because `original_id` is split-local. With sentence order ignored and case and whitespace normalized, the audit found one English and 31 Azerbaijani pair keys shared across splits. Across the full workbook, 31 English pair keys spanning 65 rows and 48 Azerbaijani pair keys spanning 100 rows had conflicting labels. [Original workbook](../data/pawsx_workbooks/pawsx_original_before_az_repair.xlsx) · [Read-only audit notebook](../notebooks/AzSemBench_dataset_audit.ipynb)

A whole-test audit counted 263 identical Azerbaijani pairs with standard case and whitespace normalization. Azerbaijani-aware casing and NFC normalization found 266. The saved `pair_status` flag marked 256, so the audit checks the actual sentences. The provisional repair workflow retained 1,559 test pairs, held 438 for review, set aside two identical English source pairs, and removed one redundant test pair. For the EN/AZ/KO audit, 1,424 test IDs passed the initial filters and 1,176 remained after excluding identical positives. The Nov 20 and Nov 25 counts above refer to their own scored cohorts. [Repair notebook](../notebooks/AzSemBench_PAWSX_repair.ipynb)

| Workbook version | Changed Azerbaijani second sentences in test | Identical test pairs with Azerbaijani-aware normalization |
| --- | ---: | ---: |
| [Original before repair](../data/pawsx_workbooks/pawsx_original_before_az_repair.xlsx) | 0 | 266 |
| 10-pair repair snapshot | 10 | 256 |
| 100-pair repair snapshot | 100 | 166 |
| [Final repaired workbook](../data/pawsx_workbooks/PAWSX_FINAL_AZ_test_identical_fixed.xlsx) | 266 | 0 |

The intermediate 10- and 100-edit snapshots are archived locally.

The final workbook kept all 2,000 test IDs. Test labels, English sentences, and Azerbaijani first sentences match the original values. The December tests below used the repaired workbook and a frozen cohort after the AZ-only audit. The original workbook SHA-256 is `c4c4b0621dac9cb5ce2cabbd2411bb52562654b9a282408abcb3036e3bf7e42d`. The repaired workbook SHA-256 is `e95444c5fb022297ac14097c9d6aefdfc629aac4a06539da85010bf3eae8ba55`.

### Azerbaijani similarity pilot

The pilot scored six illustrative pairs with character 3-gram Jaccard, word Jaccard, E5-small sentence cosine, and static and contextual word alignment. It used word deletion and phrase replacement to inspect the scores. The six pairs cover paraphrases, reversed travel and participant roles, negation, and unrelated sentences. [Notebook with saved scores and perturbations](../results/pawsx_similarity_pilot/AzSemBench_AZ_similarity_pilot.ipynb)

| Example | Gold label | Character 3-gram Jaccard | Word Jaccard | E5 cosine | Static alignment | Contextual alignment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Travel paraphrase | 1 | 0.5714 | 0.5000 | 0.9964 | 0.7525 | 0.9885 |
| Travel direction reversed | 0 | 0.4286 | 0.3333 | 0.9945 | 0.8819 | 0.9696 |
| Giver and recipient reversed | 0 | 0.5714 | 0.3333 | 0.9842 | 0.8517 | 0.9633 |
| Negation | 0 | 0.7500 | 0.6667 | 0.9621 | 0.9671 | 0.9637 |
| Meeting postponed | 1 | 0.0000 | 0.0000 | 0.8889 | 0.3697 | 0.7993 |
| Unrelated | 0 | 0.0000 | 0.0000 | 0.8245 | 0.2233 | 0.7267 |

For the reversed travel pair, deleting “Qatar” from sentence 1 lowered cosine from 0.9945 to 0.9382. Replacing the reversed route in sentence 2 with the original route raised it to 1.0000. The Colab run wrote `/content/azsembench_similarity_pilot.zip`. The saved notebook contains the tables. The optional Azerbaijani fastText cell has no saved scores.

## PAWS-X after translation repair

### Repaired PAWS-X lexical and E5 run

Professor_01 finished on CPU on Dec 2. It froze the AZ-only train, dev, and test IDs, fitted TF-IDF and lexical logistic regression on train, and chose classification thresholds by macro F1 on dev. The 1,823 test pairs contain 880 positives and 943 negatives. For E5-small static alignment it used the model’s input embeddings. For contextual alignment it used the same checkpoint’s final hidden states, combined subwords into words, and aligned words by their best cosine matches in both directions. [Run notebook](../notebooks/Professor_01_PAWSX_AZ_Sequential.ipynb) · [Results viewer](../notebooks/Professor_02_PAWSX_AZ_Results.ipynb) · [Results ZIP](../results/professor_pawsx_az/e95444c5fb02_ecf10e23.zip) · [Manifest](../results/professor_pawsx_az/run_manifest.json)

| Method on the same 1,823 test pairs | ROC-AUC | Avg. precision | Macro F1 | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Train-majority baseline | 0.5000 | 0.4827 | 0.3409 | 0.5000 |
| Lexical logistic regression | 0.7258 | 0.7369 | 0.6683 | 0.6688 |
| Normalized Levenshtein | 0.5653 | 0.6295 | 0.5411 | 0.5411 |
| Word bigram Jaccard | 0.5579 | 0.5926 | 0.5595 | 0.5595 |
| Word unigram Jaccard | 0.3951 | 0.4138 | 0.4377 | 0.4465 |
| Word Dice | 0.3951 | 0.4138 | 0.4377 | 0.4465 |
| Word overlap coefficient | 0.4098 | 0.4302 | 0.4416 | 0.4510 |
| Character 3-gram Jaccard | 0.3809 | 0.4210 | 0.3753 | 0.4003 |
| Character 4-gram Jaccard | 0.4322 | 0.4663 | 0.4296 | 0.4374 |
| Word TF-IDF cosine | 0.3848 | 0.4108 | 0.4170 | 0.4232 |
| Character TF-IDF cosine | 0.3609 | 0.3947 | 0.4153 | 0.4192 |
| E5 sentence cosine | 0.3859 | 0.4124 | 0.4237 | 0.4237 |
| E5 normalized dot product | 0.3859 | 0.4124 | 0.4237 | 0.4237 |
| E5 angular similarity | 0.3859 | 0.4124 | 0.4237 | 0.4237 |
| E5 Euclidean-derived similarity | 0.3859 | 0.4124 | 0.4237 | 0.4237 |
| E5 Manhattan-derived similarity | 0.3870 | 0.4133 | 0.4273 | 0.4292 |
| E5 static word alignment | 0.3490 | 0.3908 | 0.3933 | 0.4081 |
| E5 contextual word alignment | 0.3949 | 0.4297 | 0.4336 | 0.4352 |

Cosine, normalized dot product, angular similarity, and Euclidean-derived similarity have the same ranking on unit vectors apart from floating-point ties. With larger scores treated as stronger paraphrase evidence, the E5 cosine ranked this cohort below 0.5 ROC-AUC. Lexical logistic regression led the 18 reported methods. [Full dev and test metrics](../results/professor_pawsx_az/metrics.csv) · [Per-pair scores](../results/professor_pawsx_az/per_pair_scores.csv) · [Cohort audit](../results/professor_pawsx_az/cohort_audit.csv) · [Cohort IDs](../results/professor_pawsx_az/cohort_ids.csv) · [Feature weights](../results/professor_pawsx_az/logistic_feature_weights.csv)

The word-deletion stage selected three high-overlap negatives and the three positives with the lowest E5 cosine. It removed one word at a time and recorded the original score minus the perturbed score. In `paws-x:test:1023`, Asia and Australia swap dates and the cosine is 0.9927. Removing “1953” from sentence 2 reduced the score to 0.9694. In `paws-x:test:1022`, a swap in a medical description received a raw cosine of 0.9996 and a positive prediction. Word deletions can change grammar, so the saved deltas describe each perturbation. [Six pairs](../results/professor_pawsx_az/attribution_pairs.csv) · [Word-deletion scores](../results/professor_pawsx_az/word_attribution.csv)

### Repaired PAWS-X 18-method comparison across eight languages

Professor_04 runs the original 18 methods on AZ–AZ, EN–EN, KO–KO, DE–DE, ES–ES, FR–FR, JA–JA, and ZH–ZH. It verifies the final repaired workbook and the archived Professor_01 cohort by SHA-256. It starts with the Professor_01 IDs, then excludes pairs with missing text, identical sentences, or a repeated unordered pair in any of the eight languages. The resulting shared cohort has **26,297 train, 1,418 dev, and 1,531 test pairs**. All eight conditions use the same IDs and labels. [Notebook](../notebooks/Professor_04_PAWSX_All_Languages_18_Methods.ipynb) · [Shared cohort](../results/pawsx_all_languages/e95444c5fb02_35e3687e/cohort_ids.csv) · [Exclusion audit](../results/pawsx_all_languages/e95444c5fb02_35e3687e/cohort_audit.csv)

Each language fits its TF-IDF features and lexical classifier on its own training text and selects thresholds on its own dev text. The frozen E5-small checkpoint and scoring rules are shared. The original Unicode word regex is used across languages, so Japanese and Chinese letter runs can span several linguistic words. The run exports dev and test scores for every pair, a comparison table for each main metric, and six word-deletion examples per language. [Test metrics](../results/pawsx_all_languages/e95444c5fb02_35e3687e/test_metrics.csv) · [ROC-AUC comparison](../results/pawsx_all_languages/e95444c5fb02_35e3687e/test_roc_auc_by_language.csv) · [Macro F1 comparison](../results/pawsx_all_languages/e95444c5fb02_35e3687e/test_macro_f1_by_language.csv)

Lexical logistic regression led by test ROC-AUC in all eight languages. Normalized Levenshtein had the highest test macro F1 in Korean (0.5753) and Chinese (0.6069). Lexical logistic regression led by macro F1 in the other six languages. [Results ZIP](../results/pawsx_all_languages/e95444c5fb02_35e3687e.zip) · [Run manifest](../results/pawsx_all_languages/e95444c5fb02_35e3687e/run_manifest.json)

| Test condition | Lexical logistic ROC-AUC | Lexical logistic macro F1 | E5-small sentence cosine ROC-AUC |
| --- | ---: | ---: | ---: |
| AZ–AZ | 0.7187 | 0.6722 | 0.3849 |
| EN–EN | 0.7629 | 0.6820 | 0.5534 |
| KO–KO | 0.6279 | 0.5716 | 0.5122 |
| DE–DE | 0.6706 | 0.6341 | 0.5240 |
| ES–ES | 0.6694 | 0.6353 | 0.5144 |
| FR–FR | 0.6800 | 0.6336 | 0.5251 |
| JA–JA | 0.6400 | 0.5976 | 0.5039 |
| ZH–ZH | 0.6453 | 0.6054 | 0.5166 |

### Repaired PAWS-X supervised and LLM comparison

The full Azerbaijani Colab run used the repaired workbook and reused the 1,747 dev and 1,823 test IDs from Professor_01. Supervised conditions used the same stratified sample of 2,000 training pairs. On a Tesla T4, the run compared frozen and pair-tuned MiniLM, and zero-shot and one-epoch QLoRA conditions for Llama 3.2 3B and Qwen3-4B. The archive also carries the Professor_01 lexical logistic regression reference. GPT-4.1 mini was disabled. [Full AZ results and multilingual inputs](../results/pawsx_multilingual/pawsx_full_az_results_and_multilingual_inputs.zip)

Common8 kept rows with both sentences in all eight languages and excluded negatives whose two sentences were identical in any language. Of the full AZ run’s sampled train and held-out rows, 1,981 train, 1,589 dev, and 1,699 test pairs passed. The saved Common8 export includes five completed AZ–AZ methods, per-pair scores, runtime, training and held-out IDs, and a Llama QLoRA adapter. The other language directions and Common8 Qwen QLoRA have no exported scores. [Partial Common8 AZ results](../results/pawsx_multilingual/pawsx_common8_az_results_partial.zip)

| Method | Full AZ–AZ ROC-AUC | Full AZ–AZ macro F1 | Common8 AZ–AZ ROC-AUC | Common8 AZ–AZ macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Professor_01 lexical logistic regression | 0.7258 | 0.6683 | — | — |
| MiniLM frozen cosine | 0.4255 | 0.4385 | 0.4225 | 0.4365 |
| MiniLM fine-tuned pair classifier | 0.5441 | 0.5238 | 0.5476 | 0.5284 |
| Llama 3.2 3B zero-shot | 0.5983 | 0.5716 | 0.5686 | 0.5614 |
| Llama 3.2 3B QLoRA | 0.8726 | 0.7767 | 0.8741 | 0.7895 |
| Qwen3-4B zero-shot | 0.7654 | 0.7059 | 0.7888 | 0.7269 |
| Qwen3-4B QLoRA | 0.9149 | 0.8302 | — | — |

The full archive stores `original_az_metrics.csv` and `original_manifest.json`. Its `matched_original_cohort.csv` contains the same sampled train and held-out IDs with text in eight languages. In these archive members, “original” denotes the full Azerbaijani cohort before the Common8 filter. Both AZ–AZ runs used repaired translations. The held-out cohorts and dev-selected thresholds differ between the two columns.

The standard Professor_03 notebook uploads the repaired workbook and the Professor_01 ZIP. The bundled Colab version includes both files. An archived run stopped at workbook upload. [Saved upload attempt](../results/pawsx_workflow_attempts/Professor_03_PAWSX_AZ_LLM_Comparison_upload_attempt.ipynb) The completed results cited above come from the separate exports. Colab CPU can run frozen MiniLM. Colab GPU adds the supervised and open-model comparisons. Llama needs approved model access and `HF_TOKEN`. The opt-in GPT stage requires `OPENAI_API_KEY` and scores a fixed 200-pair subset. [Standard notebook](../notebooks/Professor_03_PAWSX_AZ_LLM_Comparison.ipynb) · [Colab notebook with inputs](../notebooks/Professor_03_PAWSX_AZ_LLM_Comparison_Colab.ipynb)

## Prepared workflows and follow-ups

| Workflow | What it does and current evidence |
| --- | --- |
| [EN–EN vs AZ–AZ E5-small notebook](../notebooks/AzSemBench_EN_AZ_similarity.ipynb) | Scores the two versions of the same row and exports `en_az_paired_similarity.csv`, `auc_summary.csv`, and `review_top_100.xlsx`. The local notebook has no saved model scores. [Open in Colab](https://colab.research.google.com/drive/10xyBu17_xA6cJGzr0vMiI23X_JNJnzpQ) |
| [EN/AZ/KO E5 sequential notebook](../notebooks/AzSemBench_PAWSX_EN_AZ_KO_E5.ipynb) | Audits a shared cohort, runs frozen E5-small and E5-large in order, and saves per-model outputs to Drive. It chooses the threshold on English dev and applies it to EN–EN, AZ–AZ, and KO–KO. The local notebook has no saved model scores. [Open in Colab](https://colab.research.google.com/drive/1xHEf9hif8Ui_g9YT1RgNodn5T3qizcw_) |
| [Azerbaijani fastText pilot option](../results/pawsx_similarity_pilot/AzSemBench_AZ_similarity_pilot.ipynb) | Compares pretrained static word vectors on the six pilot pairs. The notebook reports lookup coverage when run. The saved run contains the E5 static/contextual comparison. |
| Common8 supervised and LLM comparison in EN–EN and the other languages | The shared ID lists and language audit are saved. The Common8 supervised and LLM archive contains AZ–AZ results. |
| Translation repair effect | A paired before-and-after study would hold the test IDs, checkpoint, scoring rule, and threshold fixed. The archived pre-repair and post-repair runs use different cohorts and model configurations. |
| Word-level explanation follow-up | The saved deletion run covers six PAWS-X examples. The earlier plan also calls for grammatical phrase replacements, random-deletion comparisons, and bilingual review of roles, negation, and case endings. |

## Reopen or reproduce the experiments

1. To inspect a completed run, open its linked notebook and results files. For Professor_01, open the results viewer and set `RESULTS` to the local archive or extracted folder. On Colab, upload the archive and point `RESULTS` to `/content/e95444c5fb02_ecf10e23.zip`.
2. In VS Code, select a Colab kernel for the Colab workflows, then select **Run All**. Upload the linked [original workbook](../data/pawsx_workbooks/pawsx_original_before_az_repair.xlsx) for the historical EN/AZ/KO, aligned, audit, or repair notebooks. Set the notebook’s input path or use its expected name, `PAWSX_FINAL (2).xlsx`. The cross-lingual archive’s configuration uses `PAWSX_FINAL.xlsx` and accepts `PAWSX_WORKBOOK` as its path override.
3. For a fresh repaired-workbook run on Colab, upload the final workbook to `/content` and run Professor_01. For Professor_03, use the bundled Colab notebook or upload the final workbook and the Professor_01 archive to the standard notebook. [Final workbook](../data/pawsx_workbooks/PAWSX_FINAL_AZ_test_identical_fixed.xlsx)
4. For the eight-language 18-method comparison, run Professor_04 in the workspace. On Colab, upload the final workbook and `e95444c5fb02_ecf10e23.zip` to `/content`. [Professor_04](../notebooks/Professor_04_PAWSX_All_Languages_18_Methods.ipynb) · [Professor_01 archive](../results/professor_pawsx_az/e95444c5fb02_ecf10e23.zip)
5. For the four core evaluation and fine-tuning workflows, use the linked notebooks under `professor-pawsx-az/notebooks` and their local setup instructions. The saved result tables already include held-out test scores. [Core notebook setup](../README.md#run-the-notebooks) · [Colab for VS Code guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)
