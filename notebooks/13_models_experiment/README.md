# PAWS-X 13-model experiment

One independent notebook for every model/setting in the screenshot. Each runs AZ, EN, KO, DE, ES, FR, JA, and ZH on the same 26,297 train, 1,418 dev, and 1,531 test PAWS-X pairs. The notebooks download the SHA-256-verified workbook and cohort from the published K2 commit, and all workers use pinned model revisions.

## Run in parallel

1. Open a model notebook in Colab with a GPU, or send that IPYNB to a teammate with a CUDA-enabled PyTorch kernel.
2. Start the six training notebooks (01–06) on the available GPUs. The frozen and zero-shot notebooks can run in other sessions. If colleagues share a model setting, give each person a different RUN_LANGUAGES subset, for example AZ/EN/KO/DE and ES/FR/JA/ZH. Those selections save to distinct directories.
3. Enable USE_DRIVE to keep completed conditions across Colab sessions. Rerun the notebook with the same language selection and output folder to reuse completed results. Add HF_TOKEN with approved Llama model access for notebooks 05 and 07.
4. Save completed ZIPs in `results/` using the matching notebook name, such as `13_minilm_l12_existing.zip`. A ZIP contains the metrics, predictions, and run metadata. If teammates ran separate language subsets, put their archives in separate subfolders so they can share the same filename.
5. Make the result ZIPs available to the CPU runtime and run [00_Collect_Results.ipynb](00_Collect_Results.ipynb) with `INPUT_DIR` set to their folder. The collector also accepts the original `pawsx_13models_shard_*.zip` filenames and shows completion across all 104 conditions.

There are 48 training conditions in the matrix. Same-day completion depends on available GPU time and parallel capacity. [Colab GPU availability](https://research.google.com/colaboratory/faq.html#resource-limits)

## Model notebooks

| Notebook | Model | Setting |
| --- | --- | --- |
| [01_mdeberta_fine_tuned.ipynb](01_mdeberta_fine_tuned.ipynb) | mDeBERTa-v3-base | Fine-tuned |
| [02_xlmr_fine_tuned.ipynb](02_xlmr_fine_tuned.ipynb) | XLM-R-base | Fine-tuned |
| [03_mbert_fine_tuned.ipynb](03_mbert_fine_tuned.ipynb) | Multilingual BERT | Fine-tuned |
| [04_qwen3_4b_qlora.ipynb](04_qwen3_4b_qlora.ipynb) | Qwen3-4B | QLoRA |
| [05_llama32_3b_qlora.ipynb](05_llama32_3b_qlora.ipynb) | Llama 3.2 3B | QLoRA |
| [06_distilbert_fine_tuned.ipynb](06_distilbert_fine_tuned.ipynb) | Multilingual DistilBERT | Fine-tuned |
| [07_llama32_3b_zero_shot.ipynb](07_llama32_3b_zero_shot.ipynb) | Llama 3.2 3B | Zero-shot |
| [08_e5_large_existing.ipynb](08_e5_large_existing.ipynb) | Multilingual E5-large | Frozen |
| [09_multilingual_mpnet_existing.ipynb](09_multilingual_mpnet_existing.ipynb) | Multilingual MPNet | Frozen |
| [10_qwen3_4b_zero_shot.ipynb](10_qwen3_4b_zero_shot.ipynb) | Qwen3-4B | Zero-shot |
| [11_localdoc_minilm_existing.ipynb](11_localdoc_minilm_existing.ipynb) | LocalDoc MiniLM | Frozen |
| [12_labse_existing.ipynb](12_labse_existing.ipynb) | LaBSE | Frozen |
| [13_minilm_l12_existing.ipynb](13_minilm_l12_existing.ipynb) | MiniLM-L12 | Frozen |

[Single-notebook suite](../Professor_05_PAWSX_Eight_Languages_13_Models.ipynb)
