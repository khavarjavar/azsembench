# Repaired PAWS-X AZ–AZ model comparisons

Both archives report Azerbaijani–Azerbaijani results. The full run has 1,823 test pairs and aligned text in eight languages. The partial Common8 run has 1,699 test pairs that passed the shared-language audit.

- Qwen3-4B QLoRA led the full AZ–AZ run with 0.9149 ROC-AUC and 0.8302 macro F1. Open `original_az_metrics.csv` for its scores. [Full AZ results and multilingual inputs](pawsx_full_az_results_and_multilingual_inputs.zip)
- Llama 3.2 3B QLoRA led the five saved Common8 methods with 0.8741 ROC-AUC and 0.7895 macro F1. Open `az/metrics.csv` for its scores. [Partial Common8 archive](pawsx_common8_az_results_partial.zip)
