# Retraining-Free Vocabulary Pruning for Indonesian Regional Languages: Fertility Allocation, Overlap, and Efficiency

Official code, statistical evaluation notebooks, and experimental logs for our group project evaluating retraining-free post-hoc vocabulary pruning on `microsoft/mdeberta-v3-base` across ten Indonesian regional languages in NusaX (95 fine-tuning runs across 5 random seeds on NVIDIA L4 GPUs).

## Team & Contribution Statement

Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia.

| Name | Student ID (NRP) | Role & Contributions |
| :--- | :---: | :--- |
| **Jois Valentin Purba** | `5003241096` | **Literature Synthesis, Error Audit & Shard B Execution:** Synthesized the 35-reference Related Work (28 journals 2021–2026); executed 5-seed NVIDIA L4 fine-tuning for **Shard B** ($K=5\text{k}$ main methods); conducted the fragmentation–error quartile audit, sentiment lexicon retention audit, and verified Buginese regression cases (Section VI-A); co-wrote Abstract, Related Work, and Limitations. |
| **Dwi Dharmawan** | `5003241103` | **Core Algorithm, Tokenizer Surgery & Shard A Execution:** Formulated Algorithm 1 (FPOAP) and leakage-free fallback rules ($|V_{\text{spec}}|=422$); implemented Protocol Buffer `spm.model` surgery and embedding matrix slicing; executed 5-seed NVIDIA L4 fine-tuning for **Shard A** (`Full_Unpruned`, `Keep_All_Observed`, and $K=2\text{k}$); co-wrote Introduction, Methodology, and set up repository structure & `experiment_config.yaml`. |
| **Retno Wahyu Kusuma Wardani** | `5003241101` | **Statistical Verification, Visualization & Shard C Execution:** Implemented the dual statistical protocol (10,000 stratified paired bootstrap, 5-seed paired $t$-tests, Holm–Bonferroni correction); executed 5-seed NVIDIA L4 fine-tuning for **Shard C** ($K=8\text{k}$ main methods); generated all 600 DPI figures (Fig. 1–Fig. 5) and compiled Tables II–III; co-wrote Results and Discussion. |
| **Muhamad Irwan Firmansyah** | `5003241190` | **Data Audit, Hardware Profiling & Shard D Execution:** Built the NusaX data loader, class distribution audit, baseline fertility & Jaccard overlap pipeline (Table I), and CPU runtime benchmark; executed 5-seed NVIDIA L4 fine-tuning for **Shard D** ($K=5\text{k}$ controlled ablations); ran NVIDIA L4 VRAM and 100-pass latency profiling (Table IV); co-wrote Experimental Setup, Conclusion, and handled final IEEE formatting & reproducibility checks. |

---

## Key Empirical Findings (5 Seeds, NVIDIA L4)

| Configuration | Emb. Params (M) | Inf. VRAM (MB) | Test Macro-F1 (%) | Fairness Gap (%) | `[UNK]` Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Full_Unpruned` ($K=250\text{k}$) | 192.77 | 4,317.8 | 79.80 ± 0.90 | 14.63 ± 2.55 | 0.00% |
| `Keep_All_Observed` ($K=9{,}918$) | **7.62** (-96.05%) | **1,491.4** (-65.5%) | **79.45 ± 1.07** | 15.49 ± 3.00 | 0.00% |
| `Global_Freq` ($K=5\text{k}$) | 3.84 | 1,433.4 | 78.69 ± 0.66 | 11.96 ± 1.30 | 0.00% |
| `FPOAP` ($\gamma=1.5$, $K=5\text{k}$) | 3.84 | 1,433.4 | 77.73 ± 0.73 | 14.16 ± 1.98 | 0.00% |
| `FPOAP` ($\gamma=1.5$, $K=2\text{k}$) | 1.54 | 1,398.0 | 76.66 ± 0.70 | 10.44 ± 2.66 | 0.00% |
| `Uniform` ($K=2\text{k}$) | 1.54 | 1,398.0 | 76.61 ± 1.05 | 9.99 ± 2.75 | 0.00% |

---

## Repository Structure

```text
final-project-sml-kelompok2/
├── configs/
│   └── experiment_config.yaml        # Centralized HF revision, seeds, hyperparams, budgets
├── src/
│   ├── __init__.py
│   ├── download_nusax.py             # Download official NusaX splits (CC BY-SA 4.0)
│   ├── compute_fertility.py          # Table I, pairwise Jaccard overlap, & V_spec (161 chars)
│   ├── prune_vocab.py                # Algorithm 1 (FPOAP), baselines, & spm.model surgery
│   ├── train_eval.py                 # Native PyTorch FP32 fine-tuning (5 seeds, Shards A-D)
│   ├── profile_hardware.py           # Peak VRAM & 100-pass latency profiling (Table IV)
│   ├── evaluate_stats.py             # Bootstrap 10k, paired t-test, Holm-Bonferroni, & error audit
│   └── generate_figures.py           # Generate Fig. 1 - Fig. 5 at 600 DPI
├── notebooks/
│   └── statistical_evaluation.ipynb  # Reproducible statistical verification & figure notebook
├── results/
│   ├── vspec_161_single_chars.json   # Full list of 161 single-char pieces in V_spec (Sec. III-A)
│   ├── all_runs_5seeds_L4.csv        # Raw 95-run log (19 configs x 5 seeds, NVIDIA L4)
│   ├── per_language_f1.csv           # Per-language Mean ± SD Macro-F1 (Table III)
│   ├── per_language_post_fertility_unk.csv # Per-language post-fertility & [UNK] (Sec. III-C, V-B)
│   ├── hardware_profile_L4.csv       # Hardware profile summary (Table IV)
│   ├── predictions/                  # Per-seed test predictions (.npy)
│   └── figures/                      # Publication figures (600 DPI PNG)
└── paper/
    ├── FP_SML_Kelompok2_Final.pdf    # Final IEEE paper (<= 8 pages excl. references)
    └── FP_SML_Kelompok2_Final.docx   # Final editable source manuscript
```

---

## Dataset, Model, & Hardware Details

- **Dataset:** [NusaX Sentiment](https://github.com/IndoNLP/nusax/tree/main/datasets/sentiment) (Winata et al., EACL 2023), licensed under **CC BY-SA 4.0** (10 regional languages; 5,000 train / 1,000 valid / 4,000 test).
- **Backbone:** `microsoft/mdeberta-v3-base` (Hugging Face revision `a0484667b22365f84929a935b5e50a51f71f159d`), trained in **FP32**.
- **Random Seeds:** `42, 100, 2026, 7, 999` (19 configurations x 5 seeds = 95 runs).
- **Hardware & Runtime:**
  - GPU Training & Profiling: NVIDIA L4 (24 GB VRAM) — **9.45 total GPU hours** (8.50 ± 1.86 min/run unpruned; 5.83 ± 0.26 min/run pruned, 1.46x speedup).
  - CPU Pruning Benchmark: Intel Xeon 2.20 GHz — 4.54 ms average over 100 runs at $K=5\text{k}$.

---

## Setup & Installation

```bash
git clone https://github.com/dwidharmawan365-lgtm/final-project-sml-kelompok2.git
cd final-project-sml-kelompok2
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## Reproducing Every Table and Figure

1. **Download official NusaX splits:**
   ```bash
   python src/download_nusax.py --config configs/experiment_config.yaml --output_dir data/nusax
   ```

2. **Reproduce Table I, pairwise Jaccard overlap, & $V_{\text{spec}}$ (161 single-character pieces):**
   ```bash
   python src/compute_fertility.py --config configs/experiment_config.yaml --data_dir data/nusax --output_dir results
   ```

3. **Build & verify pruned vocabularies / `spm.model` surgery (optional standalone check):**
   ```bash
   python src/prune_vocab.py --config configs/experiment_config.yaml --data_dir data/nusax --output_dir pruned_models
   ```

4. **Reproduce Table II & Table III (95 fine-tuning runs across Shards A–D, 5 seeds):**
   ```bash
   python src/train_eval.py --config configs/experiment_config.yaml --data_dir data/nusax --shard A --output_dir results
   python src/train_eval.py --config configs/experiment_config.yaml --data_dir data/nusax --shard B --output_dir results
   python src/train_eval.py --config configs/experiment_config.yaml --data_dir data/nusax --shard C --output_dir results
   python src/train_eval.py --config configs/experiment_config.yaml --data_dir data/nusax --shard D --output_dir results
   ```

5. **Reproduce Table IV (Peak Inference VRAM & 100-pass Latency on CUDA GPU):**
   ```bash
   python src/profile_hardware.py --config configs/experiment_config.yaml --data_dir data/nusax --output results/hardware_profile_L4.csv
   ```

6. **Reproduce Statistical Tests (Bootstrap 10k, Paired t-test, Holm-Bonferroni) & Fragmentation–Error Audit (Section VI-A):**
   ```bash
   python src/evaluate_stats.py --config configs/experiment_config.yaml --data_dir data/nusax --results_dir results
   ```

7. **Reproduce All Figures (Fig. 1 – Fig. 5 at 600 DPI):**
   ```bash
   python src/generate_figures.py --input_csv results/all_runs_5seeds_L4.csv --output_dir results/figures
   ```

> **Quick Verification Without Re-Training:** Once the exported CSVs and per-seed prediction logs are placed in `results/`, steps 6 and 7 run directly on CPU in under 1 minute.

## License

Code is released under the MIT License ([`LICENSE`](LICENSE)). The NusaX dataset remains under its original CC BY-SA 4.0 license.
