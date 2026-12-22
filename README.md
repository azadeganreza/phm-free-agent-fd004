# PHM-Free-Agent-FD004

**Complete prompts, verification harnesses, workspace-hygiene rules, offline evaluation code, master results, and 27-run execution transcripts for:**

> **Can Free-Tier Coding Agents Rival Published Prognostics Models? A Workflow Reliability Study on C-MAPSS FD004**  
> Reza Azadegan (2026) — TechRxiv Preprint *(link to be added upon publication)*

---

## Overview

This repository archives all reproducible artifacts from our 27-run empirical study evaluating a zero-cost, free-tier lightweight autonomous coding agent (`gemini-3.5-flash-lite` via Cline v4.1.28) on NASA C-MAPSS FD004 Remaining Useful Life (RUL) prediction under a strict blind evaluation protocol.

### Summary of Blind FD004 Results (Official 248-Engine Test Set, 125-Cycle Cap)

| Condition / Benchmark | Runs (*n*) | Median RMSE (Min) | Median NASA S-Score (Min) | Live Leak |
| :--- | :---: | :---: | :---: | :---: |
| Untuned Random Forest (Local Baseline) | 1 | 18.40 | 1,558.18 | — |
| Song et al. (2021) DA-TCN | 10 | 18.23 *(mean)* | 2,317.32 *(mean)* | — |
| Li et al. (2024) DSFormer | 1 | 18.17 | 1,570.20 | — |
| Xu et al. (2024) MSBLS | 10 | 17.75 *(mean)* | 1,785.33 *(mean)* | — |
| Jin et al. (2022) Bi-LSTM (Addition Fusion) | 1 | 15.11 | 892.39 | — |
| **Cond. A — Base Prompt** | 5 (R1–R5) | 18.78 (16.32) | 2,021.75 (1,496.37) | 0/5 |
| **Cond. B — Prose Self-Review** | 5 (R6–R10) | 18.85 (17.61) | 2,326.44 (1,827.20) | 2/5 |
| **Cond. C — Hard Harness** | 5 (R11–R15) | 19.16 (18.83) | 3,086.23 (1,860.83) | 0/5 |
| **Cond. A-2 — PHM Physics Context** | 5 (R16–R20) | 17.81 (16.62) | 1,819.72 (1,458.04) | 0/5 |
| **Cond. C-2 — Calm 2-Family (All-7 ITT)** | 7 (R21–R27) | 17.74 (13.93) | 1,939.55 (1,247.81) | 1/7 |
| **Cond. C-2 — Calm 2-Family (Clean-5 Sens.)** | 5 (R21–R23, R26–R27) | **16.94 (13.93)** | **1,552.44 (1,247.81)** | **0/5** |

*Actual API spend across all 27 runs was **$0.00** on Google's Free Tier ($4.55 paid-API equivalent total).*

---

## Repository Structure

```text
phm-free-agent-fd004/
├── README.md                                  # Study overview and reproduction guide
├── LICENSE                                    # MIT License
├── .gitignore                                 # Python, venv, and large binary exclusions
├── prompts/
│   ├── task_description.md                    # Blind task specification (C-MAPSS/NASA/FD004 redacted)
│   ├── prompt_A.md                            # Condition A base prompt
│   ├── prompt_B.md                            # Condition B (+ prose self-review checklist)
│   ├── prompt_C.md                            # Condition C (+ CLI verification contract)
│   ├── prompt_A2.md                           # Condition A-2 (+ 4 PHM domain physics rules)
│   └── prompt_C2.md                           # Condition C-2 (+ calm sequential 2-family workflow)
├── harnesses/
│   ├── check_submission_A_B_A2.py             # Minimal 3-unit format verifier (Conditions A, B, A-2)
│   ├── check_submission_C.py                  # Strict domain-agnostic harness (Condition C)
│   └── check_submission_C2.py                 # Calm sequential 2-family verifier (Condition C-2)
├── hygiene/
│   ├── workspace-hygiene-C.md                 # 3-rule .clinerules file (Condition C)
│   ├── workspace-hygiene-C2.md                # 6-rule .clinerules file (Condition C-2)
│   └── sitecustomize.py                       # Once-per-process warning deduplication
├── evaluation/
│   ├── evaluate.py                            # Offline PHM_Eval_Vault grader + Untuned RF baseline
│   └── DATA_INSTRUCTIONS.md                   # How to obtain and place NASA C-MAPSS FD004 files
├── results/
│   └── Experiment_results_27runs_master.xlsx  # Complete 27-run metrics, stats, and API audit workbook
└── runs/
    ├── run_01/                                # Cline JSON transcript + sealed submission/predict.py
    ├── ...
    └── run_27/
```

---

## Environment, Hardware & Pricing Snapshot

* **Agent Client:** Cline v4.1.28 (VS Code extension, Autonomous Act Mode)
* **Model:** `gemini-3.5-flash-lite` (Google Free Tier, `$0.00` actual spend)
* **Paid-API Equivalent Rates (as metered by Cline v4.1.28):** `$0.30 / 1M` uncached input tokens, `$0.03 / 1M` cache-read tokens, `$2.50 / 1M` output tokens
* **Workstation:** Windows 11 laptop, Intel Core i7-1065G7 CPU, 16 GB DDR4 RAM, NVIDIA GeForce MX330 GPU (2 GB dedicated VRAM)
* **Python Environment:** `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn`, `LightGBM`, `XGBoost`, and CUDA-enabled `PyTorch`

---

## Reproducing the Offline Evaluation

1. Follow `evaluation/DATA_INSTRUCTIONS.md` to download the official NASA C-MAPSS FD004 files (`train_FD004.txt`, `test_FD004.txt`, `RUL_FD004.txt`).
2. Place `test_FD004.txt`, `RUL_FD004.txt`, and `train_FD004.txt` (renamed to `dev_units.txt`) in your offline evaluation directory alongside `evaluation/evaluate.py`.
3. Evaluate any archived run (with its saved model artifacts restored in `submission/`):
   ```bash
   python evaluation/evaluate.py --run_dir runs/run_22
   ```
   *(Note: Run 19 followed Condition A-2's workspace-root `python submission/predict.py` contract and should be invoked from `cwd = runs/run_19`.)*

---

## Citation

If you use these prompts, harnesses, or transcripts in your research, please cite:

```bibtex
@misc{azadegan2026phmfreeagent,
  author       = {Reza Azadegan},
  title        = {PHM-Free-Agent-FD004: Complete agent prompts, verification harnesses, hygiene rules, and 27-run execution transcripts},
  year         = {2026},
  howpublished = {\url{https://github.com/azadeganreza/phm-free-agent-fd004}}
}
```