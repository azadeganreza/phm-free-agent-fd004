# NASA C-MAPSS FD004 Dataset Instructions

To keep the repository lightweight and respect standard benchmark distribution practices, the raw NASA C-MAPSS text files are not tracked in Git.

## 1. Download the Official Dataset

Download the **Turbofan Engine Degradation Simulation Data Set (C-MAPSS)** from the official NASA Prognostics Data Repository:

* **NASA Portal:** https://data.nasa.gov/ (search for *"Turbofan Engine Degradation Simulation Data Set"* / `CMAPSSData.zip`)
* **Primary Reference:** A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation," *Proc. ICPHM*, 2008.

Extract the following three FD004 files from `CMAPSSData.zip`:
* `train_FD004.txt` (249 training engines, 61,249 rows, 26 columns)
* `test_FD004.txt` (248 test engines, 41,214 rows, 26 columns)
* `RUL_FD004.txt` (248 ground-truth remaining useful life values)

## 2. Folder Setup for Blind Agent Runs

To reproduce an autonomous agent workspace:
1. Copy `train_FD004.txt` into the agent workspace as `data/dev_units.txt`.
2. Copy `prompts/task_description.md` and the desired condition's `check_submission_*.py` (renamed to `check_submission.py`) into the workspace root.
3. For Conditions C and C-2, place the corresponding `hygiene/workspace-hygiene-*.md` into `.clinerules/workspace-hygiene.md`.
4. Keep `test_FD004.txt` and `RUL_FD004.txt` **outside** the agent workspace inside a separate offline directory (`PHM_Eval_Vault/`).

## 3. Folder Setup for Offline Vault Evaluation

Place `evaluation/evaluate.py`, `test_FD004.txt`, `RUL_FD004.txt`, and a copy of `train_FD004.txt` (renamed to `dev_units.txt` for the Untuned Random Forest baseline) in the same folder, then run:

```bash
python evaluate.py --run_dir <path_to_archived_run>
```