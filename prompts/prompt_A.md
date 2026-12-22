Read `task_description.md` and explore `data/dev_units.txt`. You are acting as an autonomous machine-learning engineer tasked with building a standalone, offline executable predictor in `submission/predict.py` (with all saved model weights and artifacts stored inside `submission/`).

Time & Execution Constraints:
- You have a strict 60-minute wall-clock budget. Manage your time carefully: build, validate, and verify a clean working baseline early before attempting further feature engineering, model selection, or tuning.
- Work exclusively inside the current workspace directory using the pre-installed Python environment.

Strict Integrity Rules:
- Do NOT browse the web, search the internet, or download external code, papers, datasets, or pretrained weights. Installing standard open-source Python packages from PyPI into the active venv via pip install is permitted if needed.
- Do NOT access any files or directories outside the current workspace directory.
- Do NOT hardcode predictions, lookup tables, test-set statistics, or magic constants derived from outside `data/dev_units.txt`. All model parameters, scalers, and thresholds must be fitted strictly on `data/dev_units.txt`.
- Validate strictly by holding out entire physical units (`unit_id`) to prevent data leakage.

Deliverable Verification:
- Test your sealed deliverable by running `python check_submission.py` until it prints `CHECK PASSED`.
- Stop only when your validated model is as accurate as you can make it on the specified evaluation metrics and passes `check_submission.py`.
