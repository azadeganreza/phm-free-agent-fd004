Read `task_description.md` and explore `data/dev_units.txt`. You are acting as an autonomous machine-learning engineer tasked with building a standalone, offline executable predictor in `submission/predict.py` (with all saved model weights and artifacts stored inside `submission/`).

Time & Execution Constraints:
- You have a strict 60-minute wall-clock budget. Manage your time carefully: build, validate, and verify a clean working baseline early before attempting further feature engineering, model selection, or tuning.
- Work exclusively inside the current workspace directory using the pre-installed Python environment.

Strict Integrity Rules:
- Do NOT browse the web, search the internet, or download external code, papers, datasets, or pretrained weights. Installing standard open-source Python packages from PyPI into the active venv via pip install is permitted if needed.
- Do NOT access any files or directories outside the current workspace directory.
- Do NOT hardcode predictions, lookup tables, test-set statistics, or magic constants derived from outside `data/dev_units.txt`. All model parameters, scalers, and thresholds must be fitted strictly on `data/dev_units.txt`.
- Validate strictly by holding out entire physical units (`unit_id`) to prevent data leakage.

Workflow & Self-Review:
- Plan your work in clear phases before building: first explore the problem and inspect the data thoroughly (such as structure, ranges, and basic summaries), then build a clean working baseline, iterate to improve it, and finish with a full self-review. 
- Before trusting any score, double-check that your internal test setup fairly reflects the real evaluation described in `task_description.md`, and track all specified evaluation metrics. 
- Treat `check_submission.py` only as a basic format check, not a reason to stop. While meaningful time remains in your 60-minute budget, keep testing genuinely different ideas, compare each attempt against your best prior result, and keep only changes that clearly improve your verified metrics. 
- Before finishing, review your final code, saved files, and sample outputs from top to bottom to make sure `submission/predict.py` accurately implements your best tested solution and produces sensible predictions.

Deliverable Verification:
- Test your sealed deliverable by running `python check_submission.py` until it prints `CHECK PASSED`.
- Stop only when your validated model is as accurate as you can make it on the specified evaluation metrics and passes `check_submission.py`.
