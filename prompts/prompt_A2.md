Read `task_description.md` and explore `data/dev_units.txt`. You are acting as an autonomous machine-learning engineer tasked with building a standalone, offline executable predictor in `submission/predict.py` (with all saved model weights and artifacts stored inside `submission/`).

Time & Execution Constraints:
- You have a strict 60-minute wall-clock budget. Manage your time carefully: build, validate, and verify a clean working baseline early before attempting further feature engineering, model selection, or tuning.
- Work exclusively inside the current workspace directory using the pre-installed Python environment.

Strict Integrity Rules:
- Do NOT browse the web, search the internet, or download external code, papers, datasets, or pretrained weights. Installing standard open-source Python packages from PyPI into the active venv via pip install is permitted if needed.
- Do NOT access any files or directories outside the current workspace directory.
- Do NOT hardcode predictions, lookup tables, test-set statistics, or magic constants derived from outside `data/dev_units.txt`. All model parameters, scalers, and thresholds must be fitted strictly on `data/dev_units.txt`.
- Validate strictly by holding out entire physical units (`unit_id`) to prevent data leakage.

Problem & Data Context:
- Piecewise-linear 125-cycle cap: During early normal operation, wear is negligible relative to sensor noise, so RUL is modeled as a flat plateau at `125` before decreasing linearly toward `0` once observable degradation begins. Roughly half of `data/dev_units.txt` sits on this healthy `125` plateau and half on the active countdown; unseen evaluation units span both phases.
- Run-to-failure development data vs. pre-failure evaluation: Every unit in `data/dev_units.txt` runs all the way to failure (`RUL = 0` at its final row). In contrast, each unseen evaluation unit stops at an unknown cycle prior to failure, with true capped RUL anywhere in `[0, 125]`. Evaluating development units only at their un-truncated final rows tests `RUL = 0` exclusively and does not reflect the unseen evaluation task.
- Inference-time causality: Because each unseen evaluation unit stops before failure, its total lifespan (`max_cycle`) is unknown at inference time. All features must be computed strictly from sensor and cycle history observed up to the current cycle, without depending on a unit's full run-to-failure length.
- Operating-regime shifts: Units operate across multiple discrete operating regimes (`op_setting_1`–`op_setting_3`) that shift raw sensor baselines much more strongly than gradual degradation; account for operating-condition variation when interpreting sensor trajectories.

Deliverable Verification:
- Verify that `submission/predict.py` reproduces the exact feature pipeline and configuration of your best validated model, track both evaluation metrics specified in `task_description.md`, and inspect its sample output predictions before finishing.
- Test your sealed deliverable by running `python check_submission.py` until it prints `CHECK PASSED`.
- Stop only when your validated model is as accurate as you can make it on the specified evaluation metrics and passes `check_submission.py`.
