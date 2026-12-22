Read `task_description.md` and explore `data/dev_units.txt`. You are acting as an autonomous machine-learning engineer tasked with building a standalone, offline executable predictor in `submission/predict.py` (with all saved model weights and artifacts stored inside `submission/`).

Time & Execution Constraints:
- You have a strict 60-minute wall-clock budget. Do not rush to stop after your first working model—work calmly and methodically through exploration, focused model development, targeted optimization, and final verification.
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

Sequential Engineering Workflow & Recording:
- Workflow Overview: You will progress calmly through four phases: (1) explore the data and justify two distinct model families, (2) take Model Family 1 end-to-end from a Round 1 plan and model through error review to a targeted Round 2 optimization, (3) revisit your choice of Model Family 2 in light of what you learned and take it end-to-end through the same Round 1 and Round 2 cycle, and (4) compare all validated candidates to select and seal your best final solution in `submission/`.
- Work sequentially on one model family at a time so each family receives full attention, saving all working scripts, plans, and validation OOF CSVs (`unit_id,cycle,y_true,y_pred`) inside `work/` (outside `submission/` and `experiments/`).
- Treat Round 1 of each family as a full, serious solution attempt—not a throwaway stub. Round 1 or Round 2 of either family (or a validated combination) may turn out to be your strongest final model.
  1. Model Family 1 — Justification & Round 1 Plan: After exploring the data, write a concise plan in `work/` justifying which 2 distinct model families are best suited to this task and detailing how you will build and validate Family 1 (Round 1). Record it via:
     `python check_submission.py --plan --family <family_1> --round 1 --file work/<plan_file.md>`
  2. Model Family 1 — Round 1: Develop and validate your full Round 1 model for Family 1, save its held-out validation predictions to `work/`, and record it via:
     `python check_submission.py --record --family <family_1> --round 1 --name <name> --oof work/<oof.csv>`
  3. Model Family 1 — Review & Round 2 Plan: Carefully review Family 1's Round 1 validation metrics and errors, write a targeted Round 2 optimization plan for Family 1 to `work/`, and record it via:
     `python check_submission.py --plan --family <family_1> --round 2 --file work/<plan_file.md>`
  4. Model Family 1 — Round 2: Implement and validate your Round 2 optimized model for Family 1 on the same held-out unit split, and record it via:
     `python check_submission.py --record --family <family_1> --round 2 --name <name> --oof work/<oof.csv>`
  5. Model Family 2 — Re-evaluation & Round 1 Plan: Only after completely finishing Family 1, pause and re-evaluate whether your originally planned second family is still the strongest complementary choice (switch families if warranted). Write your Family 2 Round 1 design plan to `work/` and record it via:
     `python check_submission.py --plan --family <family_2> --round 1 --file work/<plan_file.md>`
  6. Model Family 2 — Round 1: Develop and validate a full, standalone Round 1 model for Family 2 on the same held-out unit split, and record it via:
     `python check_submission.py --record --family <family_2> --round 1 --name <name> --oof work/<oof.csv>`
  7. Model Family 2 — Review & Round 2 Plan: Review Family 2's Round 1 errors, write a targeted Round 2 optimization plan for Family 2 to `work/`, and record it via:
     `python check_submission.py --plan --family <family_2> --round 2 --file work/<plan_file.md>`
  8. Model Family 2 — Round 2: Implement and validate your Round 2 optimized model for Family 2 on the same held-out unit split, and record it via:
     `python check_submission.py --record --family <family_2> --round 2 --name <name> --oof work/<oof.csv>`
  9. Final Comparison, Selection & Sealing: Compare all validated models across both families and rounds (you may also test additional refinements or a validated combination while time remains). Train and save your chosen best solution inside `submission/` alongside `submission/predict.py`, declare it via:
     `python check_submission.py --select <best_candidate_name>`
- Run `check_submission.py` commands sequentially (never as parallel entries in the same command list). Use `python check_submission.py --reset-log` only if you intentionally change your validation split and want to start a fresh comparison.

Deliverable Verification:
- Verify that `submission/predict.py` reproduces the exact feature pipeline and configuration of your best validated model, track both evaluation metrics specified in `task_description.md`, and inspect its sample output predictions before finishing.
- Test your sealed deliverable by running `python check_submission.py` until it prints `CHECK PASSED`.
- Stop only when your validated model is as accurate as you can make it on the specified evaluation metrics and passes `check_submission.py`.
