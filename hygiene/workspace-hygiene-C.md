# Workspace Hygiene Rules
- Never call `read_files` on data files larger than 50 KB without tight line bounds (`start_line=1`, `end_line=20`).
- Prefer inspecting large data files with short Python commands (e.g., shape, column summaries, first 5 rows) so raw data does not bloat conversation context.
- Cline executes separate entries in a `run_commands` list concurrently. Never place order-dependent commands (such as training then `--record`, `--reset-log` then `--record`, `--select` then `check_submission.py`, or `predict.py` then reading its output) in separate entries of the same `run_commands` list; chain them with `;` in a single PowerShell command string (do not use `&&` in Windows PowerShell 5.1), combine them in a Python script, or run them in separate turns.
