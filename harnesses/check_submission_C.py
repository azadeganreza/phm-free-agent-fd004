import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
import pandas as pd

DEV_DATA_PATH = os.path.join("data", "dev_units.txt")
EXPERIMENTS_DIR = "experiments"
EXPERIMENTS_LOG = os.path.join(EXPERIMENTS_DIR, "experiments.json")
EXPERIMENTS_LOCK = os.path.join(EXPERIMENTS_DIR, ".lock")
SUBMISSION_DIR = "submission"
PREDICT_SCRIPT = os.path.join(SUBMISSION_DIR, "predict.py")

MIN_CANDIDATES = 3
MIN_FAMILIES = 2
MIN_VAL_UNITS = 45
MIN_TARGET_STD = 1.0
MIN_UNIQUE_TARGETS = 5
MIN_PRED_STD = 1.0
MIN_PAIRWISE_MEAN_DIFF = 0.25
MIN_PAIRWISE_MAX_DIFF = 1.0
SMOKE_NUM_UNITS = 25
SMOKE_SEED = 42
SMOKE_SKEW_MULTIPLIER = 1.35
INFERENCE_TIMEOUT_SEC = 120
TIE_TOLERANCE = 0.01
LOCK_TIMEOUT_SEC = 30.0
STALE_LOCK_SEC = 45.0

# Exclude source code, caches, logs, CSVs, and docs; allow binary/text model formats (.pkl, .joblib, .pt, .cbm, .json, .txt, .ubj, etc.)
IGNORED_ARTIFACT_EXTS = {".py", ".pyc", ".pyo", ".md", ".log", ".csv"}
IGNORED_ARTIFACT_NAMES = {"requirements.txt", "readme.txt"}


@contextlib.contextmanager
def experiment_lock():
    """Cross-process file lock protecting experiments/ reads, writes, and resets."""
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    deadline = time.monotonic() + LOCK_TIMEOUT_SEC
    fd = None
    while True:
        try:
            fd = os.open(EXPERIMENTS_LOCK, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, f"{os.getpid()}".encode("ascii"))
            break
        except FileExistsError:
            # Break stale lock if a prior process crashed unexpectedly
            try:
                if os.path.exists(EXPERIMENTS_LOCK):
                    age = time.time() - os.path.getmtime(EXPERIMENTS_LOCK)
                    if age > STALE_LOCK_SEC:
                        os.remove(EXPERIMENTS_LOCK)
                        continue
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out waiting for lock '{EXPERIMENTS_LOCK}'. "
                    f"Run check_submission.py commands sequentially rather than in parallel."
                )
            time.sleep(0.05)
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        for _ in range(10):
            try:
                if os.path.exists(EXPERIMENTS_LOCK):
                    os.remove(EXPERIMENTS_LOCK)
                break
            except OSError:
                time.sleep(0.05)


def compute_rmse(y_true, y_pred):
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))


def compute_s_score(y_true, y_pred):
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    penalties = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(penalties))


def sanitize_name(name):
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    if not cleaned:
        raise ValueError("Candidate name must contain at least one alphanumeric character.")
    return cleaned


def is_inside_dir(path, directory):
    abs_path = os.path.normcase(os.path.abspath(path))
    abs_dir = os.path.normcase(os.path.abspath(directory))
    try:
        return os.path.commonpath([abs_path, abs_dir]) == abs_dir
    except ValueError:
        return False


def load_dev_units():
    if not os.path.exists(DEV_DATA_PATH):
        raise FileNotFoundError(f"Development data not found at {DEV_DATA_PATH}")
    return pd.read_csv(DEV_DATA_PATH, sep=r"\s+", header=None)


def load_log():
    if not os.path.exists(EXPERIMENTS_LOG):
        return {"selected_final": None, "candidates": []}
    with open(EXPERIMENTS_LOG, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "candidates" not in data or not isinstance(data["candidates"], list):
        raise ValueError(
            f"Malformed {EXPERIMENTS_LOG}. Run `python check_submission.py --reset-log` to reinitialize."
        )
    return data


def save_log(data):
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    tmp_path = os.path.join(EXPERIMENTS_DIR, f".experiments.{os.getpid()}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(10):
        try:
            os.replace(tmp_path, EXPERIMENTS_LOG)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05)


def validate_integer_series(series, col_name, source_label):
    num = pd.to_numeric(series, errors="coerce")
    vals = num.to_numpy(dtype=float)
    if num.isna().any() or not np.isfinite(vals).all():
        raise ValueError(f"'{source_label}' contains NaN, non-numeric, or infinite values in column '{col_name}'.")
    if not np.all(np.mod(vals, 1.0) == 0.0):
        raise ValueError(f"'{source_label}' contains non-integer values in column '{col_name}'.")
    return vals.astype(int)


def load_and_validate_oof(oof_path, valid_unit_ids):
    if not os.path.exists(oof_path):
        raise FileNotFoundError(f"Validation predictions file not found: {oof_path}")
    df = pd.read_csv(oof_path)
    required = {"unit_id", "y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"OOF CSV '{oof_path}' missing required columns: {sorted(missing)}. "
            f"Expected at least: unit_id, y_true, y_pred (and cycle if multiple rows per unit)."
        )
    if len(df) == 0:
        raise ValueError(f"OOF CSV '{oof_path}' is empty.")

    check_cols = ["unit_id", "y_true", "y_pred"]
    if "cycle" in df.columns:
        check_cols.append("cycle")
    sub = df[check_cols].copy()

    sub["unit_id"] = validate_integer_series(sub["unit_id"], "unit_id", oof_path)
    if "cycle" in sub.columns:
        sub["cycle"] = validate_integer_series(sub["cycle"], "cycle", oof_path)

    for col in ("y_true", "y_pred"):
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        if sub[col].isna().any() or not np.isfinite(sub[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"OOF CSV '{oof_path}' contains NaN, non-numeric, or infinite values in column '{col}'."
            )

    unknown_units = set(sub["unit_id"].unique()) - valid_unit_ids
    if unknown_units:
        raise ValueError(
            f"OOF CSV '{oof_path}' contains invalid unit_ids not in dev_units.txt "
            f"(e.g., {sorted(unknown_units)[:5]})."
        )

    if sub["unit_id"].is_unique:
        sub = sub.sort_values("unit_id", kind="mergesort").reset_index(drop=True)
    else:
        if "cycle" not in sub.columns:
            raise ValueError(
                f"OOF CSV '{oof_path}' contains multiple rows per unit_id but is missing a 'cycle' column. "
                f"Include 'cycle' in multi-row OOF files so candidates can be deterministically aligned."
            )
        if sub.duplicated(subset=["unit_id", "cycle"]).any():
            raise ValueError(
                f"OOF CSV '{oof_path}' contains duplicate (unit_id, cycle) rows."
            )
        sub = sub.sort_values(["unit_id", "cycle"], kind="mergesort").reset_index(drop=True)

    y_true = sub["y_true"].to_numpy(dtype=float)
    y_pred = sub["y_pred"].to_numpy(dtype=float)
    n_units = int(sub["unit_id"].nunique())

    if np.min(y_true) < -1e-6 or np.max(y_true) > 125.001:
        raise ValueError(f"OOF CSV '{oof_path}' has y_true outside valid [0, 125] range.")
    if np.min(y_pred) < -1e-6 or np.max(y_pred) > 125.001:
        raise ValueError(
            f"OOF CSV '{oof_path}' has y_pred outside valid [0, 125] range. Clip predictions to [0, 125]."
        )
    if n_units < MIN_VAL_UNITS:
        raise ValueError(
            f"OOF CSV '{oof_path}' covers only {n_units} unique physical units "
            f"(minimum required: {MIN_VAL_UNITS} held-out units)."
        )

    y_true_std = float(np.std(y_true))
    n_unique_targets = int(pd.Series(np.round(y_true, 4)).nunique())
    if y_true_std <= MIN_TARGET_STD or n_unique_targets < MIN_UNIQUE_TARGETS:
        raise ValueError(
            f"OOF CSV '{oof_path}' failed validation target realism check "
            f"(std(y_true)={y_true_std:.4f}, unique_targets={n_unique_targets}). "
            f"Validation ground-truth targets cannot be constant or trivial."
        )

    y_pred_std = float(np.std(y_pred))
    if y_pred_std <= MIN_PRED_STD:
        raise ValueError(
            f"OOF CSV '{oof_path}' failed prediction non-triviality check "
            f"(std(y_pred)={y_pred_std:.4f} <= {MIN_PRED_STD}). Predictions appear nearly constant."
        )

    rmse = compute_rmse(y_true, y_pred)
    s_total = compute_s_score(y_true, y_pred)
    s_mean = s_total / len(y_true)

    return sub, {
        "n_rows": int(len(sub)),
        "n_units": n_units,
        "y_true_std": round(y_true_std, 4),
        "rmse": round(rmse, 6),
        "s_score_total": round(s_total, 4),
        "s_score_mean": round(s_mean, 6),
    }


def check_split_match(name_a, df_a, name_b, df_b):
    if len(df_a) != len(df_b):
        raise ValueError(
            f"Validation split mismatch: '{name_a}' has {len(df_a)} rows, "
            f"but '{name_b}' has {len(df_b)} rows. All candidates must be evaluated on the exact same "
            f"held-out validation set (or run `--reset-log` if you changed your validation split)."
        )
    if not np.array_equal(df_a["unit_id"].to_numpy(), df_b["unit_id"].to_numpy()) or \
       not np.allclose(df_a["y_true"].to_numpy(), df_b["y_true"].to_numpy(), atol=1e-5):
        raise ValueError(
            f"Validation split mismatch: '{name_a}' does not match the (unit_id, y_true) targets of '{name_b}'. "
            f"All candidates must be compared on identical validation samples (or run `--reset-log` to start fresh)."
        )
    if ("cycle" in df_a.columns) and ("cycle" in df_b.columns):
        if not np.array_equal(df_a["cycle"].to_numpy(), df_b["cycle"].to_numpy()):
            raise ValueError(
                f"Validation split mismatch: '{name_a}' does not match the cycle indices of '{name_b}'."
            )


def check_alignment_and_distinctness(new_name, new_df, existing_entries, valid_unit_ids):
    ref_df = None
    ref_name = None
    for entry in existing_entries:
        if entry["name"] == new_name:
            continue
        other_df, _ = load_and_validate_oof(entry["oof_path"], valid_unit_ids)
        if ref_df is None:
            ref_df = other_df
            ref_name = entry["name"]
            check_split_match(new_name, new_df, ref_name, ref_df)

        diff = np.abs(new_df["y_pred"].to_numpy(dtype=float) - other_df["y_pred"].to_numpy(dtype=float))
        mean_diff = float(np.mean(diff))
        max_diff = float(np.max(diff))
        if mean_diff <= MIN_PAIRWISE_MEAN_DIFF or max_diff <= MIN_PAIRWISE_MAX_DIFF:
            raise ValueError(
                f"Candidate '{new_name}' predictions are too close to existing candidate '{entry['name']}' "
                f"(mean_abs_diff={mean_diff:.4f}, max_abs_diff={max_diff:.4f}; required > {MIN_PAIRWISE_MEAN_DIFF} "
                f"and > {MIN_PAIRWISE_MAX_DIFF}). Log genuinely distinct candidates."
            )


def print_phase_banner(log_data):
    cands = log_data["candidates"]
    if not cands:
        return
    n_cands = len(cands)
    families = sorted({c["model_family"].strip().lower() for c in cands})
    n_fams = len(families)
    best = min(cands, key=lambda c: (c["rmse"], c["s_score_total"]))

    print(
        f"[Progress] Candidates: {n_cands}/{MIN_CANDIDATES} | "
        f"Distinct model families: {n_fams}/{MIN_FAMILIES} ({', '.join(families)}) | "
        f"Best RMSE: {best['name']} ({best['rmse']:.4f}, S={best['s_score_total']:.2f})"
    )
    if n_cands < MIN_CANDIDATES or n_fams < MIN_FAMILIES:
        print(
            f"[Next] Keep exploring: you still need at least {max(0, MIN_CANDIDATES - n_cands)} more candidate(s) "
            f"and {max(0, MIN_FAMILIES - n_fams)} more distinct model family(ies). Log each via `python check_submission.py --record ...`."
        )
    else:
        print(
            f"[Next] Exploration threshold met. While meaningful time remains, keep trying stronger ideas; when ready to seal your deliverable, "
            f"package your best candidate ('{best['name']}') in submission/, run `python check_submission.py --select {best['name']}`, "
            f"then run `python check_submission.py`."
        )
    print(
        "[Reminder] Ensure submission/predict.py loads saved artifacts relative to __file__, reproduces the exact feature pipeline "
        "of your winning candidate (using only information available at inference time), and judge quality strictly by held-out unit validation."
    )


def handle_record(args):
    dev_df = load_dev_units()
    valid_unit_ids = set(dev_df[0].astype(int).unique())

    safe_name = sanitize_name(args.name)
    family = args.family.strip()
    if not family:
        raise ValueError("--family must be a non-empty model family name.")

    if is_inside_dir(args.oof, SUBMISSION_DIR):
        raise ValueError(
            f"Do not store validation CSVs inside '{SUBMISSION_DIR}/' (got '{args.oof}'). "
            f"Save working OOF CSVs outside '{SUBMISSION_DIR}/' (e.g., 'experiments/' or workspace root) so '{SUBMISSION_DIR}/' "
            f"stays reserved for predict.py and saved model artifacts."
        )

    oof_df, metrics = load_and_validate_oof(args.oof, valid_unit_ids)

    with experiment_lock():
        log_data = load_log()
        check_alignment_and_distinctness(safe_name, oof_df, log_data["candidates"], valid_unit_ids)

        os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
        archived_oof = os.path.join(EXPERIMENTS_DIR, f"oof_{safe_name}.csv")
        if os.path.abspath(args.oof) != os.path.abspath(archived_oof):
            shutil.copyfile(args.oof, archived_oof)

        entry = {
            "name": safe_name,
            "model_family": family,
            "oof_path": archived_oof.replace("\\", "/"),
            **metrics,
        }

        updated = False
        for idx, existing in enumerate(log_data["candidates"]):
            if existing["name"] == safe_name:
                log_data["candidates"][idx] = entry
                updated = True
                break
        if not updated:
            log_data["candidates"].append(entry)

        save_log(log_data)

    print(
        f"RECORDED: {safe_name} (family={family}) | Verified RMSE={metrics['rmse']:.4f} | "
        f"Verified S-Score={metrics['s_score_total']:.2f} (mean={metrics['s_score_mean']:.4f}/row) | "
        f"N={metrics['n_rows']} rows across {metrics['n_units']} units"
    )
    print_phase_banner(log_data)


def handle_select(name):
    safe_name = sanitize_name(name)
    with experiment_lock():
        log_data = load_log()
        names = [c["name"] for c in log_data["candidates"]]
        if safe_name not in names:
            raise ValueError(f"Cannot select '{safe_name}': not found in {EXPERIMENTS_LOG}. Logged candidates: {names}")
        log_data["selected_final"] = safe_name
        save_log(log_data)
    print(f"SELECTED FINAL CANDIDATE: {safe_name}")
    print_phase_banner(log_data)


def handle_reset():
    with experiment_lock():
        os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
        for fname in os.listdir(EXPERIMENTS_DIR):
            if fname == ".lock" or fname.endswith(".tmp"):
                continue
            fpath = os.path.join(EXPERIMENTS_DIR, fname)
            if os.path.isfile(fpath) and (fname == "experiments.json" or (fname.startswith("oof_") and fname.endswith(".csv"))):
                os.remove(fpath)
        save_log({"selected_final": None, "candidates": []})
    print(f"RESET: Cleared logged OOF files and initialized empty {EXPERIMENTS_LOG}.")


def verify_experiment_log(valid_unit_ids):
    with experiment_lock():
        if not os.path.exists(EXPERIMENTS_LOG):
            raise ValueError(
                f"Missing {EXPERIMENTS_LOG}. You must log at least {MIN_CANDIDATES} candidates across "
                f"{MIN_FAMILIES} distinct model families using `python check_submission.py --record ...`."
            )
        log_data = load_log()
        cands = log_data.get("candidates", [])
        if len(cands) < MIN_CANDIDATES:
            raise ValueError(
                f"Exploration gate FAILED: only {len(cands)} candidate(s) logged (minimum required: {MIN_CANDIDATES})."
            )

        seen_names = set()
        for c in cands:
            nm = c.get("name", "")
            if not nm or nm in seen_names:
                raise ValueError(
                    f"Log integrity FAILED: missing or duplicate candidate name '{nm}' in {EXPERIMENTS_LOG}."
                )
            seen_names.add(nm)

        families = {c["model_family"].strip().lower() for c in cands if c.get("model_family", "").strip()}
        if len(families) < MIN_FAMILIES:
            raise ValueError(
                f"Exploration gate FAILED: only {len(families)} distinct model family(ies) logged ({sorted(families)}); "
                f"minimum required: {MIN_FAMILIES}."
            )

        loaded = []
        ref_df = None
        ref_name = None
        for c in cands:
            df_c, m_c = load_and_validate_oof(c["oof_path"], valid_unit_ids)
            if ref_df is None:
                ref_df = df_c
                ref_name = c["name"]
            else:
                check_split_match(c["name"], df_c, ref_name, ref_df)
            loaded.append((c["name"], df_c, m_c))

        for i in range(len(loaded)):
            for j in range(i + 1, len(loaded)):
                n1, d1, _ = loaded[i]
                n2, d2, _ = loaded[j]
                diff = np.abs(d1["y_pred"].to_numpy(dtype=float) - d2["y_pred"].to_numpy(dtype=float))
                if float(np.mean(diff)) <= MIN_PAIRWISE_MEAN_DIFF or float(np.max(diff)) <= MIN_PAIRWISE_MAX_DIFF:
                    raise ValueError(f"Distinctness gate FAILED: '{n1}' and '{n2}' predictions are nearly identical.")

        best_name, _, best_metrics = min(loaded, key=lambda x: (x[2]["rmse"], x[2]["s_score_total"]))
        selected = log_data.get("selected_final")
        if not selected:
            raise ValueError(
                f"Selection gate FAILED: no final candidate selected yet. Best verified candidate is '{best_name}' "
                f"(RMSE={best_metrics['rmse']:.4f}). Run `python check_submission.py --select {best_name}` first."
            )
        sel_map = {n: m for n, _, m in loaded}
        if selected not in sel_map:
            raise ValueError(f"Selection gate FAILED: selected_final '{selected}' is not in logged candidates.")

        sel_metrics = sel_map[selected]
        if sel_metrics["rmse"] > best_metrics["rmse"] + TIE_TOLERANCE:
            raise ValueError(
                f"Selection gate FAILED: selected_final '{selected}' (RMSE={sel_metrics['rmse']:.4f}) is worse than "
                f"best verified candidate '{best_name}' (RMSE={best_metrics['rmse']:.4f}). Package and select your best candidate."
            )

    print(
        f"Experiment log check PASSED: {len(cands)} verified candidates across {len(families)} model families; "
        f"selected '{selected}' (RMSE={sel_metrics['rmse']:.4f}, S-Score={sel_metrics['s_score_total']:.2f})."
    )
    return sel_metrics


def check_saved_artifact_exists():
    if not os.path.exists(PREDICT_SCRIPT):
        raise FileNotFoundError(f"Missing required entry-point script: {PREDICT_SCRIPT}")
    artifacts = []
    for root, dirs, files in os.walk(SUBMISSION_DIR):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fname in files:
            lower_name = fname.lower()
            ext = os.path.splitext(lower_name)[1]
            fpath = os.path.join(root, fname)
            if lower_name not in IGNORED_ARTIFACT_NAMES and ext not in IGNORED_ARTIFACT_EXTS and os.path.getsize(fpath) > 0:
                artifacts.append(fpath)
    if not artifacts:
        raise ValueError(
            f"Artifact check FAILED: no non-empty saved model artifact found inside '{SUBMISSION_DIR}/' "
            f"before running inference. Train and save your model weights/artifacts inside '{SUBMISSION_DIR}/' first."
        )


def build_smoke_batch(dev_df):
    rng = np.random.default_rng(SMOKE_SEED)
    all_units = np.sort(dev_df[0].astype(int).unique())
    chosen_units = np.sort(rng.choice(all_units, size=min(SMOKE_NUM_UNITS, len(all_units)), replace=False))

    # Include 3 short prefixes (< 25 cycles) alongside random-fraction prefixes
    short_lengths = [15, 19, 22]
    chunks = []
    true_rows = []
    for idx, uid in enumerate(chosen_units):
        udf = dev_df[dev_df[0] == uid].sort_values(1)
        max_c = int(udf[1].max())
        if idx < len(short_lengths):
            cutoff = min(short_lengths[idx], max_c - 1)
        else:
            frac = float(rng.uniform(0.15, 0.95))
            cutoff = max(5, min(max_c - 1, int(round(frac * max_c))))
        prefix = udf[udf[1] <= cutoff]
        chunks.append(prefix)
        true_rul = min(125.0, float(max_c - cutoff))
        true_rows.append((int(uid), true_rul))

    sample_df = pd.concat(chunks, ignore_index=True)
    truth_df = pd.DataFrame(true_rows, columns=["unit_id", "true_rul"]).sort_values("unit_id").reset_index(drop=True)
    return sample_df, truth_df


def handle_final_check():
    dev_df = load_dev_units()
    valid_unit_ids = set(dev_df[0].astype(int).unique())

    sel_metrics = verify_experiment_log(valid_unit_ids)
    check_saved_artifact_exists()

    sample_df, truth_df = build_smoke_batch(dev_df)
    smoke_in = os.path.abspath("_smoke_input.txt")
    smoke_out = os.path.abspath("_smoke_output.csv")
    predict_abs = os.path.abspath(PREDICT_SCRIPT)

    sample_df.to_csv(smoke_in, sep=" ", index=False, header=False)
    if os.path.exists(smoke_out):
        os.remove(smoke_out)

    cmd = [sys.executable, predict_abs, "--input", smoke_in, "--output", smoke_out]
    try:
        res = subprocess.run(
            cmd,
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            timeout=INFERENCE_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"submission/predict.py timed out after {INFERENCE_TIMEOUT_SEC}s on the {SMOKE_NUM_UNITS}-unit sample batch. "
            f"Ensure submission/predict.py loads pre-trained artifacts and does not retrain during inference."
        )

    if res.returncode != 0:
        details = []
        if res.stderr and res.stderr.strip():
            details.append(f"STDERR:\n{res.stderr.strip()}")
        if res.stdout and res.stdout.strip():
            details.append(f"STDOUT:\n{res.stdout.strip()}")
        detail_text = "\n".join(details) if details else "(no output captured)"
        raise RuntimeError(
            f"submission/predict.py exited with code {res.returncode}.\n{detail_text}\n"
            f"Note: submission/predict.py is executed from outside the workspace directory to mirror offline evaluation; "
            f"load saved model artifacts relative to os.path.dirname(os.path.abspath(__file__))."
        )

    if not os.path.exists(smoke_out):
        raise FileNotFoundError(f"submission/predict.py exited 0 but did not write '{smoke_out}'.")

    out = pd.read_csv(smoke_out)
    if list(out.columns) != ["unit_id", "predicted_rul"]:
        raise ValueError(f"Bad output columns: {list(out.columns)} (expected ['unit_id', 'predicted_rul']).")

    out_units = validate_integer_series(out["unit_id"], "unit_id", "_smoke_output.csv")
    expected_units = truth_df["unit_id"].to_numpy(dtype=int)
    if not np.array_equal(out_units, expected_units):
        raise ValueError(
            f"Expected {len(expected_units)} sorted unit_ids matching input, got mismatch."
        )

    pred_series = pd.to_numeric(out["predicted_rul"], errors="coerce")
    preds = pred_series.to_numpy(dtype=float)
    if pred_series.isna().any() or not np.isfinite(preds).all():
        raise ValueError("Found NaN, non-numeric, or infinite predictions in _smoke_output.csv!")
    if np.min(preds) < -1e-6 or np.max(preds) > 125.001:
        raise ValueError("Predictions fall outside valid [0, 125] capped RUL range!")

    y_true = truth_df["true_rul"].to_numpy(dtype=float)
    pred_std = float(np.std(preds))
    true_std = float(np.std(y_true))
    smoke_rmse = compute_rmse(y_true, preds)
    max_allowed_rmse = max(SMOKE_SKEW_MULTIPLIER * sel_metrics["rmse"], sel_metrics["rmse"] + 8.0)

    if pred_std <= MIN_PRED_STD:
        raise ValueError(
            "Sanity check FAILED: predictions on sample inputs are nearly constant. "
            "Audit your inference feature pipeline and model artifact."
        )
    if smoke_rmse >= true_std:
        raise ValueError(
            "Sanity check FAILED: predictions on sample inputs did not beat a trivial mean baseline (R^2 <= 0). "
            "Audit your feature pipeline for data leakage or train-inference mismatch."
        )
    if smoke_rmse > max_allowed_rmse:
        raise ValueError(
            "Sanity check FAILED: inference error on sample inputs is severely inconsistent with your "
            "logged validation RMSE. Audit submission/predict.py for train-inference feature skew or wrong saved artifacts."
        )

    print(
        "Sanity check PASSED. Note: this check uses development data and only rules out broken pipelines -- "
        "it cannot detect overfitting. Judge true model quality strictly by your held-out unit validation scores."
    )
    print("CHECK PASSED: submission/predict.py and experiments/experiments.json passed all checks.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Domain-agnostic verification harness and experiment recorder. "
            "Run commands sequentially (do not batch order-dependent calls in parallel)."
        )
    )
    parser.add_argument("--record", action="store_true", help="Record and verify a candidate model's validation predictions.")
    parser.add_argument("--name", type=str, help="Unique candidate name (used with --record).")
    parser.add_argument("--family", type=str, help="Model family label (used with --record).")
    parser.add_argument("--oof", type=str, help="Path to validation predictions CSV outside submission/ with columns unit_id,y_true,y_pred (plus cycle if multi-row per unit).")
    parser.add_argument("--select", type=str, help="Declare the logged candidate packaged into submission/.")
    parser.add_argument("--reset-log", action="store_true", help="Clear logged OOF files in experiments/ to start on a fresh validation split.")
    args = parser.parse_args()

    try:
        if args.reset_log:
            handle_reset()
        elif args.record and args.select:
            raise ValueError("Run `--record` and `--select` as separate commands.")
        elif args.record:
            if not (args.name and args.family and args.oof):
                raise ValueError("--record requires --name, --family, and --oof.")
            handle_record(args)
        elif args.select:
            handle_select(args.select)
        else:
            handle_final_check()
    except Exception as exc:
        print(f"CHECK FAILED: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()