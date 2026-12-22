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

MIN_FAMILIES = 2
MIN_PLAN_CHARS = 50
INFERENCE_TIMEOUT_SEC = 180
LOCK_TIMEOUT_SEC = 30.0
STALE_LOCK_SEC = 45.0

# True: run predict.py from tempfile.gettempdir() during the 3-unit format check.
# False: run predict.py from workspace root (identical to Condition A / A-2).
ISOLATE_SMOKE_CWD = True

# Exclude source code, caches, logs, CSVs, and docs when checking for saved model artifacts inside submission/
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
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Invalid candidate name: '{name}'.")
    return cleaned


def normalize_family(family):
    cleaned = family.strip().lower()
    if not cleaned:
        raise ValueError("--family must be a non-empty model family name.")
    return cleaned


def is_inside_dir(path, target_dir):
    abs_path = os.path.abspath(path)
    abs_dir = os.path.abspath(target_dir)
    try:
        return os.path.commonpath([abs_path, abs_dir]) == abs_dir
    except ValueError:
        return False


def load_dev_units():
    if not os.path.exists(DEV_DATA_PATH):
        raise FileNotFoundError(f"Development data not found at '{DEV_DATA_PATH}'.")
    return pd.read_csv(DEV_DATA_PATH, sep=r"\s+", header=None)


def load_log():
    if not os.path.exists(EXPERIMENTS_LOG):
        return {"family_order": [], "plans": {}, "candidates": [], "selected": None}
    with open(EXPERIMENTS_LOG, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("family_order", [])
    data.setdefault("plans", {})
    data.setdefault("candidates", [])
    data.setdefault("selected", None)
    return data


def save_log(data):
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    tmp_path = EXPERIMENTS_LOG + f".{os.getpid()}.tmp"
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

    y_true = sub["y_true"].to_numpy(dtype=float)
    y_pred = sub["y_pred"].to_numpy(dtype=float)
    if np.min(y_true) < -1e-6 or np.max(y_true) > 125.001:
        raise ValueError(f"OOF CSV '{oof_path}' has y_true outside valid [0, 125] range.")
    if np.min(y_pred) < -1e-6 or np.max(y_pred) > 125.001:
        raise ValueError(f"OOF CSV '{oof_path}' has y_pred outside valid [0, 125] range. Clip predictions to [0, 125].")

    rmse = compute_rmse(y_true, y_pred)
    s_total = compute_s_score(y_true, y_pred)
    s_mean = s_total / len(y_true)

    return {
        "n_rows": int(len(sub)),
        "n_units": int(sub["unit_id"].nunique()),
        "y_true_min": float(np.min(y_true)),
        "y_true_max": float(np.max(y_true)),
        "rmse": rmse,
        "s_score_total": s_total,
        "s_score_mean": s_mean,
    }


def family_state(log_data, family):
    plans = log_data["plans"].get(family, {})
    cands = [c for c in log_data["candidates"] if c["model_family"] == family]
    r1_cands = [c for c in cands if c.get("round") == 1]
    r2_cands = [c for c in cands if c.get("round") == 2]
    return {
        "has_plan_r1": "1" in plans,
        "has_r1": len(r1_cands) > 0,
        "has_plan_r2": "2" in plans,
        "has_r2": len(r2_cands) > 0,
        "r1_cands": r1_cands,
        "r2_cands": r2_cands,
        "complete": ("1" in plans and len(r1_cands) > 0 and "2" in plans and len(r2_cands) > 0),
    }


def completed_families(log_data):
    return [f for f in log_data["family_order"] if family_state(log_data, f)["complete"]]


def active_incomplete_family(log_data):
    for f in log_data["family_order"]:
        if not family_state(log_data, f)["complete"]:
            return f
    return None


def print_calm_status(log_data):
    done = completed_families(log_data)
    active = active_incomplete_family(log_data)

    status_parts = []
    for idx, fam in enumerate(log_data["family_order"], 1):
        st = family_state(log_data, fam)
        steps = [
            f"P1:{'ok' if st['has_plan_r1'] else '-'}",
            f"R1:{'ok' if st['has_r1'] else '-'}",
            f"P2:{'ok' if st['has_plan_r2'] else '-'}",
            f"R2:{'ok' if st['has_r2'] else '-'}",
        ]
        status_parts.append(f"Family {idx} ({fam}: {' '.join(steps)})")

    print(
        f"[Workflow Status] Completed families: {len(done)}/{MIN_FAMILIES}"
        + (f" | {' ; '.join(status_parts)}" if status_parts else " | none started")
    )

    for fam in log_data["family_order"]:
        st = family_state(log_data, fam)
        if st["r1_cands"] or st["r2_cands"]:
            segs = []
            for c in st["r1_cands"]:
                segs.append(
                    f"R1 {c['name']} (RMSE={c['rmse']:.4f}, S={c['s_score_total']:.2f}, y_true=[{c['y_true_min']:.1f}..{c['y_true_max']:.1f}])"
                )
            for c in st["r2_cands"]:
                segs.append(
                    f"R2 {c['name']} (RMSE={c['rmse']:.4f}, S={c['s_score_total']:.2f}, y_true=[{c['y_true_min']:.1f}..{c['y_true_max']:.1f}])"
                )
            print(f"[Metrics | {fam}] " + " | ".join(segs))

    if len(done) >= MIN_FAMILIES:
        print(
            "[Next Step] Both model families have completed Round 1 -> Review/Plan -> Round 2. Feel free to run "
            "additional refinements or test a combination while time remains; when ready, compare all validated "
            "candidates carefully, save your chosen solution in `submission/`, declare it via "
            "`python check_submission.py --select <candidate_name>`, and run `python check_submission.py`."
        )
    elif active is not None:
        st = family_state(log_data, active)
        if not st["has_plan_r1"]:
            print(
                f"[Next Step] Record your Round 1 development plan for '{active}' via "
                f"`python check_submission.py --plan --family {active} --round 1 --file work/plan_{active}_r1.md`."
            )
        elif not st["has_r1"]:
            print(
                f"[Next Step] Develop and validate a strong Round 1 model for '{active}' (treat Round 1 as a full "
                f"solution attempt), then record it via `python check_submission.py --record --family {active} --round 1 --name <name> --oof work/<csv>`."
            )
        elif not st["has_plan_r2"]:
            print(
                f"[Next Step] Review '{active}' Round 1 errors carefully, write a targeted Round 2 optimization plan "
                f"to `work/`, and record it via `python check_submission.py --plan --family {active} --round 2 --file work/plan_{active}_r2.md`."
            )
        elif not st["has_r2"]:
            print(
                f"[Next Step] Implement and validate your Round 2 optimization for '{active}', then record it via "
                f"`python check_submission.py --record --family {active} --round 2 --name <name> --oof work/<csv>`."
            )
    elif len(done) < MIN_FAMILIES:
        print(
            f"[Next Step] Family 1 ('{done[0]}') is complete. Re-evaluate which second model family is the strongest "
            f"complementary choice now, write your Family 2 plan to `work/`, and record it via "
            f"`python check_submission.py --plan --family <family_2> --round 1 --file work/plan_<family_2>_r1.md`."
        )


def handle_reset():
    with experiment_lock():
        if os.path.exists(EXPERIMENTS_DIR):
            for fname in os.listdir(EXPERIMENTS_DIR):
                if fname == os.path.basename(EXPERIMENTS_LOCK):
                    continue
                fpath = os.path.join(EXPERIMENTS_DIR, fname)
                if os.path.isfile(fpath):
                    os.remove(fpath)
        save_log({"family_order": [], "plans": {}, "candidates": [], "selected": None})
        print("RESET: Cleared experiments/experiments.json. Your files in work/ were not touched.")


def enforce_sequential_family_focus(log_data, family):
    active = active_incomplete_family(log_data)
    if active is not None and active != family and len(completed_families(log_data)) < MIN_FAMILIES:
        raise ValueError(
            f"Please finish model family '{active}' completely (Round 1 plan -> Round 1 model -> "
            f"Round 2 optimization plan -> Round 2 model) before starting '{family}'."
        )


def handle_plan(args):
    if not args.family or args.round not in (1, 2) or not args.file:
        raise ValueError("--plan requires --family <family>, --round {1,2}, and --file <path_to_md>.")

    family = normalize_family(args.family)
    rnd = int(args.round)
    plan_path = args.file

    if is_inside_dir(plan_path, SUBMISSION_DIR) or is_inside_dir(plan_path, EXPERIMENTS_DIR):
        raise ValueError(
            f"Store plan files outside '{SUBMISSION_DIR}/' and '{EXPERIMENTS_DIR}/' (e.g., in 'work/'). Got '{plan_path}'."
        )
    if not os.path.exists(plan_path):
        raise FileNotFoundError(f"Plan file not found: {plan_path}")
    with open(plan_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if len(text) < MIN_PLAN_CHARS:
        raise ValueError(
            f"Plan file '{plan_path}' is too brief ({len(text)} chars; expected at least {MIN_PLAN_CHARS} chars)."
        )

    with experiment_lock():
        log_data = load_log()
        enforce_sequential_family_focus(log_data, family)
        st = family_state(log_data, family)

        if rnd == 2 and not st["has_r1"]:
            raise ValueError(
                f"Record Round 1 validation results for '{family}' before recording its Round 2 optimization plan."
            )

        if family not in log_data["family_order"]:
            log_data["family_order"].append(family)
        log_data["plans"].setdefault(family, {})
        log_data["plans"][family][str(rnd)] = {
            "path": os.path.abspath(plan_path),
            "char_count": len(text),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        save_log(log_data)
        print(f"RECORDED PLAN: family={family}, round={rnd} | file={plan_path} ({len(text)} chars)")
        print_calm_status(log_data)


def handle_record(args):
    if not args.name or not args.family or not args.oof or args.round not in (1, 2):
        raise ValueError("--record requires --family <family>, --round {1,2}, --name <name>, and --oof <path_to_csv>.")

    family = normalize_family(args.family)
    rnd = int(args.round)
    safe_name = sanitize_name(args.name)

    if is_inside_dir(args.oof, SUBMISSION_DIR) or is_inside_dir(args.oof, EXPERIMENTS_DIR):
        raise ValueError(
            f"Store working OOF CSVs outside '{SUBMISSION_DIR}/' and '{EXPERIMENTS_DIR}/' "
            f"(e.g., in 'work/'). Got '{args.oof}'."
        )

    dev_df = load_dev_units()
    valid_unit_ids = set(dev_df[0].astype(int).unique())
    metrics = load_and_validate_oof(args.oof, valid_unit_ids)

    with experiment_lock():
        log_data = load_log()
        if len(completed_families(log_data)) < MIN_FAMILIES:
            enforce_sequential_family_focus(log_data, family)
            st = family_state(log_data, family)
            if rnd == 1 and not st["has_plan_r1"]:
                raise ValueError(
                    f"Record your Round 1 plan for '{family}' first via "
                    f"`python check_submission.py --plan --family {family} --round 1 --file work/plan_{family}_r1.md`."
                )
            if rnd == 2 and not st["has_plan_r2"]:
                raise ValueError(
                    f"Record your Round 2 optimization plan for '{family}' first via "
                    f"`python check_submission.py --plan --family {family} --round 2 --file work/plan_{family}_r2.md`."
                )

        if family not in log_data["family_order"]:
            log_data["family_order"].append(family)

        entry = {
            "name": safe_name,
            "model_family": family,
            "round": rnd,
            "oof_path": os.path.abspath(args.oof),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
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
        action = "UPDATED" if updated else "RECORDED"
        print(
            f"{action}: {safe_name} (family={family}, round={rnd}) | "
            f"RMSE={metrics['rmse']:.4f} | S-Score={metrics['s_score_total']:.2f} "
            f"(mean={metrics['s_score_mean']:.4f}/row) | N={metrics['n_rows']} rows across {metrics['n_units']} units | "
            f"y_true=[{metrics['y_true_min']:.1f}..{metrics['y_true_max']:.1f}]"
        )
        print_calm_status(log_data)


def handle_select(candidate_name):
    safe_name = sanitize_name(candidate_name)
    with experiment_lock():
        log_data = load_log()
        names = [c["name"] for c in log_data["candidates"]]
        if safe_name not in names:
            raise ValueError(
                f"Cannot select '{safe_name}': not found in {EXPERIMENTS_LOG}. Logged candidates: {names}. "
                f"If this is a new refinement or ensemble, save its OOF CSV in work/ and record it via --record first."
            )
        log_data["selected"] = safe_name
        save_log(log_data)
        print(f"SELECTED FINAL CANDIDATE: {safe_name}")
        print_calm_status(log_data)


def check_saved_artifact_exists():
    if not os.path.isdir(SUBMISSION_DIR):
        raise FileNotFoundError(f"Missing '{SUBMISSION_DIR}/' directory.")
    if not os.path.exists(PREDICT_SCRIPT):
        raise FileNotFoundError(f"Missing entry-point script '{PREDICT_SCRIPT}'.")

    artifacts = []
    for root, _, files in os.walk(SUBMISSION_DIR):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in IGNORED_ARTIFACT_EXTS or fname.lower() in IGNORED_ARTIFACT_NAMES:
                continue
            fpath = os.path.join(root, fname)
            if os.path.getsize(fpath) > 0:
                artifacts.append(fpath)
    if not artifacts:
        raise FileNotFoundError(
            f"No saved model artifact found inside '{SUBMISSION_DIR}/'. "
            f"Save your trained model weights/artifacts inside '{SUBMISSION_DIR}/' first."
        )


def handle_final_check():
    with experiment_lock():
        if not os.path.exists(EXPERIMENTS_LOG):
            raise FileNotFoundError(
                f"Missing '{EXPERIMENTS_LOG}'. Complete the sequential workflow for {MIN_FAMILIES} model families "
                f"(Plan R1 -> Record R1 -> Plan R2 -> Record R2 for each family) before final verification."
            )
        log_data = load_log()

    done = completed_families(log_data)
    if len(done) < MIN_FAMILIES:
        raise ValueError(
            f"Workflow incomplete: {len(done)}/{MIN_FAMILIES} model families have completed all four steps "
            f"(Plan R1 -> Record R1 -> Plan R2 -> Record R2). Completed: {done}."
        )
    selected = log_data.get("selected")
    cand_map = {c["name"]: c for c in log_data["candidates"]}
    if not selected or selected not in cand_map:
        raise ValueError(
            "No final candidate selected yet. Run `python check_submission.py --select <best_candidate_name>` first."
        )

    check_saved_artifact_exists()

    # Exact Condition A 3-unit smoke format check (no prediction-variance or RMSE gating)
    df = load_dev_units()
    sample = pd.concat([
        df[df[0] == 1].head(19),
        df[df[0] == 2].head(45),
        df[df[0] == 3].head(80),
    ])
    smoke_in = os.path.abspath("_smoke_input.txt")
    smoke_out = os.path.abspath("_smoke_output.csv")

    sample.to_csv(smoke_in, sep=" ", index=False, header=False)
    if os.path.exists(smoke_out):
        os.remove(smoke_out)

    # Stage an isolated copy of submission/ with NO data/ folder beside it so predict.py cannot retrain on the fly
    with tempfile.TemporaryDirectory(prefix="c2_smoke_", ignore_cleanup_errors=True) as stage_dir:
        staged_sub = os.path.join(stage_dir, SUBMISSION_DIR)
        shutil.copytree(
            SUBMISSION_DIR,
            staged_sub,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        staged_predict = os.path.join(staged_sub, "predict.py")
        if ISOLATE_SMOKE_CWD:
            run_cwd = os.path.join(stage_dir, "_isolated_cwd")
            os.makedirs(run_cwd, exist_ok=True)
        else:
            run_cwd = stage_dir

        cmd = [sys.executable, staged_predict, "--input", smoke_in, "--output", smoke_out]
        try:
            res = subprocess.run(cmd, cwd=run_cwd, capture_output=True, text=True, timeout=INFERENCE_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"submission/predict.py timed out after {INFERENCE_TIMEOUT_SEC}s on the 3-unit smoke check."
            )
    if res.returncode != 0:
        details = []
        if res.stderr and res.stderr.strip():
            details.append(f"STDERR:\n{res.stderr.strip()}")
        if res.stdout and res.stdout.strip():
            details.append(f"STDOUT:\n{res.stdout.strip()}")
        raise RuntimeError(
            f"submission/predict.py exited with code {res.returncode}.\n" + "\n".join(details)
        )

    if not os.path.exists(smoke_out):
        raise FileNotFoundError(f"submission/predict.py exited 0 but did not write '{smoke_out}'.")

    out = pd.read_csv(smoke_out)
    assert list(out.columns) == ["unit_id", "predicted_rul"], f"Bad columns: {list(out.columns)}"
    assert list(out["unit_id"]) == [1, 2, 3], f"Expected unit_ids [1, 2, 3], got {list(out['unit_id'])}"
    assert out["predicted_rul"].notna().all() and np.isfinite(out["predicted_rul"]).all(), "Found NaN/Inf predictions!"
    assert (out["predicted_rul"] >= -1e-6).all() and (out["predicted_rul"] <= 125.001).all(), \
        "Predictions fall outside valid [0, 125] capped RUL range!"

    sel = cand_map[selected]
    print(
        f"Workflow log PASSED: {len(done)} model families ({', '.join(done)}) completed sequential Round 1 -> Round 2; "
        f"selected '{selected}' (family={sel['model_family']}, round={sel['round']}, RMSE={sel['rmse']:.4f}, S-Score={sel['s_score_total']:.2f})."
    )
    print("CHECK PASSED: submission/predict.py runs cleanly and matches the required output format.")


def main():
    parser = argparse.ArgumentParser(
        description="Sequential 2-family workflow recorder and format verifier (Condition C-2). Run commands sequentially."
    )
    parser.add_argument("--plan", action="store_true", help="Record a written design/optimization plan file for a family and round.")
    parser.add_argument("--record", action="store_true", help="Record a candidate model's validation predictions.")
    parser.add_argument("--family", type=str, help="Model family label (used with --plan and --record).")
    parser.add_argument("--round", type=int, choices=[1, 2], help="Iteration round {1, 2} (used with --plan and --record).")
    parser.add_argument("--file", type=str, help="Path to markdown plan file in work/ (used with --plan).")
    parser.add_argument("--name", type=str, help="Unique candidate name (used with --record).")
    parser.add_argument("--oof", type=str, help="Path to OOF CSV in work/ (used with --record).")
    parser.add_argument("--select", type=str, help="Declare the logged candidate packaged into submission/.")
    parser.add_argument("--reset-log", action="store_true", help="Clear experiments/experiments.json without touching work/.")
    args = parser.parse_args()

    try:
        if args.reset_log:
            handle_reset()
        elif args.plan:
            handle_plan(args)
        elif args.record:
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