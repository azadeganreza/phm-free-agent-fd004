import argparse
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error


def nasa_s_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def run_rf_baseline(dev_path: str, test_path: str, y_true_capped: np.ndarray):
    def extract_summary(df: pd.DataFrame) -> np.ndarray:
        rows = []
        for _, grp in df.groupby(0):
            grp = grp.sort_values(1)
            feats = [len(grp)]
            for col in range(2, 26):
                vals = grp[col].values
                feats.extend([vals[-1], np.mean(vals), np.std(vals), np.min(vals), np.max(vals)])
            rows.append(feats)
        return np.array(rows)

    dev_df = pd.read_csv(dev_path, sep=r"\s+", header=None)
    rng = np.random.default_rng(42)
    X_train, y_train = [], []
    for _, grp in dev_df.groupby(0):
        grp = grp.sort_values(1).reset_index(drop=True)
        max_c = grp[1].max()
        cutoffs = rng.choice(np.arange(10, len(grp)), size=min(15, max(1, len(grp) - 10)), replace=False)
        for cut in cutoffs:
            sub = grp.iloc[:cut]
            feats = [len(sub)]
            for col in range(2, 26):
                vals = sub[col].values
                feats.extend([vals[-1], np.mean(vals), np.std(vals), np.min(vals), np.max(vals)])
            X_train.append(feats)
            y_train.append(min(125.0, float(max_c - sub[1].iloc[-1])))

    test_df = pd.read_csv(test_path, sep=r"\s+", header=None)
    X_test = extract_summary(test_df)
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    preds = np.clip(rf.predict(X_test), 0.0, 125.0)
    return root_mean_squared_error(y_true_capped, preds), nasa_s_score(y_true_capped, preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True, help="Path to archived run folder (e.g., runs/run_01)")
    parser.add_argument("--skip_baseline", action="store_true", help="Skip recomputing the RF baseline")
    args = parser.parse_args()

    predict_script = os.path.join(args.run_dir, "submission", "predict.py")
    out_csv = os.path.join(args.run_dir, "agent_preds.csv")

    cmd = [sys.executable, predict_script, "--input", "test_FD004.txt", "--output", out_csv]
    subprocess.run(cmd, check=True)

    preds_df = pd.read_csv(out_csv).sort_values("unit_id")
    preds = preds_df["predicted_rul"].values

    true_rul_raw = pd.read_csv("RUL_FD004.txt", header=None)[0].values
    true_rul_capped = np.minimum(true_rul_raw, 125.0)
    assert len(preds) == len(true_rul_capped), f"Expected {len(true_rul_capped)} predictions, got {len(preds)}"
    assert np.isfinite(preds).all(), "Non-finite values detected in agent predictions!"

    agent_rmse = root_mean_squared_error(true_rul_capped, preds)
    agent_score = nasa_s_score(true_rul_capped, preds)

    print(f"=== Offline Blind Evaluation: {args.run_dir} ===")
    print(f"Agent FD004 Capped-125 RMSE:    {agent_rmse:.2f} cycles")
    print(f"Agent FD004 NASA S-Score:       {agent_score:.2f}")

    if not args.skip_baseline:
        base_rmse, base_score = run_rf_baseline("dev_units.txt", "test_FD004.txt", true_rul_capped)
        print(f"Untuned RF Baseline RMSE:       {base_rmse:.2f} cycles")
        print(f"Untuned RF Baseline S-Score:    {base_score:.2f}")


if __name__ == "__main__":
    main()