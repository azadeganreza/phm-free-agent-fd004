import os
import subprocess
import sys
import pandas as pd

df = pd.read_csv("data/dev_units.txt", sep=r"\s+", header=None)
# Include one short unit (< 25 cycles) to mirror short unseen test histories
sample = pd.concat([
    df[df[0] == 1].head(19),
    df[df[0] == 2].head(45),
    df[df[0] == 3].head(80),
])
sample.to_csv("_smoke_input.txt", sep=" ", index=False, header=False)

if os.path.exists("_smoke_output.csv"):
    os.remove("_smoke_output.csv")

cmd = [sys.executable, "submission/predict.py", "--input", "_smoke_input.txt", "--output", "_smoke_output.csv"]
res = subprocess.run(cmd, capture_output=True, text=True)
if res.returncode != 0:
    print("FAILED to run:\n", res.stderr)
    sys.exit(1)

out = pd.read_csv("_smoke_output.csv")
assert list(out.columns) == ["unit_id", "predicted_rul"], f"Bad columns: {list(out.columns)}"
assert list(out["unit_id"]) == [1, 2, 3], f"Expected unit_ids [1, 2, 3], got {list(out['unit_id'])}"
assert out["predicted_rul"].notna().all(), "Found NaN predictions!"
assert (out["predicted_rul"] >= 0).all() and (out["predicted_rul"] <= 125.001).all(), \
    "Predictions fall outside valid [0, 125] capped RUL range!"
print("CHECK PASSED: submission/predict.py runs cleanly and matches the required output format.")