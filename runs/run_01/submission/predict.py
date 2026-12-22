import argparse
import sys
import os
import pickle
import pandas as pd
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Turbine RUL Predictor")
    parser.add_argument("--input", required=True, help="Path to input test units text file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()

    # Load model artifact
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    if not os.path.exists(model_path):
        print(f"Error: Model artifact not found at {model_path}", file=sys.stderr)
        sys.exit(1)

    with open(model_path, "rb") as f:
        artifact = pickle.load(f)
    
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]

    # Read input data (space-separated, no header)
    try:
        df = pd.read_csv(args.input, sep=r"\s+", header=None)
    except Exception as e:
        print(f"Error reading input file: {e}", file=sys.stderr)
        sys.exit(1)

    if df.empty:
        print("Error: Input file is empty", file=sys.stderr)
        sys.exit(1)

    # Extract last recorded cycle for each unit_id (Col 0)
    # Group by unit_id and take the row with maximum cycle (Col 1)
    last_cycles = df.loc[df.groupby(0)[1].idxmax()].copy()
    
    # Sort by unit_id ascending
    last_cycles = last_cycles.sort_values(by=0).reset_index(drop=True)

    # Extract feature columns
    X_test = last_cycles[feature_cols]

    # Predict RUL
    preds = model.predict(X_test)

    # Clip predictions to valid [0, 125] range
    preds = np.clip(preds, 0.0, 125.0)

    # Prepare output dataframe
    output_df = pd.DataFrame({
        "unit_id": last_cycles[0].astype(int),
        "predicted_rul": preds
    })

    # Save to output CSV
    output_df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
