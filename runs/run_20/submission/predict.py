import os
import argparse
import pickle
import pandas as pd
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="PHM RUL Predictor")
    parser.add_argument("--input", required=True, help="Path to input test data txt file")
    parser.add_argument("--output", required=True, help="Path to output predictions CSV file")
    args = parser.parse_args()

    # Load input data
    df = pd.read_csv(args.input, sep=r"\s+", header=None)

    # For each unit, take the last recorded row (cycle)
    # The columns are: unit_id (0), cycle (1), op_setting_1..3 (2..4), sensor_1..21 (5..25)
    last_rows = df.groupby(0, as_index=False).last()

    # Extract features corresponding to training features: [1, 2, 3, 4] + list(range(5, 26))
    feature_cols = [1, 2, 3, 4] + list(range(5, 26))
    X_test = last_rows[feature_cols]

    # Load model
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Predict RUL and clip to [0, 125]
    preds = model.predict(X_test)
    preds = np.clip(preds, 0.0, 125.0)

    # Format output CSV: unit_id, predicted_rul
    output_df = pd.DataFrame({
        "unit_id": last_rows[0].astype(int),
        "predicted_rul": preds
    })

    # Ensure sorted by unit_id ascending
    output_df = output_df.sort_values("unit_id").reset_index(drop=True)

    # Save output CSV
    output_df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
