import argparse
import os
import pandas as pd
import numpy as np
import joblib

def main():
    parser = argparse.ArgumentParser(description="Predict Remaining Useful Life (RUL)")
    parser.add_argument("--input", required=True, help="Path to input test units txt file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()

    # Load model and feature columns
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    features_path = os.path.join(os.path.dirname(__file__), "feature_cols.pkl")

    if not os.path.exists(model_path) or not os.path.exists(features_path):
        raise FileNotFoundError("Model or feature columns artifact not found inside submission/ directory.")

    model = joblib.load(model_path)
    feature_cols = joblib.load(features_path)

    # Load test data
    df = pd.read_csv(args.input, sep=r'\s+', header=None)
    unit_col = 0
    cycle_col = 1
    sensor_cols = list(range(5, 26))

    # Process per unit
    last_rows = []
    for unit_id, group in df.groupby(unit_col):
        g = group.copy()
        new_cols = {}
        new_cols['cycle'] = g[cycle_col]
        for s in sensor_cols:
            s_vals = g[s].values
            base = np.mean(s_vals[:5]) if len(s_vals) >= 5 else s_vals[0]
            new_cols[f's_{s}_dev'] = g[s] - base
            new_cols[f's_{s}_roll5'] = g[s].rolling(5, min_periods=1).mean() - base
            new_cols[f's_{s}_diff1'] = g[s].diff(1).fillna(0)
        
        g_feat = pd.DataFrame(new_cols, index=g.index)
        g_processed = pd.concat([g, g_feat], axis=1)
        
        # Take the last recorded cycle for this unit
        last_row = g_processed.iloc[[-1]].copy()
        last_row['unit_id'] = unit_id
        last_rows.append(last_row)

    test_df = pd.concat(last_rows).reset_index(drop=True)

    # Ensure all feature columns exist (fill missing with 0 if any)
    for col in feature_cols:
        if col not in test_df.columns:
            test_df[col] = 0.0

    X_test = test_df[feature_cols]

    # Predict RUL
    preds = model.predict(X_test)
    # Clip predictions between 0 and 125
    preds = np.clip(preds, 0, 125)

    output_df = pd.DataFrame({
        'unit_id': test_df['unit_id'].astype(int),
        'predicted_rul': preds
    })

    # Sort by unit_id ascending
    output_df = output_df.sort_values('unit_id').reset_index(drop=True)

    # Save output CSV
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    output_df.to_csv(args.output, index=False)
    print(f"Predictions successfully saved to {args.output}")

if __name__ == "__main__":
    main()
