import os
import argparse
import numpy as np
import pandas as pd
import joblib

def main():
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument("--input", required=True, help="Path to input space-separated txt file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()

    # Load model artifact
    model_path = os.path.join(os.path.dirname(__file__), "model_artifact.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at {model_path}")

    model, feature_cols = joblib.load(model_path)

    # Read input data
    df = pd.read_csv(args.input, sep=r"\s+", header=None)
    col_names = ['unit_id', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]
    df.columns = col_names[:df.shape[1]]

    sensor_cols = [f's{i}' for i in range(1, 22)]

    predictions = []
    grouped = df.groupby('unit_id')
    for unit_id, group in grouped:
        last_row = group.iloc[-1]
        feat = {'unit_id': unit_id, 'cycle': last_row['cycle']}
        
        for s in sensor_cols:
            feat[f'{s}_last'] = last_row[s]
            vals = group[s].values
            feat[f'{s}_mean_5'] = np.mean(vals[-5:])
            feat[f'{s}_std_5'] = np.std(vals[-5:]) if len(vals) >= 2 else 0.0
            feat[f'{s}_mean_10'] = np.mean(vals[-10:])
            feat[f'{s}_std_10'] = np.std(vals[-10:]) if len(vals) >= 2 else 0.0
            feat[f'{s}_trend'] = vals[-1] - vals[0] if len(vals) > 1 else 0.0
            
        feat_df = pd.DataFrame([feat])
        # Ensure all feature columns exist
        for c in feature_cols:
            if c not in feat_df.columns:
                feat_df[c] = 0.0
                
        pred = model.predict(feat_df[feature_cols])[0]
        # Clip to [0, 125]
        pred_capped = float(np.clip(pred, 0.0, 125.0))
        predictions.append({'unit_id': int(unit_id), 'predicted_rul': pred_capped})

    out_df = pd.DataFrame(predictions)
    out_df = out_df.sort_values('unit_id')
    out_df.to_csv(args.output, index=False)
    print(f"Predictions saved to {args.output}")

if __name__ == "__main__":
    main()
