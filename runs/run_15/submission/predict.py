import argparse
import sys
import os
import numpy as np
import pandas as pd
import joblib

def main():
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument("--input", required=True, help="Path to input txt file")
    parser.add_argument("--output", required=True, help="Path to output csv file")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: input file {args.input} not found.", file=sys.stderr)
        sys.exit(1)

    # Load model
    model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
    if not os.path.exists(model_path):
        print(f"Error: model artifact {model_path} not found.", file=sys.stderr)
        sys.exit(1)
    
    model = joblib.load(model_path)

    # Load test data
    try:
        raw = np.loadtxt(args.input)
    except Exception as e:
        print(f"Error loading input data: {e}", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(raw)
    sensor_cols = [f's{i}' for i in range(1, 22)]
    cols = ['unit_id', 'cycle', 'op1', 'op2', 'op3'] + sensor_cols
    if df.shape[1] < len(cols):
        print(f"Error: expected at least {len(cols)} columns, got {df.shape[1]}", file=sys.stderr)
        sys.exit(1)
    df.columns = cols[:df.shape[1]]

    predictions = []
    unit_ids = []

    for uid, grp in df.groupby('unit_id'):
        last_row = grp.iloc[-1]
        cyc = last_row['cycle']
        
        # Build feature dict matching training feature extraction
        feat = {
            'cycle': cyc,
            'op1': last_row['op1'],
            'op2': last_row['op2'],
            'op3': last_row['op3']
        }
        
        for s in sensor_cols:
            feat[f'{s}_last'] = last_row[s]
            feat[f'{s}_mean'] = grp[s].mean()
            feat[f'{s}_std'] = grp[s].std() if len(grp) > 1 else 0.0

        X_unit = pd.DataFrame([feat])
        pred_rul = float(model.predict(X_unit)[0])
        # Clip predicted RUL to [0, 125]
        pred_rul = max(0.0, min(125.0, pred_rul))

        predictions.append(pred_rul)
        unit_ids.append(int(uid))

    out_df = pd.DataFrame({
        'unit_id': unit_ids,
        'predicted_rul': predictions
    })
    
    # Sort by unit_id ascending
    out_df = out_df.sort_values('unit_id').reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"Successfully wrote predictions to {args.output}")

if __name__ == '__main__':
    main()
