#!/usr/bin/env python
import argparse
import os
import pandas as pd
import numpy as np
import joblib

def main():
    parser = argparse.ArgumentParser(description="Predict Remaining Useful Life (RUL)")
    parser.add_argument("--input", required=True, help="Path to input test units txt file")
    parser.add_argument("--output", required=True, help="Path to output predictions CSV file")
    args = parser.parse_args()

    # Load test data
    df = pd.read_csv(args.input, sep=r"\s+", header=None)
    
    # Column mapping
    # Col 0: unit_id, Col 1: cycle, Col 2-4: op_settings, Col 5-25: sensors 1 to 21
    sensor_cols = list(range(5, 26))

    dfs = []
    for uid, group in df.groupby(0):
        g = group.copy().sort_values(1)
        d = {}
        d["unit_id"] = uid
        d["cycle"] = g[1].values
        
        o1, o2, o3 = g[2].values, g[3].values, g[4].values
        def get_cond(o1, o2):
            if abs(o1 - 42) < 1 and abs(o2 - 0.84) < 0.05: return 0
            elif abs(o1 - 0) < 1 and abs(o2 - 0) < 0.05: return 1
            elif abs(o1 - 10) < 1 and abs(o2 - 0.25) < 0.05: return 2
            elif abs(o1 - 35) < 1 and abs(o2 - 0.84) < 0.05: return 3
            elif abs(o1 - 25) < 1 and abs(o2 - 0.62) < 0.05: return 4
            else: return 5
        d["cond"] = [get_cond(a, b) for a, b in zip(o1, o2)]
        
        sub_df = pd.DataFrame(d)
        
        feat_dict = {}
        for s in sensor_cols:
            s_vals = g[s].values
            feat_dict[f"s_{s}"] = s_vals
            s_ser = pd.Series(s_vals)
            feat_dict[f"s_{s}_roll10"] = s_ser.rolling(10, min_periods=1).mean().values
            feat_dict[f"s_{s}_roll20"] = s_ser.rolling(20, min_periods=1).mean().values
            feat_dict[f"s_{s}_std10"] = s_ser.rolling(10, min_periods=1).std().fillna(0).values
            feat_dict[f"s_{s}_diff_start"] = s_vals - s_vals[0]
            
        feat_df = pd.DataFrame(feat_dict)
        sub_df = pd.concat([sub_df, feat_df], axis=1)
        dfs.append(sub_df)

    df_feat = pd.concat(dfs, axis=0, ignore_index=True)
    
    # Keep only the last observed cycle for each unit_id
    last_cycles = df_feat.groupby("unit_id").tail(1).copy()
    
    # Load model and feature columns
    model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
    feat_path = os.path.join(os.path.dirname(__file__), "feat_cols.joblib")
    
    model = joblib.load(model_path)
    feat_cols = joblib.load(feat_path)
    
    X_test = last_cycles[feat_cols]
    preds = model.predict(X_test)
    
    # Clip predictions to valid [0, 125] range
    preds = np.clip(preds, 0, 125)
    
    out_df = pd.DataFrame({
        "unit_id": last_cycles["unit_id"].values,
        "predicted_rul": preds
    })
    
    # Sort by unit_id ascending
    out_df = out_df.sort_values("unit_id").reset_index(drop=True)
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out_df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
