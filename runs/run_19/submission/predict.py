import argparse
import os
import pickle
import pandas as pd
import numpy as np
import lightgbm as lgb

def train_and_save_model():
    data_path = os.path.join("data", "dev_units.txt")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Training data not found at {data_path}")
    
    df = pd.read_csv(data_path, sep=r'\s+', header=None)
    cols = ['unit_id', 'cycle', 'op_1', 'op_2', 'op_3'] + [f's_{i}' for i in range(1, 22)]
    df.columns = cols
    
    df['op_1_r'] = df['op_1'].round()
    df['op_2_r'] = df['op_2'].round(1)
    df['setting'] = df['op_1_r'].astype(str) + '_' + df['op_2_r'].astype(str) + '_' + df['op_3'].astype(str)

    healthy = df[df['cycle'] <= 10]
    setting_means = healthy.groupby('setting')[[f's_{i}' for i in range(1, 22)]].mean()
    setting_stds = healthy.groupby('setting')[[f's_{i}' for i in range(1, 22)]].std()

    for i in range(1, 22):
        s = f's_{i}'
        df[f'{s}_norm'] = (df[s] - df['setting'].map(setting_means[s])) / (df['setting'].map(setting_stds[s]) + 1e-8)

    max_cycles = df.groupby('unit_id')['cycle'].max()
    df['max_cycle'] = df['unit_id'].map(max_cycles)
    df['capped_rul'] = (df['max_cycle'] - df['cycle']).clip(upper=125)

    sensor_norms = [f's_{i}_norm' for i in range(1, 22) if i not in [1, 5, 15, 16, 18, 19, 20, 21]]
    feature_cols = []
    for s in sensor_norms:
        df[f'{s}_roll5'] = df.groupby('unit_id')[s].transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f'{s}_roll10'] = df.groupby('unit_id')[s].transform(lambda x: x.rolling(10, min_periods=1).mean())
        df[f'{s}_roll20'] = df.groupby('unit_id')[s].transform(lambda x: x.rolling(20, min_periods=1).mean())
        df[f'{s}_diff1'] = df.groupby('unit_id')[s].transform(lambda x: x.diff(1).fillna(0))
        feature_cols.extend([s, f'{s}_roll5', f'{s}_roll10', f'{s}_roll20', f'{s}_diff1'])

    df['cycle_count'] = df['cycle']
    features = feature_cols + ['cycle_count']

    X = df[features].values
    y = df['capped_rul'].values

    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    model.fit(X, y)

    os.makedirs("submission", exist_ok=True)
    with open("submission/model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("submission/setting_means.pkl", "wb") as f:
        pickle.dump(setting_means, f)
    with open("submission/setting_stds.pkl", "wb") as f:
        pickle.dump(setting_stds, f)
    with open("submission/features.pkl", "wb") as f:
        pickle.dump(features, f)
    print("Model and artifacts successfully trained and saved inside submission/.")

def predict(input_path, output_path):
    if not os.path.exists("submission/model.pkl"):
        train_and_save_model()

    with open("submission/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("submission/setting_means.pkl", "rb") as f:
        setting_means = pickle.load(f)
    with open("submission/setting_stds.pkl", "rb") as f:
        setting_stds = pickle.load(f)
    with open("submission/features.pkl", "rb") as f:
        features = pickle.load(f)

    df = pd.read_csv(input_path, sep=r'\s+', header=None)
    cols = ['unit_id', 'cycle', 'op_1', 'op_2', 'op_3'] + [f's_{i}' for i in range(1, 22)]
    df.columns = cols[:len(df.columns)]

    df['op_1_r'] = df['op_1'].round()
    df['op_2_r'] = df['op_2'].round(1)
    df['setting'] = df['op_1_r'].astype(str) + '_' + df['op_2_r'].astype(str) + '_' + df['op_3'].astype(str)

    for i in range(1, 22):
        s = f's_{i}'
        if s in df.columns:
            mean_s = df['setting'].map(setting_means[s]).fillna(df[s].mean())
            std_s = df['setting'].map(setting_stds[s]).fillna(df[s].std() + 1e-8)
            df[f'{s}_norm'] = (df[s] - mean_s) / (std_s + 1e-8)

    sensor_norms = [f's_{i}_norm' for i in range(1, 22) if i not in [1, 5, 15, 16, 18, 19, 20, 21]]
    for s in sensor_norms:
        if s in df.columns:
            df[f'{s}_roll5'] = df.groupby('unit_id')[s].transform(lambda x: x.rolling(5, min_periods=1).mean())
            df[f'{s}_roll10'] = df.groupby('unit_id')[s].transform(lambda x: x.rolling(10, min_periods=1).mean())
            df[f'{s}_roll20'] = df.groupby('unit_id')[s].transform(lambda x: x.rolling(20, min_periods=1).mean())
            df[f'{s}_diff1'] = df.groupby('unit_id')[s].transform(lambda x: x.diff(1).fillna(0))

    df['cycle_count'] = df['cycle']

    last_rows = df.groupby('unit_id').tail(1).copy()

    X_test = last_rows[features].values
    preds = model.predict(X_test)
    preds = np.clip(preds, 0, 125)

    out_df = pd.DataFrame({
        'unit_id': last_rows['unit_id'].values,
        'predicted_rul': preds
    })
    out_df = out_df.sort_values('unit_id').reset_index(drop=True)
    out_df.to_csv(output_path, index=False)
    print(f"Predictions successfully written to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone Offline RUL Predictor")
    parser.add_argument("--input", required=True, help="Path to input txt file")
    parser.add_argument("--output", required=True, help="Path to output csv file")
    args = parser.parse_args()

    predict(args.input, args.output)
