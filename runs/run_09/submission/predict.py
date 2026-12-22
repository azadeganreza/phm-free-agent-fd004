import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb

def compute_features(df):
    sensor_cols = list(range(5, 26))
    op_cols = [2, 3, 4]
    feature_cols = op_cols + sensor_cols

    dfs = []
    for uid, group in df.groupby(0):
        g = group.copy()
        g['cycle'] = g[1]
        g['cum_cycle'] = np.arange(len(g)) + 1
        
        feat_dict = {}
        for c in feature_cols:
            feat_dict[c] = g[c]
        feat_dict['cycle'] = g['cycle']
        feat_dict['cum_cycle'] = g['cum_cycle']
        
        for col in sensor_cols:
            s = g[col]
            feat_dict[f'{col}_mean5'] = s.rolling(5, min_periods=1).mean()
            feat_dict[f'{col}_std5'] = s.rolling(5, min_periods=1).std().fillna(0)
            feat_dict[f'{col}_mean20'] = s.rolling(20, min_periods=1).mean()
            feat_dict[f'{col}_std20'] = s.rolling(20, min_periods=1).std().fillna(0)
            feat_dict[f'{col}_ewma10'] = s.ewm(span=10, min_periods=1).mean()
            feat_dict[f'{col}_diff_init'] = s - s.iloc[0]
            feat_dict[f'{col}_diff1'] = s.diff().fillna(0)
            
        g_feat = pd.DataFrame(feat_dict, index=g.index)
        g_feat[0] = g[0]
        dfs.append(g_feat)
    return pd.concat(dfs, ignore_index=True)

def train_model():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'dev_units.txt')
    if not os.path.exists(data_path):
        data_path = 'data/dev_units.txt'
    
    df = pd.read_csv(data_path, sep=r'\s+', header=None)
    max_cycles = df.groupby(0)[1].max()
    df['max_cycle'] = df[0].map(max_cycles)
    df['target'] = np.minimum(125, df['max_cycle'] - df[1])
    
    df_feat = compute_features(df)
    df_feat['max_cycle'] = df['max_cycle']
    df_feat['target'] = df['target']
    
    all_feats = [c for c in df_feat.columns if c not in [0, 'max_cycle', 'target']]
    
    X = df_feat[all_feats]
    y = df_feat['target']
    
    model = lgb.LGBMRegressor(n_estimators=350, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1)
    model.fit(X, y)
    
    model_path = os.path.join(os.path.dirname(__file__), 'lgb_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({'model': model, 'features': all_feats}, f)
    print("Model trained and saved successfully.")

def predict(input_path, output_path):
    model_path = os.path.join(os.path.dirname(__file__), 'lgb_model.pkl')
    if not os.path.exists(model_path):
        train_model()
        
    with open(model_path, 'rb') as f:
        artifact = pickle.load(f)
    model = artifact['model']
    features = artifact['features']
    
    df = pd.read_csv(input_path, sep=r'\s+', header=None)
    df_feat = compute_features(df)
    
    last_df = df_feat.groupby(0).last().reset_index()
    X_test = last_df[features]
    
    preds = model.predict(X_test)
    preds = np.clip(preds, 0, 125)
    
    out_df = pd.DataFrame({
        'unit_id': last_df[0].astype(int),
        'predicted_rul': preds
    })
    out_df = out_df.sort_values('unit_id').reset_index(drop=True)
    out_df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    predict(args.input, args.output)
