import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb

def extract_features(df):
    df = df.copy()
    col_names = ['unit_id', 'cycle'] + [f'op_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]
    df.columns = col_names[:df.shape[1]]
    
    feature_dfs = []
    for unit_id, group in df.groupby('unit_id'):
        g = group.copy()
        g['cycle_norm'] = g['cycle'] / g['cycle'].max()
        sensor_cols = [f'sensor_{i}' for i in range(1, 22) if f'sensor_{i}' in g.columns]
        
        for col in sensor_cols:
            g[f'{col}_cummean'] = g[col].expanding().mean()
            g[f'{col}_cumstd'] = g[col].expanding().std().fillna(0)
            g[f'{col}_roll5_mean'] = g[col].rolling(window=5, min_periods=1).mean()
            g[f'{col}_roll5_std'] = g[col].rolling(window=5, min_periods=1).std().fillna(0)
            g[f'{col}_roll15_mean'] = g[col].rolling(window=15, min_periods=1).mean()
            g[f'{col}_roll15_std'] = g[col].rolling(window=15, min_periods=1).std().fillna(0)
            g[f'{col}_diff_init'] = g[col] - g[col].iloc[0]
            g[f'{col}_diff_roll15'] = g[col] - g[f'{col}_roll15_mean']

        feature_dfs.append(g)
        
    res_df = pd.concat(feature_dfs, ignore_index=True)
    return res_df

def train_model():
    print("Loading training data...")
    train_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'dev_units.txt')
    if not os.path.exists(train_path):
        train_path = 'data/dev_units.txt'
        
    df = pd.read_csv(train_path, sep=r'\s+', header=None)
    df.columns = ['unit_id', 'cycle'] + [f'op_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]
    
    df['max_cycle'] = df.groupby('unit_id')['cycle'].transform('max')
    df['rul'] = np.minimum(125.0, df['max_cycle'] - df['cycle'])
    
    print("Extracting features...")
    feat_df = extract_features(df.drop(columns=['max_cycle', 'rul']))
    feat_df['rul'] = df['rul']
    feat_df['unit_id'] = df['unit_id']
    feat_df['cycle'] = df['cycle']
    
    drop_cols = ['unit_id', 'cycle', 'rul']
    feature_cols = [c for c in feat_df.columns if c not in drop_cols]
    
    print(f"Training LightGBM model on {len(feature_cols)} features across {feat_df['unit_id'].nunique()} units...")
    
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    groups = feat_df['unit_id']
    
    models = []
    rmse_scores = []
    
    X = feat_df[feature_cols]
    y = feat_df['rul']
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        
        model = lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=31,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        
        preds = model.predict(X_val)
        rmse = np.sqrt(np.mean((preds - y_val) ** 2))
        rmse_scores.append(rmse)
        models.append(model)
        print(f"Fold {fold+1} RMSE: {rmse:.4f}")
        
    print(f"Mean CV RMSE: {np.mean(rmse_scores):.4f}")
    
    print("Training final model on full dataset...")
    best_iters = [m.best_iteration_ for m in models if hasattr(m, 'best_iteration_') and m.best_iteration_ is not None]
    avg_best_iter = int(np.mean(best_iters)) if best_iters else 300
    print(f"Using average best iteration: {avg_best_iter}")
    
    final_model = lgb.LGBMRegressor(
        n_estimators=avg_best_iter,
        learning_rate=0.03,
        num_leaves=31,
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(X, y)
    
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({'model': final_model, 'feature_cols': feature_cols}, f)
    print(f"Model saved successfully to {model_path}")

def predict(input_path, output_path):
    print(f"Loading input from {input_path}...")
    df = pd.read_csv(input_path, sep=r'[\s,]+', header=None, engine='python')
    
    col_names = ['unit_id', 'cycle'] + [f'op_{i}' for i in range(1, 4)] + [f'sensor_{i}' for i in range(1, 22)]
    df.columns = col_names[:df.shape[1]]
    
    print("Extracting features for test units...")
    feat_df = extract_features(df)
    
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.pkl')
    if not os.path.exists(model_path):
        train_model()
        
    with open(model_path, 'rb') as f:
        artifact = pickle.load(f)
        model = artifact['model']
        feature_cols = artifact['feature_cols']
        
    for col in feature_cols:
        if col not in feat_df.columns:
            feat_df[col] = 0.0
            
    last_rows = feat_df.groupby('unit_id').last().reset_index()
    X_test = last_rows[feature_cols]
    
    print("Generating predictions...")
    preds = model.predict(X_test)
    preds = np.clip(preds, 0.0, 125.0)
    
    out_df = pd.DataFrame({
        'unit_id': last_rows['unit_id'].astype(int),
        'predicted_rul': preds
    })
    
    out_df = out_df.sort_values('unit_id').reset_index(drop=True)
    out_df.to_csv(output_path, index=False)
    print(f"Predictions successfully written to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Standalone RUL Predictor")
    parser.add_argument('--input', required=True, help="Path to input data txt")
    parser.add_argument('--output', required=True, help="Path to output csv")
    parser.add_argument('--train', action='store_true', help="Force train model")
    
    args = parser.parse_args()
    
    if args.train or not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.pkl')):
        train_model()
        
    predict(args.input, args.output)


