import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

class LSTMModelR2(nn.Module):
    def __init__(self, input_dim, hidden_dim=96, num_layers=2, dropout=0.25):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, 
                            batch_first=True, dropout=dropout, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out.squeeze(-1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='Path to input test units file')
    parser.add_argument('--output', type=str, required=True, help='Path to output predictions CSV')
    args = parser.parse_args()

    # Load artifacts with weights_only=False
    artifact_path = os.path.join(os.path.dirname(__file__), 'best_lstm_model.pt')
    checkpoint = torch.load(artifact_path, map_location='cpu', weights_only=False)
    
    feature_cols = checkpoint['feature_cols']
    seq_len = checkpoint['seq_len']
    scaler_mean = checkpoint['scaler_mean']
    scaler_scale = checkpoint['scaler_scale']
    
    # Load input test data
    cols = ['unit_id', 'cycle', 'op_1', 'op_2', 'op_3'] + [f'sensor_{i}' for i in range(1, 22)]
    df = pd.read_csv(args.input, sep=r'\s+', header=None, names=cols)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMModelR2(input_dim=len(feature_cols), hidden_dim=96, num_layers=2).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    results = []
    
    for uid, group in df.groupby('unit_id'):
        g = group.sort_values('cycle')
        values = g[feature_cols].values
        # Scale values using saved scaler parameters
        values_scaled = (values - scaler_mean) / scaler_scale
        
        # Take the full sequence up to the last recorded cycle
        n_rows = len(values_scaled)
        start_idx = max(0, n_rows - seq_len)
        seq = values_scaled[start_idx:n_rows]
        if len(seq) < seq_len:
            pad = np.zeros((seq_len - len(seq), seq.shape[1]))
            seq = np.vstack([pad, seq])
            
        x_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            pred = model(x_tensor).item()
            
        # Clip predicted RUL between 0 and 125
        pred_clipped = float(np.clip(pred, 0.0, 125.0))
        results.append({'unit_id': int(uid), 'predicted_rul': pred_clipped})
        
    out_df = pd.DataFrame(results)
    out_df = out_df.sort_values('unit_id')
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"Successfully generated predictions for {len(out_df)} units at {args.output}")

if __name__ == '__main__':
    main()

