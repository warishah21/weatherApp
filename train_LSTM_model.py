import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from data_preparation import prepare_All,hourly_frame,to_Navie_utc
from train_model import score,RANGES
from deltamodel import circular_delta

sequence_length=24
hidden=32
epochs=40
batch=64
LR=1e-3
patience=6
seed=42
sequence_columns = ["weather","humidity","wind_speed","wind_sin","wind_cos","precipitation","rain_probability","uv_index","fused_aqi","hour_sin","hour_cos"]
TARGET_FEATURES = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]


def sequence_frame(df_all):
    frame = hourly_frame(df_all)
    hours = frame.index.hour
    frame["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hours / 24)
    return frame


def make_windows(values: np.ndarray, index: pd.DatetimeIndex, timestamps):
    """For each timestamp T: the 24 hours ending at T. Returns (X, keep_mask)."""
    pos = index.get_indexer(pd.DatetimeIndex(timestamps))
    keep = pos >= sequence_length - 1
    X = np.stack([values[p - sequence_length + 1:p + 1] for p in pos[keep]]).astype(np.float32)
    return X, keep


def build_delta(target, y, base):
    y, base = np.asarray(y, dtype=float), np.asarray(base, dtype=float)
    return circular_delta(y, base) if target == "wind_degree" else y - base


def apply_delta(target, base, delta):
    pred = np.asarray(base, dtype=float) + delta
    if target == "wind_degree":
        return pred % 360
    lo, hi = RANGES.get(target, (None, None))
    return np.clip(pred, lo, hi) if (lo is not None or hi is not None) else pred


def fit_lstm(X, y):

    import torch
    import torch.nn as nn

    class LSTMRegressor(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_stop = max(1, int(len(X) * 0.15))
    Xa, ya, Xb, yb = X[:-n_stop], y[:-n_stop], X[-n_stop:], y[-n_stop:]
    model = LSTMRegressor(X.shape[2])
    opt, loss_fn = torch.optim.Adam(model.parameters(), lr=LR), nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(Xa))
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(torch.from_numpy(Xa[idx])), torch.from_numpy(ya[idx]))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            stop_loss = loss_fn(model(torch.from_numpy(Xb)), torch.from_numpy(yb)).item()
        if stop_loss < best - 1e-6:
            best, bad = stop_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def predict_deltas(model, X):
    import torch
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy()


def run(train_split, validation_split, df_all, save_models=True):
    frame = sequence_frame(df_all)
    train_end = to_Navie_utc(train_split["timestamp"]).max()
    scaler = StandardScaler().fit(frame.loc[:train_end, sequence_columns])
    values = scaler.transform(frame[sequence_columns])

    tr_ts, va_ts = to_Navie_utc(train_split["timestamp"]), to_Navie_utc(validation_split["timestamp"])
    X_tr, keep_tr = make_windows(values, frame.index, tr_ts)
    X_va, keep_va = make_windows(values, frame.index, va_ts)
    train_rows = train_split[keep_tr]
    if save_models:
        os.makedirs("models", exist_ok=True)

    rows = []
    for target in TARGET_FEATURES:
        start = time.time()
        y_true = validation_split[f"target_{target}"]
        try:
            delta_tr = build_delta(target, train_rows[f"target_{target}"], train_rows[target])
            scale = float(delta_tr.std()) or 1.0 
            model = fit_lstm(X_tr, (delta_tr / scale).astype(np.float32))
            delta_va = predict_deltas(model, X_va) * scale
            pred = apply_delta(target, validation_split[target].to_numpy(), delta_va)
            rows.append({"feature": target, "model": "lstm", "n_samples": len(y_true),**score(target, y_true, pred), "note": ""})
            if save_models:
                joblib.dump({"scaler": scaler, "seq_cols": sequence_columns, "delta_scale": scale,"state_dict": model.state_dict()}, f"models/{target}_lstm.joblib")
        except Exception as e:
            print(f" {target}: LSTM failed ({e})")
            rows.append({"feature": target, "model": "lstm", "n_samples": len(y_true),"mae": np.nan, "rmse": np.nan, "r2": np.nan, "note": f"failed: {e}"[:80]})
        print(f" {target}: done in {time.time() - start:.0f}s")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    train_split, validation_split, _, df_all = prepare_All()
    results = run(train_split, validation_split, df_all)
    print(results.round(3).to_string(index=False))
    results.to_csv("data/results/results_lstm.csv", index=False)