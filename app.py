import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import traceback
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from math import sqrt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import yfinance as yf

# ── PyTorch LSTM Model ──────────────────────────────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, input_size=6, hidden1=128, hidden2=64, dropout=0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden2, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])   # take last time-step
        return self.fc(out)

# PAGE CONFIG
st.set_page_config(page_title="BTC-USD LSTM Predictor", page_icon="₿", layout="wide")

st.title("₿ Bitcoin Price Prediction — LSTM Model")
st.markdown("Predicting BTC-USD closing price using a two-layer LSTM trained on 10 years of daily data.")

# SIDEBAR
st.sidebar.header("⚙️ Model Settings")
lookback    = st.sidebar.slider("Lookback Window (days)", 30, 180, 90, step=10)
epochs      = st.sidebar.slider("Max Epochs", 10, 100, 100, step=10)
batch_size  = st.sidebar.slider("Batch Size", 16, 128, 32, step=16)
patience    = st.sidebar.slider("Early Stop Patience", 5, 30, 10)
future_days = st.sidebar.slider("Future Forecast Days", 7, 90, 30)
run_btn     = st.sidebar.button("🚀 Train & Predict", use_container_width=True)
st.sidebar.markdown("---")
st.sidebar.info("**Architecture (PyTorch)**\n- LSTM (128) → Dropout 0.3\n- LSTM (64) → Dropout 0.3\n- Dense(1)\n- Adam lr=0.0005 | Loss: MSE")

# DATA LOADING
@st.cache_data(show_spinner="Downloading BTC-USD data…")
def load_data():
    btc = yf.download('BTC-USD', period='10y', interval='1d', auto_adjust=True, progress=False)
    # Flatten MultiIndex columns
    if isinstance(btc.columns, pd.MultiIndex):
        btc.columns = [col[0] for col in btc.columns]
    btc = btc[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    btc['Log_Return'] = np.log(btc['Close'] / btc['Close'].shift(1))
    btc = btc[['Open', 'High', 'Low', 'Close', 'Volume', 'Log_Return']]
    btc.dropna(inplace=True)
    return btc

try:
    btc = load_data()
    st.sidebar.success(f"✅ {len(btc)} rows loaded")
except Exception as e:
    st.error("❌ Failed to load data.")
    st.code(traceback.format_exc())
    st.stop()

# RAW DATA
with st.expander("📊 Raw Data Preview", expanded=False):
    c1, c2 = st.columns(2)
    c1.subheader("First 5 Rows");  c1.dataframe(btc.head(), use_container_width=True)
    c2.subheader("Last 5 Rows");   c2.dataframe(btc.tail(), use_container_width=True)
    st.subheader("Statistics");    st.dataframe(btc.describe(), use_container_width=True)

# EDA CHARTS
st.subheader("📈 Bitcoin Close Price Over Time")
fig_p = go.Figure()
fig_p.add_trace(go.Scatter(x=btc.index, y=btc['Close'], mode='lines', name='Close Price', line=dict(color='#F7931A', width=1.5)))
fig_p.update_layout(xaxis_title="Date", yaxis_title="Price (USD)", hovermode="x unified", height=400,
                    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
st.plotly_chart(fig_p, use_container_width=True)

cl, cv = st.columns(2)
with cl:
    st.subheader("Log Returns")
    fl = px.line(btc, x=btc.index, y='Log_Return', color_discrete_sequence=['#00C9A7'])
    fl.update_layout(height=300, xaxis_title="Date", yaxis_title="Log Return",
                     plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fl, use_container_width=True)
with cv:
    st.subheader("Trading Volume")
    fv = px.bar(btc, x=btc.index, y='Volume', color_discrete_sequence=['#845EC2'])
    fv.update_layout(height=300, xaxis_title="Date", yaxis_title="Volume",
                     plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fv, use_container_width=True)

# TRAINING
if run_btn:
    st.markdown("---")
    st.subheader("🏋️ Training the LSTM Model")
    try:
        device = torch.device('cpu')

        train_size   = int(len(btc) * 0.8)
        train_data   = btc[:train_size]
        test_data    = btc[train_size:]
        scaler       = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(train_data)
        train_scaled = scaler.transform(train_data)
        test_scaled  = scaler.transform(test_data)

        def create_sequences(dataset, lb):
            X, y = [], []
            for i in range(lb, len(dataset)):
                X.append(dataset[i-lb:i])
                y.append(dataset[i, 5])
            return np.array(X), np.array(y)

        X_train, y_train = create_sequences(train_scaled, lookback)
        X_test,  y_test  = create_sequences(test_scaled,  lookback)
        st.info(f"Train: **{X_train.shape[0]}** | Test: **{X_test.shape[0]}** | Features: **{X_train.shape[2]}**")

        # Convert to PyTorch tensors
        X_train_t = torch.FloatTensor(X_train).to(device)
        y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
        X_test_t  = torch.FloatTensor(X_test).to(device)

        # Validation split (last 10%)
        val_size   = int(len(X_train_t) * 0.1)
        X_val_t    = X_train_t[-val_size:]
        y_val_t    = y_train_t[-val_size:]
        X_train_t  = X_train_t[:-val_size]
        y_train_t  = y_train_t[:-val_size]

        train_ds = TensorDataset(X_train_t, y_train_t)
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        model = LSTMModel(input_size=6).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
        criterion = nn.MSELoss()

        pb = st.progress(0, text="Starting…")
        train_losses, val_losses = [], []
        best_val_loss = float('inf')
        best_state    = None
        wait          = 0

        for epoch in range(epochs):
            # ── Train ────────────────────────────
            model.train()
            batch_losses = []
            for xb, yb in train_dl:
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())
            t_loss = np.mean(batch_losses)

            # ── Validate ─────────────────────────
            model.eval()
            with torch.no_grad():
                v_pred = model(X_val_t)
                v_loss = criterion(v_pred, y_val_t).item()

            train_losses.append(t_loss)
            val_losses.append(v_loss)
            pct = min(int((epoch+1)/epochs*100), 100)
            pb.progress(pct, text=f"Epoch {epoch+1} — loss: {t_loss:.5f}  val_loss: {v_loss:.5f}")

            # ── Early stopping ───────────────────
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        # Restore best weights
        if best_state is not None:
            model.load_state_dict(best_state)
        pb.progress(100, text="✅ Training complete!")

        # Loss chart
        st.subheader("📉 Training & Validation Loss")
        fl2 = go.Figure()
        fl2.add_trace(go.Scatter(y=train_losses, name='Train Loss', line=dict(color='#F7931A')))
        fl2.add_trace(go.Scatter(y=val_losses,   name='Val Loss',   line=dict(color='#00C9A7')))
        fl2.update_layout(xaxis_title="Epoch", yaxis_title="MSE Loss", height=350,
                          plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fl2, use_container_width=True)

        # Inverse transform predictions
        model.eval()
        with torch.no_grad():
            pred_returns = model(X_test_t).cpu().numpy()

        real_inv, pred_inv = [], []
        for i in range(len(pred_returns)):
            d = np.zeros((1,6)); d[0,5] = float(pred_returns[i])
            pred_inv.append(scaler.inverse_transform(d)[0,5])
            d2 = np.zeros((1,6)); d2[0,5] = float(y_test[i])
            real_inv.append(scaler.inverse_transform(d2)[0,5])

        lp = float(btc['Close'].iloc[train_size + lookback - 1])
        pred_prices, real_prices = [], []
        for i in range(len(pred_inv)):
            pp = lp * np.exp(pred_inv[i]);  pred_prices.append(float(pp))
            rp = lp * np.exp(real_inv[i]);  real_prices.append(float(rp))
            lp = rp

        rmse = sqrt(mean_squared_error(real_prices, pred_prices))

        # Metrics
        st.markdown("---"); st.subheader("📊 Model Performance")
        m1, m2, m3 = st.columns(3)
        m1.metric("RMSE (USD)", f"${rmse:,.2f}")
        m2.metric("Test Samples", len(real_prices))
        m3.metric("Epochs Run", len(train_losses))

        # Actual vs Predicted
        test_dates = btc.index[train_size+lookback : train_size+lookback+len(real_prices)]
        st.subheader("🔵 Actual vs 🟠 Predicted Prices (Test Set)")
        fp = go.Figure()
        fp.add_trace(go.Scatter(x=test_dates, y=real_prices, name='Actual',    line=dict(color='#00C9A7', width=1.5)))
        fp.add_trace(go.Scatter(x=test_dates, y=pred_prices, name='Predicted', line=dict(color='#F7931A', width=1.5, dash='dash')))
        fp.update_layout(xaxis_title="Date", yaxis_title="Price (USD)", height=420, hovermode="x unified",
                         plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fp, use_container_width=True)

        # Next Day
        st.markdown("---"); st.subheader("🔮 Next Day Prediction")
        ls  = scaler.transform(btc[-lookback:])
        xi  = torch.FloatTensor(ls).unsqueeze(0).to(device)
        model.eval()
        with torch.no_grad():
            nrs = model(xi).cpu().numpy()
        d   = np.zeros((1,6)); d[0,5] = float(nrs[0][0])
        nr  = scaler.inverse_transform(d)[0,5]
        lc  = float(btc['Close'].iloc[-1])
        ndp = float(lc * np.exp(nr))
        c1n, c2n = st.columns(2)
        c1n.metric("Last Close Price", f"${lc:,.2f}")
        c2n.metric("Next Day Predicted", f"${ndp:,.2f}", delta=f"{ndp-lc:+,.2f}")

        # Future Forecast
        st.markdown("---"); st.subheader(f"🚀 {future_days}-Day Future Forecast")
        cb2 = ls.copy()
        fp2, lp2 = [], float(btc['Close'].iloc[-1])
        for _ in range(future_days):
            xi2 = torch.FloatTensor(cb2).unsqueeze(0).to(device)
            model.eval()
            with torch.no_grad():
                nrs2 = float(model(xi2).cpu().numpy()[0][0])
            d2 = np.zeros((1,6)); d2[0,5] = nrs2
            nr2  = scaler.inverse_transform(d2)[0,5]
            np2  = lp2 * np.exp(nr2)
            fp2.append(np2)
            nr3 = cb2[-1].copy(); nr3[5] = nrs2
            cb2 = np.vstack((cb2[1:], nr3))
            lp2 = np2

        fdates = pd.date_range(start=btc.index[-1]+pd.Timedelta(days=1), periods=future_days)
        ff = go.Figure()
        ff.add_trace(go.Scatter(x=btc.index[-90:], y=btc['Close'].values[-90:].flatten(), name='Historical', line=dict(color='#00C9A7', width=2)))
        ff.add_trace(go.Scatter(x=fdates, y=fp2, name='Forecast', line=dict(color='#F7931A', width=2, dash='dot'), mode='lines+markers', marker=dict(size=4)))
        ff.update_layout(xaxis_title="Date", yaxis_title="Price (USD)", height=430, hovermode="x unified",
                         plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(ff, use_container_width=True)

        with st.expander("📋 Full Forecast Table"):
            st.dataframe(pd.DataFrame({"Date": fdates.strftime("%Y-%m-%d"), "Predicted Price": [f"${p:,.2f}" for p in fp2]}),
                         use_container_width=True, hide_index=True)

        st.success(f"✅ Done! RMSE: **${rmse:,.2f}** | Next day: **${ndp:,.2f}**")

    except Exception as e:
        st.error(f"❌ Error during training: {e}")
        st.code(traceback.format_exc())
else:
    st.info("👈 Adjust settings in the sidebar, then click **Train & Predict** to run the model.")