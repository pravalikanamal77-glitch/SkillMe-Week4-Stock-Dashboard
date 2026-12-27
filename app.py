
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="Stock Analysis Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Analysis and Price Prediction Dashboard")
st.write("Data Science Internship Project – SkillMe")
st.caption("Educational project only. Not financial advice.")

# Select stock
ticker = st.sidebar.selectbox(
    "Select Stock",
    ["AAPL", "MSFT", "TSLA"]
)

# Download stock data
@st.cache_data(ttl=3600)
def load_data(symbol):
    df = yf.Ticker(symbol).history(period="2y", auto_adjust=True)
    if df.empty:
        return df

    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)

    df["return_1d"] = df["Close"].pct_change()
    df["ma_20"] = df["Close"].rolling(20).mean()
    df["ma_50"] = df["Close"].rolling(50).mean()
    df["lag_1"] = df["Close"].shift(1)

    df["signal"] = np.where(
        df["ma_20"] > df["ma_50"], "Bullish",
        np.where(df["ma_20"] < df["ma_50"], "Bearish", "Neutral")
    )

    return df

with st.spinner("Downloading stock data..."):
    df = load_data(ticker)

if df.empty:
    st.error("No stock data found. Please try again later.")
    st.stop()

st.subheader(f"{ticker} Stock Overview")

# Date range selection
min_date = df.index.min().date()
max_date = df.index.max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
    chart_df = df.loc[
        (df.index.date >= start_date) &
        (df.index.date <= end_date)
    ]
else:
    chart_df = df

if chart_df.empty:
    st.warning("No data available for this date range.")
    st.stop()

# Key information
latest_close = df["Close"].iloc[-1]
latest_signal = df["signal"].iloc[-1]

col1, col2, col3 = st.columns(3)

col1.metric("Latest Closing Price", f"${latest_close:.2f}")
col2.metric("Latest Signal", latest_signal)
col3.metric("Total Trading Days", len(df))

# Stock price chart
st.subheader("Closing Price and Moving Averages")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(chart_df.index, chart_df["Close"], label="Closing Price")
ax.plot(chart_df.index, chart_df["ma_20"], label="20-Day Moving Average")
ax.plot(chart_df.index, chart_df["ma_50"], label="50-Day Moving Average")
ax.set_xlabel("Date")
ax.set_ylabel("Price (USD)")
ax.set_title(f"{ticker} Stock Price Analysis")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# Trading signals
st.subheader("Trading Signal Analysis")

signal_counts = df["signal"].value_counts()

col1, col2, col3 = st.columns(3)
col1.metric("Bullish Signals", int(signal_counts.get("Bullish", 0)))
col2.metric("Bearish Signals", int(signal_counts.get("Bearish", 0)))
col3.metric("Neutral Signals", int(signal_counts.get("Neutral", 0)))

# Prepare machine learning data
st.subheader("Next-Day Stock Price Prediction")

features = ["ma_20", "ma_50", "return_1d", "lag_1"]

model_df = df[features + ["Close"]].copy()
model_df["next_close"] = model_df["Close"].shift(-1)
model_df = model_df.dropna()

if len(model_df) < 50:
    st.error("Not enough data to train the prediction model.")
    st.stop()

X = model_df[features]
y = model_df["next_close"]

split = int(len(model_df) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Naive baseline: tomorrow's price = today's price
baseline_predictions = model_df["Close"].iloc[split:].values

# Evaluation
lr_mae = mean_absolute_error(y_test, predictions)
lr_rmse = np.sqrt(mean_squared_error(y_test, predictions))

baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_predictions))

col1, col2 = st.columns(2)

col1.metric("Linear Regression MAE", f"{lr_mae:.4f}")
col1.metric("Linear Regression RMSE", f"{lr_rmse:.4f}")

col2.metric("Naive Baseline MAE", f"{baseline_mae:.4f}")
col2.metric("Naive Baseline RMSE", f"{baseline_rmse:.4f}")

# Comparison chart
st.subheader("Actual vs Predicted Prices")

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Linear Regression": predictions,
    "Naive Baseline": baseline_predictions
}, index=y_test.index)

st.line_chart(comparison)

# Train final model on all available historical examples
final_model = LinearRegression()
final_model.fit(X, y)

latest_features = df[features].iloc[[-1]]

if not latest_features.isna().any().any():
    next_prediction = final_model.predict(latest_features)[0]

    st.success(
        f"Estimated next trading day's closing price: ${next_prediction:.2f}"
    )

# Model comparison table
st.subheader("Model Performance Comparison")

results = pd.DataFrame({
    "Model": ["Linear Regression", "Naive Baseline"],
    "MAE": [lr_mae, baseline_mae],
    "RMSE": [lr_rmse, baseline_rmse]
})

st.dataframe(results, use_container_width=True)

st.subheader("Project Summary")

st.write(
    "This dashboard analyzes AAPL, MSFT and TSLA stock data. "
    "It displays closing prices, moving averages, trading signals, "
    "next-day price predictions and model evaluation metrics."
)

st.info("This project is for educational purposes only and is not financial advice.")
