
# Stock Analysis and Price Prediction Dashboard

## Project Overview
This project was developed as part of my SkillMe Data Science Internship. It is an interactive dashboard built using Python and Streamlit to analyze stock market data and predict next-day closing prices.

## Objectives
- Analyze stock market data.
- Visualize closing prices and moving averages.
- Identify bullish and bearish trading signals.
- Predict next-day stock closing prices.
- Compare Linear Regression with a Naive Baseline model.

## Stocks Covered
- Apple (AAPL)
- Microsoft (MSFT)
- Tesla (TSLA)

## Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- YFinance
- Scikit-learn
- Visual Studio Code

## Dashboard Features
1. Interactive stock selection.
2. Closing price and moving average charts.
3. Bullish, bearish and neutral signal counts.
4. Next-day stock price prediction.
5. MAE and RMSE model evaluation.
6. Actual versus predicted price comparison.
7. Date range selection.

## Machine Learning Model
Linear Regression is used to predict the next trading day's closing price using:
- 20-day moving average
- 50-day moving average
- Daily returns
- Previous day's closing price

The model is evaluated using a chronological 80:20 train-test split.

A Naive Baseline model is also used for performance comparison.

## How to Run the Project

1. Install Python.
2. Install the required libraries:

   pip install streamlit pandas numpy matplotlib yfinance scikit-learn

3. Open the project folder in Visual Studio Code.
4. Run:

   streamlit run app.py

5. Open the local URL displayed in the terminal.

## Conclusion
This project demonstrates stock data analysis, data visualization, feature engineering, machine learning prediction and interactive dashboard development.

## Disclaimer
This project is created for educational purposes only. It does not provide financial or investment advice.
