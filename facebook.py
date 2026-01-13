import streamlit as st
import yfinance as yf
from datetime import date
from prophet import Prophet
from prophet.plot import plot_plotly
from plotly import graph_objs as go

START = "2025-01-01"
TODAY = date.today().strftime("%Y-%m-%d")

st.title("Facebook/Meta Stock Price Prediction App")
stocks = ('GOOG', 'AAPL', 'MSFT', 'GME')
selected_stock = st.selectbox("Select dataset for prediction", stocks)
n_months = st.slider("Months of prediction:", 1, 5)
period = n_months * 30

@st.cache_data
def load_data(ticker):
    data = yf.download(ticker, START, TODAY)
    data.reset_index(inplace=True)
    return data

data_load_state = st.text("Loading data...")
data = load_data(selected_stock)
data_load_state.text("Loading data...done!")
st.subheader("Raw data")
data.columns = data.columns.droplevel(1)
st.write(data.tail())

# Plot raw data
def plot_raw_data():
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Open'], name="stock_open"))
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="stock_close"))
    fig.layout.update(title_text="Time Series data with Rangeslider", xaxis_rangeslider_visible=True)
    st.plotly_chart(fig)
plot_raw_data()

# changement de variable
df = data[['Date', 'Close']]
df = df.rename(columns={"Date": "ds", "Close": "y"})

m = Prophet()
m.fit(df)
future = m.make_future_dataframe(periods=period)
forecast = m.predict(future)

##Show and plot forecast
st.subheader('Forecast Data')
st.write(forecast.tail())
st.write(f'Forecast plot fotr {n_months} months')
fig1 = plot_plotly(m, forecast)
st.plotly_chart(fig1)