import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Loading saved components
model = joblib.load("rf_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Financial and Macroeconomic Indicator Simulator")
st.write("Select the values and click 'Predict' to identify the index")

#user input
# user_input = [st.number_input('Open Price', value=0.0),
#               st.number_input('Close Price', value=0.0),
#               st.number_input('Daily High', value=0.0),
#               st.number_input('Daily Low', value=0.0),
#               st.number_input('Trading Volume', value=0.0),
#               st.number_input('GDP Growth (%)', value=0.0),
#               st.number_input('Inflation Rate (%)', value=0.0),
#               st.number_input('Unemployment Rate (%)', value=0.0),
#               st.number_input('Interest Rate (%)', value=0.0),
#               st.number_input('Consumer Confidence Index', value=0.0),
#               st.number_input('Government Debt (Billion USD)', value=0.0),
#               st.number_input('Corporate Profits (Billion USD)', value=0.0),
#               st.number_input('Forex USD/EUR', value=0.0),
#               st.number_input('Forex USD/JPY', value=0.0),
#               st.number_input('Crude Oil Price (USD per Barrel)', value=0.0),
#               st.number_input('Gold Price (USD per Ounce)', value=0.0),
#               st.number_input('Real Estate Index', value=0.0),
#               st.number_input('Retail Sales (Billion USD)', value=0.0),
#               st.number_input('Bankruptcy Rate (%)', value=0.0),
#               st.number_input('Mergers & Acquisitions Deals', value=0.0),
#               st.number_input('Venture Capital Funding (Billion USD)', value=0.0),
#               st.number_input('Consumer Spending (Billion USD', value=0.0)
              
#              ]

user_input =[
            st.slider('Trading Volume: ',1600000,1000000000), # 
            st.slider('Open Price: ',1000.0,5000.0), #
            st.slider('Close Price: ',1000.0,5000.0), #
            st.slider('Daily High: ',1000.0,5000.0), #
            st.slider('Daily Low: ',1000.0,5000.0), #                  
            st.slider('GDP Growth (%): ',0.0,10.0), #
            st.slider('Inflation Rate (%): ',0.0,10.0),#
            st.slider('Unemployment Rate (%): ',0.0,15.0),#
            st.slider('Interest Rate (%): ',0.0,10.0),#
            st.slider('Consumer Confidence Index: ',50,120),#
            st.slider('Government Debt (Billion USD): ',500,30000),#
            st.slider('Corporate Profits (Billion USD): ',100,5000),#
            st.slider('Forex USD/EUR: ',0.0,1.5),#
            st.slider('Forex USD/JPY: ',80.0,150.0),#
            st.slider('Crude Oil Price (USD per Barrel): ',20.0,150.0),#
            st.slider('Gold Price (USD per Ounce): ',800.0,2500.0),#
            st.slider('Real Estate Index: ',100.0,500.0),#
            st.slider('Retail Sales (Billion USD): ',100,10000),#
            st.slider('Bankruptcy Rate (%): ',0.0,10.0),
            st.slider('Mergers & Acquisitions Deals: ',0,50),
            st.slider('Venture Capital Funding (Billion USD): ',0.0,100.0),
            st.slider('Consumer Spending (Billion USD: ',100,15000)##
            ]

#Converting and scaling
input_array = np.array(user_input).reshape(1, -1)
input_scaled = scaler.transform(input_array)

if st.button('Predict stock index'):
    prediction = model.predict(input_scaled)
    prediction_label = label_encoder.inverse_transform(prediction)
    st.write(f'Predicted index: {prediction_label[0]}')