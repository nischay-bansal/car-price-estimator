import streamlit as st
import pandas as pd
import numpy as np
import joblib

bundle = joblib.load("car_model.joblib")
model, columns = bundle["model"], bundle["columns"]
ref_year,opts = bundle["ref_year"], bundle["options"]

st.title("Used car Price estimator")

col1,col2 = st.columns(2)
make = col1.selectbox("Make",opts["Make"])
fuel = col1.selectbox("Fuel Type",opts["Fuel Type"])
owner = col1.selectbox("Owner",opts["Owner"])
trans = col1.selectbox("Transmission",opts["Transmission"])
year = col2.number_input("Year",1995,ref_year,2018)
km=col2.number_input("Kilometers driven",0,500000,40000,step=1000)
cc =col2.number_input("Engine (cc)",600,6000,1200,step=50)
bhp = col2.number_input("Power (bhp)",30,700,85)
nm = col2.number_input("Torque (Nm)", 50,1000,115)

if st.button("Estimation Price"):
    row = pd.DataFrame([{
        "Kilometer":km, "car_age":ref_year - year,"engine_cc" : cc,
        "power_bhp": bhp,"Torque_nm": nm, 
        "Make":make,"Fuel Type":fuel,"Owner":owner,"Transmission":trans,
    }])
    row = pd.get_dummies(row,columns=["Make","Fuel Type","Owner","Transmission"])
    row = row.reindex(columns=columns, fill_value=0)

    price = float(np.exp(model.predict(row)[0]))
    st.metric("Estimated Price",f"₹{price/100000:.2f} lakh")
    st.caption(f"typical range: ₹{price*0.88/100000:.1f} - {price*1.12/100000:.1f} lakh"
                "(the model is usually within 12%)")