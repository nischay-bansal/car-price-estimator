import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Users\UMESH\OneDrive\Desktop\car estimation\car_details_v4.csv")

df["engine_cc"] = df["Engine"].str.extract(r"(\d+)").astype(float)
df["power_bhp"] = df["Max Power"].str.extract(r"([\d.]+)").astype(float)
df["torque_nm"] = df["Max Torque"].str.extract(r"([\d.]+)").astype(float)
df["car_age"] = 2022 - df["Year"]

print(df[["engine_cc","power_bhp", "torque_nm", "car_age"]].head())

df.to_csv("cars_clean.csv",index=False)

df = df[df["Kilometer"] < 500000]                  # remove impossible mileage
df = df[df["Price"] < 20000000]                    # remove extreme prices (check these first!)
df["log_price"] = np.log(df["Price"])

df.to_csv("cars_clean2.csv", index=False)
# fill missing numbers with the median
for col in ["engine_cc", "power_bhp", "torque_nm"]:
    df[col] = df[col].fillna(df[col].median())

print(df.shape)
print(df.isna().sum())
df.to_csv("cars_clean2.csv", index=False)