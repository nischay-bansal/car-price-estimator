import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv(r"C:\Users\UMESH\OneDrive\Desktop\car-price-estimator\cars_clean.csv")

print(df[["Price","Kilometer","car_age"]].describe())
print(df.sort_values("Kilometer",ascending=False)[["Make","Model","Year","Kilometer","Price"]].head(5))
print(df.sort_values("Price",ascending=False)[["Make","Model","Year","Kilometer","Price"]].head(5))


print(df[["Price","Kilometer","car_age","engine_cc","power_bhp","torque_nm"]].corr()["Price"])

fig, ax =plt.subplots(1,3,figsize=(15,4))
df["Price"].hist(bins=50,ax=ax[0]);ax[0].set_title("Price")
df["Price"].apply("log").hist(bins=50,ax=ax[1]);ax[1].set_title("log(Price)")
ax[2].scatter(df["power_bhp"],df["Price"],alpha=0.3);ax[2].set_title("Power vs price")
plt.tight_layout()
plt.savefig("eda.png")
plt.show()


