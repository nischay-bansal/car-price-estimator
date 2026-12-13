import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,mean_absolute_error

df=pd.read_csv(r"C:\car-price-estimator\cars_clean2.csv")
#features made from text columns
df["engine_cc"]=df["Engine"].str.extract(r"(\d+)").astype(float)
df["power_bhp"]=df["Max Power"].str.extract(r"([\d.]+)").astype(float)
df["torque_nm"]=df["Max Torque"].str.extract(r"([\d.]+)").astype(float)
df["car_age"] =2026 - df["Year"]

#cleaning

df = df[df["Kilometer"]<500000]
df["log_price"] = np.log(df["Price"])

#choose columns
num = ["Kilometer","car_age","engine_cc","power_bhp","torque_nm"]
cat = ["Make","Fuel Type","Owner","Transmission"]
X=df[num + cat]
Y=df["log_price"]

#split FIRST , then fill gaps using training data only
X_train, X_test, Y_train, y_test = train_test_split(X,Y,test_size = 0.2,random_state = 42)

medians = X_train[num].median()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[num] = X_train[num].fillna(medians)
X_test[num]=X_test[num].fillna(medians)

#turn text columns into 0/1 columns
X_train =pd.get_dummies(X_train,columns = cat)
X_test = pd.get_dummies(X_test, columns=cat)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

#baseline vs better model
for name, m in [("Linear Regression",LinearRegression()),("Random Forest",RandomForestRegressor(n_estimators=200, random_state=42))]:
    m.fit(X_train, Y_train)
    pred = m.predict(X_test)
    print(name)
    print("  R2 (log price):", round(r2_score(y_test, pred), 3))
    print("  Average error in rupees:", round(mean_absolute_error(np.exp(y_test), np.exp(pred))))


from sklearn.ensemble import GradientBoostingRegressor
gb = GradientBoostingRegressor(random_state=42)
gb.fit(X_train,Y_train)
pred = gb.predict(X_test)
print("Gradient Boosting R2:",round(r2_score(y_test,pred),3))
print("Average error in rupees",round(mean_absolute_error(np.exp(y_test),np.exp(pred))))

res=pd.DataFrame({"actual":np.exp(y_test),"predicted":np.exp(pred)})
res["error_pct"]=(res["predicted"] - res["actual"]).abs() / res["actual"] * 100
res["range"] = pd.cut(res["actual"],[0,500000,1000000,2000000,5000000,1e9],labels=["<5L","5-10L","10-20L","20-50L",">50L"])
print(res.groupby("range",observed = True)["error_pct"].agg(["count","median"]).round(1))

rf= RandomForestRegressor(n_estimators=200,random_state=42).fit(X_train,Y_train)
imp = pd.Series(rf.feature_importances_,index=X_train.columns).sort_values(ascending=False)
print(imp.head(10).round(3))

import joblib 

joblib.dump({
    "model": gb,
    "columns": list(X_train.columns),
    "Medians":medians,
    "ref_year":2026,
    "options":{c: sorted(df[c].dropna().unique().tolist()) for c in cat},
},"car_model.joblib")

