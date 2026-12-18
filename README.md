Used Car Price Estimator

A machine learning app that estimates the resale price of a used car in India from its make, age, mileage, engine specs, fuel type, transmission and owner history. Built with Python, scikit-learn and Streamlit.

Data	2,059 used-car listings, 33 makes
Best R² on unseen cars (log price)	0.92 (all three models land within 0.01 of each other)
Typical error	About 12% of the price (median)
Weakest area	Expensive cars above ₹10 lakh (about 16-18% error)
The problem

Used-car prices depend on many things at once: age, mileage, engine power, brand and more. The goal was to build a model that gives a sensible price estimate from details a seller or buyer already knows, and to be honest about how far that estimate can be trusted.

Data

The data is a Kaggle dataset of CarDekho used-car listings (car_details_v4.csv): 2,059 rows and 20 columns, covering model years up to 2022. Columns include price, year, kilometres driven, fuel type, transmission, owner, engine, power, torque and dimensions.

Cleaning and feature engineering
Text to numbers: Engine, Max Power and Max Torque are stored as text such as 87 bhp @ 6000 rpm. I extracted the numbers with regex into engine_cc, power_bhp and torque_nm. About 128 rows write power and torque without units; I assumed bhp and Nm.
Car age: car_age = 2026 - Year. The reference year is saved with the model so the app uses the same value. A constant shift does not change what the models learn.
Outliers: one listing had 20,00,000 km and was removed along with anything above 5,00,000 km. Cars priced up to ₹3.5 crore were kept, because their power and make fit their price.
Skewed target: prices have a long right tail, so the models predict log(price). Predictions are converted back with exp().
Missing values: 80 rows had no engine, power or torque. They are filled with the training-set median.

Exploratory charts

Method
Split first: 80% train and 20% test (410 cars), with random_state=42. Medians are computed on the training set only, so no test information leaks into training.
Features: Kilometer, car_age, engine_cc, power_bhp, torque_nm, plus one-hot encoded Make, Fuel Type, Owner and Transmission. Model (1,050 values), Color, Location and Seller Type were left out.
Three models compared: Linear Regression as a baseline, Random Forest (200 trees) and Gradient Boosting.
Results
Model	R² (log price)	Mean absolute error
Linear Regression	0.926	₹3,12,870
Random Forest	0.917	₹2,96,134
Gradient Boosting	0.921	₹3,04,226

The three models perform almost the same. After predicting log price, the relationships are close to linear, so the simple baseline held up well. I used Gradient Boosting in the app for its small file size and its ability to capture non-linear patterns, not because it scored highest.

The ₹3 lakh mean error is pulled up by expensive cars (the average price in the data is about ₹17 lakh). Median percentage error by price range (Gradient Boosting, test set):

Price range	Cars in test set	Median error
Under ₹5 lakh	110	12.1%
₹5-10 lakh	125	11.5%
₹10-20 lakh	82	15.7%
₹20-50 lakh	68	13.3%
Over ₹50 lakh	25	17.7%
What drives the price

Random Forest feature importance: power_bhp 72.5%, car_age 16.2%, torque_nm 2.9%, Kilometer 2.0%, engine_cc 1.2%. Power and age together account for about 89% of the model's decisions. Power also acts as a stand-in for brand and price tier, which is why the individual make columns score low. Power, torque and engine size are correlated, so they share credit.

Run it locally
bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run app.py

The app needs car_model.joblib in the same folder. To retrain it, run model.py after updating the CSV path at the top of the file.

Project files
File	Purpose
app.py	Streamlit app
model.py	Feature building, training, evaluation and saving the model
cleaning.py	First cleaning steps
PLOTTING.py	Exploratory charts (eda.png)
car_model.joblib	Saved model with its columns, medians and options
car_details_v4.csv	Dataset
Limitations
About 2,000 listings, mostly from around 2022, so estimates will drift as the market changes.
No data on condition, accident history, service records or variant details beyond the engine specs.
Few very expensive cars (only 25 above ₹50 lakh in the test set), so luxury estimates are rougher.
The app does not stop unrealistic combinations, such as a Land Rover with 85 bhp, and will still return a number.
Differences between the three models are small, and a single train/test split can't show whether they are real. Cross-validation would be a good next check.
Possible improvements
Cross-validate the models and tune the hyperparameters.
Add warnings for unrealistic inputs.
Use more recent data, and add condition and location features.
Show prediction uncertainty with quantile models instead of a fixed ±12% range.
Tech stack

Python, pandas, NumPy, scikit-learn, Streamlit, joblib, Matplotlib.
