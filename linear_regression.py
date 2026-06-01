import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = pd.read_csv("sample_data/Samsung Dataset.csv")
data["Date"] = pd.to_datetime(data["Date"])
data["Year"] = data["Date"].dt.year
data["Month"] = data["Date"].dt.month

data_year = []
"""
for i in range(25):
  df = data[data["Year"] == 2000 + i]
  data_year.append(df)
"""
data = data[data["Year"] <= 2024]
import numpy as np

# Target becomes Close of tomorrow
data["Target"] = data["Close"].shift(-1)

data = data.dropna()


features = ["Open", "High", "Low", "Close","Adj Close", "Volume"]

X = data[features]
y = data["Target"]

ratio = 0.15


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=ratio, shuffle=False)


from sklearn.preprocessing import StandardScaler
scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)


model = LinearRegression()

model.fit(X_train, y_train)

preds = model.predict(X_test)


print("MAE:", mean_absolute_error(y_test, preds))
print("MSE:", mean_squared_error(y_test, preds))

y_naive = y_test.shift(1)
y_naive = y_naive[1:]
y_test_naive = y_test[1:]

print(f"Naive baseline MSE: ", mean_squared_error(y_test_naive, y_naive) )


dates = data.loc[y_test.index, "Date"]

plt.figure(figsize=(20,5))
plt.plot(dates,y_test.values, label="Real Price")
plt.plot(dates,preds, label="Predicted Price")
plt.xlabel("Date")
plt.ylabel("Stock Price (Close)")
plt.legend()
plt.title("Linear Regression Stock Price Prediction")
plt.show()


#real_direction = np.sign(y_test.shift(-1).values - y_test.values)
#pred_direction = np.sign(pd.DataFrame(preds).shift(-1) - pd.DataFrame(preds)).values.reshape(-1)

real_direction = ((y_test.shift(-1).values - y_test.values) > 0).astype(int)
pred_direction = ((pd.DataFrame(preds).shift(-1) - pd.DataFrame(preds)) > 0).values.reshape(-1).astype(int)

directional_accuracy = np.mean(real_direction == pred_direction)

print("Directional Accuracy:", round(directional_accuracy * 100, 2), "%")
