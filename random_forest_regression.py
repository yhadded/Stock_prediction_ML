import pandas as pd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets, linear_model
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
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

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_leaf=8,
)

model.fit(X_train, y_train)

preds = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, preds))
print("MSE:", mean_squared_error(y_test, preds))
print(y_train.max())

dates = data.loc[y_test.index, "Date"]

plt.figure(figsize=(20,5))
plt.plot(dates,y_test.values, label="Real Price")
plt.plot(dates,preds, label="Predicted Price")
plt.xlabel("Date")
plt.ylabel("Stock Price (Close)")
plt.legend()
plt.title("Random Forest Stock Price Prediction")
plt.show()


real_direction = ((y_test.shift(-1).values - y_test.values) > 0).astype(int)
pred_direction = ((pd.DataFrame(preds).shift(-1) - pd.DataFrame(preds)) > 0).values.reshape(-1).astype(int)

directional_accuracy = np.mean(real_direction == pred_direction)

print("Directional Accuracy:", round(directional_accuracy * 100, 2), "%")
