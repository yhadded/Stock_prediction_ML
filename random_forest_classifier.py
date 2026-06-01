import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
#from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from math import exp


# 1. LOAD DATA


data = pd.read_csv("sample_data/Samsung Dataset.csv")

data["Date"] = pd.to_datetime(data["Date"])
data["Year"] = data["Date"].dt.year
data = data[data["Year"] <= 2024]


# 2. RETURNS & TARGET



data["Return"] = np.log(data["Close"] / data["Close"].shift(1))  # Equivalent to data["Return"] = data["Close"].shift(1) - data["Close"]
data["Target"] = data["Return"].shift(-1)
data.dropna(inplace=True)



# BINARY TARGET 1 / 0
data["Direction"] = (data["Target"] > 0).astype(int)


# 3. PARAMETERS AND FEATURES


features = ["Open","High","Low","Close","Adj Close","Volume"]

X = data[features]
y = data["Direction"]


# 4. TRAINING AND TEST SAMPLES


ratio = 0.13
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=ratio, shuffle=False)

#print("Ytrain")
#print(y_train)
#print("Ytest")
#print(y_test)


# 5. STANDARDIZATION

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 6. MODEL TRAINING



model = RandomForestClassifier(n_jobs=-1)
model.fit(X_train, y_train)
preds = model.predict(X_test)


#print(preds)
#model = GradientBoostingClassifier(n_estimators=300, learning_rate=0.01, max_depth=6, subsample=0.9)
# 8. ACCURACY


accuracy = accuracy_score(y_test, preds)
print("Directional Accuracy:", round(accuracy * 100, 2), "%")


# 9. TRADING STRATEGY

pred_sign = np.where(preds == 1, 1, -1)

strategy_returns = pred_sign * data.loc[y_test.index, "Target"].values
cumulative_strategy = np.cumsum(strategy_returns)

buy_hold = np.cumsum(data.loc[y_test.index, "Target"].values)
print("You multiplied by :", exp(cumulative_strategy[-1]))

# 10. PLOT


dates = data.loc[y_test.index, "Date"]

plt.figure(figsize=(18,6))
plt.plot(dates, cumulative_strategy, label="RandomForestClassifier Strategy", color="blue")
plt.plot(dates, buy_hold, label="Buy & Hold", color="orange")
plt.xlabel("Date")
plt.ylabel("Cumulative Log Returns")
plt.grid()
plt.legend()
plt.show()
