


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("sales_data_sample.csv", encoding='latin1')

print(df.head())

# Features and target
X = df[['QUANTITYORDERED']]
y = df['SALES']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
mae = mean_absolute_error(y_test, y_pred)

print("Mean Absolute Error:", mae)

# Visualization
plt.figure(figsize=(8,6))

plt.scatter(X_test, y_test, label='Actual Sales')

plt.plot(X_test, y_pred, linewidth=2, label='Predicted Sales')

plt.title("Predictive Analytics Using Historical Data")
plt.xlabel("Quantity Ordered")
plt.ylabel("Sales")

plt.legend()
plt.show()

print("Project Executed Successfully")