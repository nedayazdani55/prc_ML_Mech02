import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# تولید داده
N = 500
P = np.random.uniform(100, 1000, N)
L = np.random.uniform(1, 5, N)
E = np.random.uniform(1e9, 2e11, N)
I = np.random.uniform(1e-6, 1e-4, N)

delta = (P * L**3) / (3 * E * I)

X = np.vstack([P, L, E, I]).T
y = delta

# تقسیم داده
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# مدل ML
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# پیش‌بینی
y_pred = model.predict(X_test)

# ارزیابی
print("MSE:", mean_squared_error(y_test, y_pred))
print("R^2:", r2_score(y_test, y_pred))

# نمودار
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Analytical Deflection") #خیز واقعی (تحلیلی)
plt.ylabel("AI Predicted Deflection") #خیز پیش‌بینی شده (AI)
plt.title("Comparison of Analytical vs AI Predicted Deflection") #مقایسه خیز تحلیلی و پیش‌بینی AI
plt.grid(True)
plt.show()
