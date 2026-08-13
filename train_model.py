from sklearn.linear_model import LinearRegression
import joblib

X = [[1000], [1500], [2000], [2500]]
y = [50, 75, 100, 125]

model = LinearRegression()

model.fit(X, y)

joblib.dump(model, "house_price_model.pkl")

print("Model trained and saved successfully!")