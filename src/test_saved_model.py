import joblib
from preprocessing import get_processed_data
from sklearn.metrics import mean_absolute_error, r2_score

# Load saved model
model = joblib.load("best_house_price_model.pkl")

# Get test data
X_train_scaled, X_test_scaled, Y_train, Y_test, X_test, X_train = get_processed_data()

# Make predictions
Y_pred = model.predict(X_test)

# Evaluate predictions
mae = mean_absolute_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print("Saved Model Prediction Results")
print("--------------------------------")
print("MAE:", mae)
print("R2 Score:", r2)