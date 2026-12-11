from sklearn.linear_model import LinearRegression
from preprocessing import get_processed_data
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from preprocessing import X
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
import joblib
from pathlib import Path

#load processed data
X_train_scaled, X_test_scaled, Y_train, Y_test, X_test, X_train = get_processed_data()

lr_pipeline=Pipeline([
    ("scalar", StandardScaler()),
    ("model", LinearRegression())
])

# Leakage-safe 5-Fold Cross-Validation
lr_cv_scores = cross_val_score(
    lr_pipeline,
    X_train,
    Y_train,
    cv=5,
    scoring="neg_mean_absolute_error"
)

# Convert negative scores into positive MAE
lr_cv_mae = -lr_cv_scores

print("\nLinear Regression Pipeline CV MAE Scores:")
print(lr_cv_mae)

print("\nMean CV MAE:")
print(lr_cv_mae.mean())

print("\nStandard Deviation:")
print(lr_cv_mae.std())

# Random Forest Pipeline
rf_pipeline = Pipeline([
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])
# Leakage-safe Random Forest Cross-Validation
rf_cv_scores = cross_val_score(
    rf_pipeline,
    X_train,
    Y_train,
    cv=5,
    scoring="neg_mean_absolute_error"
)

rf_cv_mae = -rf_cv_scores

print("\nRandom Forest Pipeline CV MAE Scores:")
print(rf_cv_mae)

print("\nRandom Forest Mean CV MAE:")
print(rf_cv_mae.mean())

print("\nRandom Forest Standard Deviation:")
print(rf_cv_mae.std())

#Gradient Boosting Pipeline
gb_pipeline = Pipeline([
    ("model", GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42
    ))
])
# Leakage-safe Gradient Boosting Cross-Validation
gb_cv_scores = cross_val_score(
    gb_pipeline,
    X_train,
    Y_train,
    cv=5,
    scoring="neg_mean_absolute_error"
)

# Convert negative scores into positive MAE
gb_cv_mae = -gb_cv_scores

print("\nGradient Boosting Pipeline CV MAE Scores:")
print(gb_cv_mae)

print("\nGradient Boosting Mean CV MAE:")
print(gb_cv_mae.mean())

print("\nGradient Boosting Standard Deviation:")
print(gb_cv_mae.std())


dt_pipeline = Pipeline([
    ("model", DecisionTreeRegressor(
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ))
])
dt_cv_scores = cross_val_score(
    dt_pipeline,
    X_train,
    Y_train,
    cv=5,
    scoring="neg_mean_absolute_error"
)

dt_cv_mae = -dt_cv_scores

print("\nDecision Tree Pipeline CV MAE Scores:")
print(dt_cv_mae)

print("\nDecision Tree Mean CV MAE:")
print(dt_cv_mae.mean())

print("\nDecision Tree Standard Deviation:")
print(dt_cv_mae.std())

# Train the best Pipeline on the complete training dataset
rf_pipeline.fit(X_train, Y_train)

# Make predictions
rf_pipeline_test_pred = rf_pipeline.predict(X_test)

# Evaluate the model

rf_pipeline_test_mae = mean_absolute_error(
    Y_test, rf_pipeline_test_pred
)

rf_pipeline_test_rmse = np.sqrt(
    mean_squared_error(Y_test, rf_pipeline_test_pred)
)

rf_pipeline_test_r2 = r2_score(
    Y_test, rf_pipeline_test_pred
)

print("\nRandom Forest Pipeline Final Test Evaluation")
print("Test MAE:", rf_pipeline_test_mae)
print("Test RMSE:", rf_pipeline_test_rmse)
print("Test R2:", rf_pipeline_test_r2)

rf_tuning_pipeline = Pipeline([
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=1
    ))
])
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 20],
    "model__min_samples_split": [2, 10],
    "model__min_samples_leaf": [1, 4]
}
grid_search = GridSearchCV(
    estimator=rf_tuning_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train, Y_train)

print("\nBest Hyperparameters:")
print(grid_search.best_params_)

print("\nBest CV MAE:")
print(-grid_search.best_score_)

print("\nBest Model:")
print(grid_search.best_estimator_)

best_rf_model = grid_search.best_estimator_

grid_test_predictions = best_rf_model.predict(X_test)

grid_test_mae = mean_absolute_error(
    Y_test, grid_test_predictions
)

grid_test_rmse = np.sqrt(
    mean_squared_error(Y_test, grid_test_predictions)
)

grid_test_r2 = r2_score(
    Y_test, grid_test_predictions
)

print("\nGridSearchCV Random Forest Test Evaluation")
print("Test MAE:", grid_test_mae)
print("Test RMSE:", grid_test_rmse)
print("Test R2:", grid_test_r2)

param_distributions = {
    "model__n_estimators": [100, 200, 300, 400],
    "model__max_depth": [10, 20, 30, None],
    "model__min_samples_split": [2, 5, 10, 15],
    "model__min_samples_leaf": [1, 2, 4, 6]
}
random_search = RandomizedSearchCV(
    estimator=rf_tuning_pipeline,
    param_distributions=param_distributions,
    n_iter=10,
    cv=5,
    scoring="neg_mean_absolute_error",
    random_state=42,
    n_jobs=-1,
    verbose=2
)
random_search.fit(X_train, Y_train)
print("\nRandomizedSearchCV Best Hyperparameters:")
print(random_search.best_params_)

print("\nRandomizedSearchCV Best CV MAE:")
print(-random_search.best_score_)

print("\nRandomizedSearchCV Best Model:")
print(random_search.best_estimator_)

# Get the best RandomizedSearchCV model
best_random_model = random_search.best_estimator_

# Predict on test data
random_test_predictions = best_random_model.predict(X_test)

# Calculate metrics
random_test_mae = mean_absolute_error(
    Y_test, random_test_predictions
)

random_test_rmse = np.sqrt(
    mean_squared_error(Y_test, random_test_predictions)
)

random_test_r2 = r2_score(
    Y_test, random_test_predictions
)

print("\nRandomizedSearchCV Test Evaluation")
print("Test MAE:", random_test_mae)
print("Test RMSE:", random_test_rmse)
print("Test R2:", random_test_r2)

#create linear Regression model
model = LinearRegression()

#Train the model
model.fit(X_train_scaled,Y_train)
print("Linear Regression model trained successfully!")

#Display model parameters
print("\nIntercept:",model.intercept_)
print("\nCoefficients:",model.coef_)

#Generate predictions
Y_pred = model.predict(X_test_scaled)
print("\nFirst 5 predictions:",Y_pred[:5])
print("\nfirst 5 actual values:",Y_test.iloc[:5])

results=pd.DataFrame({
    "Actual":Y_test,
    "Predicted":Y_pred
})
results["Residuals"]=(
    results["Actual"]-results["Predicted"]
)
print("\nHighest predictions:")
print(results.nlargest(5,"Predicted")
      )


#MAE
mae = mean_absolute_error(Y_test, Y_pred)
#MSE
mse = mean_squared_error(Y_test, Y_pred)
#RMSE
rmse = np.sqrt(mse)
#r2
r2=r2_score(Y_test, Y_pred)



# Decision Tree Regression

tree_model = DecisionTreeRegressor(
    random_state=42
)

# Train the model
tree_model.fit(X_train_scaled, Y_train)

print("\nDecision Tree trained successfully!")

# Make predictions
tree_pred = tree_model.predict(X_test_scaled)

# Evaluate model
tree_mae = mean_absolute_error(Y_test, tree_pred)

tree_mse = mean_squared_error(Y_test, tree_pred)

tree_rmse = np.sqrt(tree_mse)

tree_r2 = r2_score(Y_test, tree_pred)

print("\nDecision Tree Evaluation")

print("MAE:", tree_mae)
print("MSE:", tree_mse)
print("RMSE:", tree_rmse)
print("R2 Score:", tree_r2)

#Display Evalution results
print("\nModel Evalution Results:")
print(mae,
      mse,
      rmse,
      r2)
print("\nMAE in dollers:$",mae*100000)
print("\nRMSE in dollers:$",rmse*100000)

# Training predictions
tree_train_pred = tree_model.predict(X_train_scaled)

# Training evaluation
train_mae = mean_absolute_error(
    Y_train,
    tree_train_pred
)

train_r2 = r2_score(
    Y_train,
    tree_train_pred
)

# Testing evaluation
test_mae = mean_absolute_error(
    Y_test,
    tree_pred
)

test_r2 = r2_score(
    Y_test,
    tree_pred
)

print("\nDecision Tree - Overfitting Analysis")

print("Training MAE:", train_mae)
print("Testing MAE:", test_mae)

print("Training R2:", train_r2)
print("Testing R2:", test_r2)

# Decision Tree with controlled complexity

tree_model_tuned = DecisionTreeRegressor(
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

# Train
tree_model_tuned.fit(X_train_scaled, Y_train)

# Predictions
tuned_train_pred = tree_model_tuned.predict(X_train_scaled)
tuned_test_pred = tree_model_tuned.predict(X_test_scaled)

# Evaluation
print("\nTuned Decision Tree Evaluation")

print(
    "Training MAE:",
    mean_absolute_error(Y_train, tuned_train_pred)
)

print(
    "Testing MAE:",
    mean_absolute_error(Y_test, tuned_test_pred)
)

print(
    "Training R2:",
    r2_score(Y_train, tuned_train_pred)
)

print(
    "Testing R2:",
    r2_score(Y_test, tuned_test_pred)
)

# Random Forest Regression

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the model
rf_model.fit(X_train_scaled, Y_train)

print("\nRandom Forest trained successfully!")

# Predictions
rf_train_pred = rf_model.predict(X_train_scaled)
rf_test_pred = rf_model.predict(X_test_scaled)

# Evaluation
print("\nRandom Forest Evaluation")

print(
    "Training MAE:",
    mean_absolute_error(Y_train, rf_train_pred)
)

print(
    "Testing MAE:",
    mean_absolute_error(Y_test, rf_test_pred)
)

print(
    "Training R2:",
    r2_score(Y_train, rf_train_pred)
)

print(
    "Testing R2:",
    r2_score(Y_test, rf_test_pred)
)

# Tuned Random Forest

rf_model_tuned = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)

# Train
rf_model_tuned.fit(X_train_scaled, Y_train)

# Predictions
rf_train_tuned = rf_model_tuned.predict(X_train_scaled)
rf_test_tuned = rf_model_tuned.predict(X_test_scaled)

# Evaluation
print("\nTuned Random Forest Evaluation")

print("Training MAE:",
      mean_absolute_error(Y_train, rf_train_tuned))

print("Testing MAE:",
      mean_absolute_error(Y_test, rf_test_tuned))

print("Training R2:",
      r2_score(Y_train, rf_train_tuned))

print("Testing R2:",
      r2_score(Y_test, rf_test_tuned))

#Gradient Boosting Regression
gb_model=GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    subsample=1.0,
    random_state=42
)
#Train the model
gb_model.fit(X_train_scaled,Y_train)
#Make predictions
gb_train_pred=gb_model.predict(X_train_scaled)
gb_test_pred=gb_model.predict(X_test_scaled)
print("\nGradient Boosting Evaluation")

#Evaluate the model

print("Training MAE:",
      mean_absolute_error(Y_train, gb_train_pred))

print("Testing MAE:",
      mean_absolute_error(Y_test, gb_test_pred))

print("Training R2:",
      r2_score(Y_train, gb_train_pred))

print("Testing R2:",
      r2_score(Y_test, gb_test_pred))

#Tuned Gradient Boosting Model

gb_model_tuned= GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    random_state=42
)
#Training
gb_model_tuned.fit(X_train_scaled,Y_train)
#Predictions
gb_train_tuned=gb_model_tuned.predict(X_train_scaled)
gb_test_tuned=gb_model_tuned.predict(X_test_scaled)

#Evaluation
print("\n Tuned Gradient Boosting Evaluation")

print("Training MAE:",
      mean_absolute_error(Y_train, gb_train_tuned))

print("Testing MAE:",
      mean_absolute_error(Y_test, gb_test_tuned))

print("Training R2:",
      r2_score(Y_train, gb_train_tuned))

print("Testing R2:",
      r2_score(Y_test, gb_test_tuned))

#Cross validation
rf_cv_scores=cross_val_score(
    rf_model,
    X_train_scaled,
    Y_train,
    cv=5,
    scoring="neg_mean_absolute_error"
)
print("Cross-Validation MAE Scores:",-rf_cv_scores)
print("Mean CV MAE:",-rf_cv_scores.mean())
print("Standard Deviation:",rf_cv_scores.std())

models={
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42,
    ),

}
for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train_scaled,
        Y_train,
        cv=5,
        scoring="neg_mean_absolute_error"
    )

    print("\n" + "=" * 40)
    print(f"MODEL: {name}")
    print("=" * 40)

    print("CV MAE Scores:", -scores)
    print("Mean CV MAE:", -scores.mean())
    print("Standard Deviation:", scores.std())



# Inspect the observation with the highest prediction

outlier_index = 1979

print("\nOriginal feature values:")
print(X.loc[outlier_index])

print("\nScaled feature values:")
print(
    pd.Series(
        X_train_scaled.mean(axis=0),
        index=X.columns
    )
)
# Get the position of row 1979 in the test dataset
position = X_test.index.get_loc(outlier_index)

print("\nScaled values for row 1979:")
print(
    pd.Series(
        X_test_scaled[position],
        index=X.columns
    )
)
plt.figure(figsize=(8,6))
plt.scatter(Y_test,Y_pred,alpha=0.3)
plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Values")
plt.title("Actual vs Predicted - Linear Regression")

#Perfect prediction reference line
plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()],
    linestyle="--"
)

plt.tight_layout()
plt.show()


#Residual
residuals= Y_test-Y_pred
plt.figure(figsize=(8,6))
plt.scatter(Y_pred, residuals, alpha=0.3)
plt.axhline(y=0,linestyle="--")
plt.xlabel("Predicted House Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.tight_layout()
plt.show()



feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRandom Forest Feature Importance:")
print(feature_importance)

plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()

# Save the best GridSearchCV model in the project root
best_model = grid_search.best_estimator_

MODEL_PATH = Path(__file__).resolve().parent.parent / "best_house_price_model.pkl"

joblib.dump(best_model, MODEL_PATH)

print("Model saved successfully!")