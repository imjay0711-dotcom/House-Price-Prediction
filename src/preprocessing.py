import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#Load dataset
housing = fetch_california_housing(as_frame=True)
df=housing.frame
#separate input features and target
X=df.drop("MedHouseVal", axis=1)
Y=df["MedHouseVal"]
#Train_test_split
X_train, X_test, Y_train, Y_test= train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)
# Display dataset shapes
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", Y_train.shape)
print("Testing target:", Y_test.shape)

#feature scaling
#create standardScalar object
scalar = StandardScaler()
#Fit and Transform training data
X_train_scaled = scalar.fit_transform(X_train)
#transform testing data
X_test_scaled = scalar.transform(X_test)
#Display Results
print("Original Training Data:")
print(X_train.head())
print("\nScaled Training Data:")
print(X_train_scaled[:5])
print("\nTraing Shape:",X_train_scaled.shape)
print("Testing shape:", X_test_scaled.shape)
print("\nTraing Mean:")
print(X_train_scaled.mean(axis=0))
print("\nTraining Standard Deviation:")
print(X_train_scaled.std(axis=0))

#Display information
print("Input Features (X):")
print(X.head())
print("\nTarget variables (Y):")
print(Y.head())

print("\nX shape:",X.shape)
print("Y shape:", Y.shape)

#Check Missing Values
print("Missing values:")
print(X.isnull().sum())

#Check Duplicate records
print("\nDupliacted Rows:")
print(X.duplicated().sum())

#check data types
print("\nFeature data types:")
print(X.dtypes)

#return processed datasets
def get_processed_data():
    return(
        X_train_scaled,
        X_test_scaled,
        Y_train,
        Y_test,
        X_test,
        X_train
    )