import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("D:\\projects\\-loan_approval_prediction\\loan_approval_data.csv")

# Fix missing values in Income
if "Income" in df.columns:
    df["Income"] = df["Income"].fillna(df["Income"].median())

# Fix missing values in Employment_Type
if "Employment_Type" in df.columns:
    df["Employment_Type"] = df["Employment_Type"].fillna(df["Employment_Type"].mode()[0])

# Fill any remaining NaN values in numeric columns
df = df.fillna(df.median(numeric_only=True))

le = LabelEncoder()
if "Employment_Type" in df.columns:
    df["Employment_Type"] = le.fit_transform(df["Employment_Type"])

X = df.drop("Loan_Approved", axis=1)
y = df["Loan_Approved"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train.shape, X_test.shape
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))