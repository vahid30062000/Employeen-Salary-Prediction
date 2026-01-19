# ===============================
# 1. Import Libraries
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression

# ===============================
# 2. Load Dataset
# ===============================
df = pd.read_csv("adult.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# ===============================
# 3. Basic Data Understanding
# ===============================
print("\nData Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Replace '?' with NaN (Adult dataset specific)
df.replace('?', np.nan, inplace=True)

# ===============================
# 4. Handle Missing Values
# ===============================
# Drop rows with missing values (simple & effective for this dataset)
df.dropna(inplace=True)

print("\nAfter Cleaning Shape:", df.shape)

# ===============================
# 5. Target Encoding
# ===============================
df['income'] = df['income'].map({'<=50K': 0, '>50K': 1})

# ===============================
# 6. Feature–Target Split
# ===============================
X = df.drop('income', axis=1)
y = df['income']

# Identify categorical & numerical features
categorical_features = X.select_dtypes(include=['object']).columns
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns

print("\nCategorical Features:", categorical_features)
print("Numerical Features:", numerical_features)

# ===============================
# 7. Preprocessing Pipeline
# ===============================
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# ===============================
# 8. Train–Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===============================
# 9. Model Pipeline
# ===============================
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# ===============================
# 10. Train Model
# ===============================
model.fit(X_train, y_train)

# ===============================
# 11. Predictions
# ===============================
y_pred = model.predict(X_test)

# ===============================
# 12. Evaluation
# ===============================
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
