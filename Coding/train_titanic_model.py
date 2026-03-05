import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load the Titanic dataset
data_path = "data/titanic1.csv"
df = pd.read_csv(data_path)

# Define target column
target_column = "Survived"

# Separate features (X) and target (y)
X = df.drop(columns=[target_column])
y = df[target_column]

# Drop identifier / high-cardinality columns that are not very helpful for prediction
columns_to_drop = ["PassengerId", "Name", "Ticket", "Cabin"]
for col in columns_to_drop:
    if col in X.columns:
        X = X.drop(columns=[col])

# Identify numeric and categorical feature columns
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

# Preprocessing for numeric features: impute missing values, then scale
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

# Preprocessing for categorical features: impute missing values, then one‑hot encode
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

# ColumnTransformer to apply the right transformations to each column type
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# Classifier with class_weight='balanced' to handle class imbalance
classifier = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)

# Full pipeline: preprocessing -> feature selection -> classifier
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("feature_selection", SelectPercentile(score_func=f_classif, percentile=80)),
        ("classifier", classifier),
    ]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("Training data shape:", X_train.shape)
print("Test data shape:", X_test.shape)

# Fit the pipeline on the training data
model.fit(X_train, y_train)

# Evaluate on the test data
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy on test set: {accuracy:.3f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the trained pipeline to a .pkl file
model_path = "titanic_model.pkl"
joblib.dump(model, model_path)
print(f"\nSaved trained model pipeline to: {model_path}")

