import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("arete_orders.csv")
features = ["distance_km", "items", "peak_hour"]
X, y = data[features], data["late"]
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42)
print("Split sizes:", len(X_train), len(X_val), len(X_test))
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
base_score = accuracy_score(y_val, baseline.predict(X_val))
model = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("classify", LogisticRegression(max_iter=1000, random_state=42))
])
model.fit(X_train, y_train)
score = accuracy_score(y_val, model.predict(X_val))
# Deliberately INVALID experiment: a field only available after delivery.
leak_train = data.loc[X_train.index, ["delivered_after_deadline"]]
leak_val = data.loc[X_val.index, ["delivered_after_deadline"]]
leaky = DecisionTreeClassifier(max_depth=1, random_state=42)
leaky.fit(leak_train, y_train)
leak_score = accuracy_score(y_val, leaky.predict(leak_val))
print(f"Baseline validation accuracy: {base_score:.3f}")
print(f"Safe pipeline validation accuracy: {score:.3f}")
print(f"INVALID leaked validation accuracy: {leak_score:.3f}")
print("Test set remains untouched. Do not select models using test results.")
