import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def load_data(filepath="data/ai4i2020.csv"):
  df = pd.read_csv(filepath)
  rename_map = {
      "Air temperature [K]": "air_temp_k",
      "Process temperature [K]": "process_temp_k",
      "Rotational speed [rpm]": "rotational_speed_rpm",
      "Torque [Nm]": "torque_nm",
      "Tool wear [min]": "tool_wear_min",
  }
  df = df.rename(columns=rename_map)
  features = list(rename_map.values())
  X = df[features]
  y = df["Machine failure"]
  return X, y


def train_model(X_train, y_train, max_depth=None, n_estimators=300):
  model = RandomForestClassifier(
      n_estimators=n_estimators, max_depth=max_depth, random_state=42
  )
  model.fit(X_train, y_train)
  return model


def main():
  X, y = load_data()
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, stratify=y, random_state=42
  )

  model = train_model(X_train, y_train, max_depth=None, n_estimators=300)
  preds = model.predict(X_test)

  acc = float(accuracy_score(y_test, preds))
  f1 = float(f1_score(y_test, preds))

  joblib.dump(model, "model.joblib")

  metrics = {"accuracy": acc, "f1_score": f1}
  with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

  print(f"Training selesai. Accuracy: {acc:.4f}, F1 Score: {f1:.4f}")


if __name__ == "__main__":
  main()
