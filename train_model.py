import pandas as pd
import numpy as np
import pickle
import json
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split, cross_val_score, KFold

# ── Configuration ─────────────────────────────────────────────────────────────
USE_REAL_DATA = True
DATASET_PATH  = "Sleep_health_and_lifestyle_dataset.csv"
RANDOM_STATE  = 42
# ──────────────────────────────────────────────────────────────────────────────

FEATURES = [
    "Age", "Sleep Duration", "Physical Activity Level",
    "Stress Level", "Heart Rate", "Daily Steps",
    "Systolic BP", "Diastolic BP",
    "Gender_enc", "Occupation_enc", "BMI_enc",
]

TARGET = "Quality of Sleep"


# ── Data loading / generation ──────────────────────────────────────────────────

def load_real_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Parse blood pressure column "120/80" → two columns
    if "Blood Pressure" in df.columns:
        bp = df["Blood Pressure"].str.split("/", expand=True).astype(float)
        df["Systolic BP"]  = bp[0]
        df["Diastolic BP"] = bp[1]
    return df


def generate_synthetic_data(n: int = 600) -> pd.DataFrame:
    """Generates realistic synthetic sleep data."""
    np.random.seed(RANDOM_STATE)

    occupations = [
        "Nurse", "Doctor", "Engineer", "Lawyer", "Teacher",
        "Accountant", "Salesperson", "Software Engineer", "Scientist", "Manager",
    ]
    bmi_cats = ["Normal", "Normal Weight", "Overweight", "Obese"]
    genders   = ["Male", "Female"]

    age        = np.random.randint(27, 60, n)
    gender     = np.random.choice(genders, n)
    occupation = np.random.choice(occupations, n)
    sleep_dur  = np.round(np.random.uniform(5.5, 9.0, n), 1)
    activity   = np.random.randint(15, 100, n)
    stress     = np.random.randint(2, 10, n)
    bmi_cat    = np.random.choice(bmi_cats, n)
    heart_rate = np.random.randint(62, 90, n)
    daily_steps = np.random.randint(2000, 12000, n)
    systolic   = np.random.randint(110, 145, n)
    diastolic  = np.random.randint(70, 95, n)

    quality = (
        sleep_dur  * 0.90
        + activity * 0.015
        - stress   * 0.35
        - (heart_rate - 70) * 0.04
        + daily_steps       * 0.00012
        + np.where(np.isin(bmi_cat, ["Normal", "Normal Weight"]), 0.4, -0.2)
        + np.where(np.isin(occupation, ["Doctor", "Scientist", "Engineer"]), 0.15, 0)
        + np.random.normal(0, 0.35, n)
    )
    quality = np.clip(np.round(quality), 4, 9).astype(int)

    return pd.DataFrame({
        "Gender": gender, "Age": age, "Occupation": occupation,
        "Sleep Duration": sleep_dur, "Physical Activity Level": activity,
        "Stress Level": stress, "BMI Category": bmi_cat,
        "Heart Rate": heart_rate, "Daily Steps": daily_steps,
        "Systolic BP": systolic, "Diastolic BP": diastolic,
        TARGET: quality,
    })


# ── Preprocessing ──────────────────────────────────────────────────────────────

def encode_features(df: pd.DataFrame):
    le_gender = LabelEncoder()
    le_occ    = LabelEncoder()
    le_bmi    = LabelEncoder()

    df = df.copy()
    df["Gender_enc"]     = le_gender.fit_transform(df["Gender"])
    df["Occupation_enc"] = le_occ.fit_transform(df["Occupation"])
    df["BMI_enc"]        = le_bmi.fit_transform(df["BMI Category"])

    encoders = {
        "gender":     le_gender.classes_.tolist(),
        "occupation": le_occ.classes_.tolist(),
        "bmi":        le_bmi.classes_.tolist(),
    }
    return df, encoders


# ── Training ───────────────────────────────────────────────────────────────────

def train(df: pd.DataFrame, encoders: dict):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # ── Updated Hyperparameters ──
    model = GradientBoostingRegressor(
        n_estimators=100,       
        learning_rate=0.05,     # Increased slightly for better convergence
        max_depth=3,            # Increased to give the trees a bit more logic
        min_samples_leaf=10,    # Adjusted to match the new depth
        max_features='sqrt',    
        subsample=0.8,          # Increased to give each tree more data, improving stability
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    # Evaluation
    preds      = model.predict(X_test)
    mae        = mean_absolute_error(y_test, preds)
    rmse       = mean_squared_error(y_test, preds) ** 0.5
    r2         = r2_score(y_test, preds)
    
    # ── Shuffled Cross-Validation ──
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores  = cross_val_score(model, X, y, cv=kf, scoring="r2")

    print("\n── Model Evaluation ─────────────────────────────")
    print(f"  MAE  : {mae:.3f}")
    print(f"  RMSE : {rmse:.3f}")
    print(f"  R²   : {r2:.3f}")
    print(f"  CV R²: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print("─────────────────────────────────────────────────\n")

    # Feature importances
    print("── Feature importances ──────────────────────────")
    for feat, imp in sorted(
        zip(FEATURES, model.feature_importances_), key=lambda x: -x[1]
    ):
        bar = "█" * int(imp * 60)
        print(f"  {feat:<30} {bar} {imp:.3f}")
    print()

    return model


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    if USE_REAL_DATA:
        df = load_real_data(DATASET_PATH)
        print(f"  Loaded real dataset: {len(df)} rows")
    else:
        df = generate_synthetic_data(600)
        print(f"  Generated synthetic dataset: {len(df)} rows")

    print("Encoding features...")
    df, encoders = encode_features(df)

    print("Training model...")
    model = train(df, encoders)

    # Save
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("encoders.json", "w") as f:
        json.dump(encoders, f, indent=2)

    print("Saved: model.pkl, encoders.json")
    print("\nAll done! Run the app with:  streamlit run app.py\n")


if __name__ == "__main__":
    main()
