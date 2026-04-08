# 🌙 Sleep Quality Predictor

A machine learning app that predicts your sleep quality score (1–10) based on your lifestyle habits.

Built with **scikit-learn** (Gradient Boosting) + **Streamlit**.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train_model.py
```
This generates `model.pkl` and `encoders.json` in the same folder.

### 3. Launch the app
```bash
streamlit run app.py
```
Open your browser at **http://localhost:8501**

---

## Project Structure

```
sleep_predictor/
├── app.py              ← Streamlit UI
├── train_model.py      ← Model training script
├── requirements.txt    ← Python dependencies
├── README.md
├── model.pkl           ← Generated after training
└── encoders.json       ← Generated after training
```

---

## Data Set

1. Go to [Kaggle — Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)
2. Download `Sleep_health_and_lifestyle_dataset.csv`
3. Place it in this folder

---

## Input Features

| Feature | Description |
|---|---|
| Sleep duration | Hours of sleep per night |
| Stress level | Self-rated 1–10 |
| Physical activity | Minutes of exercise per day |
| Daily steps | Steps walked per day |
| Resting heart rate | Beats per minute |
| Blood pressure | Systolic / Diastolic |
| Age | Years |
| Gender | Male / Female |
| BMI category | Normal / Overweight / Obese |
| Occupation | Job role |

---

