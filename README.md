# Fuel Efficiency Prediction

A deep learning project that predicts vehicle fuel efficiency using an Artificial Neural Network (ANN) based on vehicle specifications.

## Dataset

- Source: UCI Auto MPG Dataset
- Records: 398 vehicles
- Model years: 1970–1982
- Target variable: MPG (Miles per Gallon)

[Dataset Source](https://archive.ics.uci.edu/dataset/9/auto+mpg)

## Methodology

- Exploratory Data Analysis (EDA)
- Missing Value Imputation
- One-Hot Encoding
- Feature Scaling (StandardScaler)
- Machine Learning Model Comparison
- Artificial Neural Network (ANN)
- Model Evaluation

## Model Performance

| Metric | Score |
|--------|------:|
| R² | 0.9152 |
| RMSE | 2.1350 |
| MAE | 1.6513 |

## Streamlit Application

An interactive web application that predicts fuel efficiency in MPG and L/100 km based on vehicle specifications.

[Launch Live Application](https://fuel-efficiency-prediction-onder.streamlit.app)

![Application Preview](prediction.png)

## Installation

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Technologies

Python, Pandas, NumPy, Scikit-learn, TensorFlow, Keras, Streamlit.

## Limitations

The model is trained on historical vehicle data.
Missing horsepower values were imputed before the
train-test split, introducing a potential data leakage risk.

## Author

**Önder Coşkun | Data Scientist**
