# Planetary Defense Analytics

Machine learning on NASA's Small-Body Database (958,524 asteroids) to answer three questions:

1. Is an asteroid potentially hazardous?
2. How big is it?
3. Which orbit group does it belong to?

**Live app:** https://planetary-defense-analytics-dpzmunttpvideriytweo9c.streamlit.app/

## Results

All three cases are complete. Cases 1 and 2 compare three models each. The best model was chosen on
validation data, and the scores below are from a separate test set.

| Case | Best model | Result |
|---|---|---|
| 1. Classification: hazardous or not (`pha`) | XGBoost | Recall 93.7%, precision 33.3%, F1 49.1%, accuracy 99.6% |
| 2. Regression: diameter in km | Random Forest | R² 0.986, MAE 0.41 km, RMSE 1.18 km |
| 3. Clustering: orbit groups | K-Means, k = 4 | Silhouette 0.29 |

- **Case 1:** only 0.22% of asteroids are hazardous, so recall matters more than accuracy. Class
  weights handle the imbalance. `moid`, `moid_ld`, `q`, `neo` and `class` are not used because they
  give away the answer.
- **Case 2:** tree models cannot predict sizes larger than those they were trained on. So the model
  starts from the standard astronomy formula, `1329 / sqrt(albedo) * 10^(-H/5)`, and learns a
  correction to it.
- **Case 3:** k = 2 has a higher silhouette score (0.72), but it only separates near-Earth asteroids
  from everything else. k = 4 gives near-Earth asteroids, distant objects, and the inner and outer
  main belt.

## Known limits

- About 2 in 3 hazard alerts are false alarms. The alert level is set low on purpose, to miss fewer
  hazardous asteroids.
- If the albedo is unknown, the predicted diameter is only a rough estimate.
- A few very large asteroids were studied while improving the diameter model, and some were in the
  test set. The Case 2 scores may therefore be slightly optimistic.

## Run the app

Tested with Python 3.10.

```
pip install -r requirements.txt
streamlit run app.py
```

## Run the notebooks

1. Install the extra packages: `pip install notebook seaborn mlflow pyarrow`
2. Download the [dataset](https://drive.google.com/file/d/1yiXEPQl7zGZ592AJT4Hm4cp3oW406dxV/view?usp=sharing)
   (458 MB) and save it as `data/raw/dataset.csv`.
3. Run the notebooks in order, from 01 to 05.

To see the logged experiments, run `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Project structure

| Path | Contents |
|---|---|
| `app.py` | Streamlit app with SHAP explanations |
| `notebooks/01_data_cleaning.ipynb` | Missing values, duplicates, impossible values |
| `notebooks/02_eda.ipynb` | Charts, correlations, outliers |
| `notebooks/03_classification.ipynb` | Case 1 |
| `notebooks/04_regression.ipynb` | Case 2 |
| `notebooks/05_clustering.ipynb` | Case 3 |
| `models/` | The three saved models |
| `reports/` | Score tables for every model tried |
