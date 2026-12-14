# What Drives How Much a Cat Sleeps?

An end-to-end analysis of 725 cats: data cleaning, exploratory analysis, hypothesis testing, and a comparison of regression models that predict daily sleep time.

## Headline findings

- **Age is the main driver of sleep.** Kittens and cats aged 7+ sleep about 17–18 hours a day, while cats aged 2–6 sleep about 14–15 (one-way ANOVA, F = 65.2, p < 0.001). Age is also the most important feature in every model.
- **Sleep is only partly predictable.** The best models (CatBoost and gradient boosting) explain about 55% of the variation in sleep on held-out data. Linear regression explains about 14% because it can't fit the U-shaped age curve.
- **An apparent fur-colour effect is really a breed effect.** Play time differs by fur colour overall, but the difference disappears when colour is compared within each breed.

## Data

The [It's Raining Cats](https://www.kaggle.com/datasets/joannanplkrk/its-raining-cats) dataset on Kaggle, a deliberately messy survey with 1,103 rows and 17 columns: breed, age, sex, body length, weight, fur colour and pattern, eye colour, indoor/outdoor status, food preference, country, owner play time and sleep time.

## Questions

1. How does body length change with age?
2. Does fur colour affect sleep or play time?
3. How does age affect sleep?
4. How well can sleep time be predicted from a cat's other attributes?

## 0. Cleaning

I removed rows with no breed, negative ages, or missing values, leaving 725 cats. I then standardized labels the survey spelled several ways: "Ankora" and "Angorra" became Angora; "My coon" and "Maine loon" became Maine coon; "rack doll" and "wrack doll" became Ragdoll. I also fixed free-text countries ("my country" had Toronto's coordinates, so it became Canada). Without this step, a model would treat misspellings as separate breeds.

Notebook: [`01_data_cleaning.ipynb`](01_data_cleaning.ipynb)

## 1. Age vs. body length

![Body length by age](figs/age_body_length.png)

- Across individual cats, body length rises with age: **Pearson r = 0.39, p < 0.001** (Spearman ρ = 0.39). The relationship holds within every breed (r = 0.41–0.66).
- Length grows quickly in the first two years, levels off, and dips after about age 9.
- Correlating the smoothed averages in the chart instead of the individual cats would inflate r to 0.60, so the test uses every cat.

Notebook: [`02_age_and_body_length.ipynb`](02_age_and_body_length.ipynb)

## 2. Fur colour vs. sleep and play

![Play time and sleep by fur colour](figs/fur_colour.png)

- **Play time:** differs by fur colour overall (Kruskal–Wallis H = 29.3, p < 0.001). But colour is tied to breed: seal appears only in Ragdolls, and most white cats are Angoras. Within each breed, colour has no significant effect on play time (p = 0.13–0.39). The difference comes from breed, not colour.
- **Sleep:** statistically significant (H = 14.0, p = 0.007), but the gap between the highest and lowest colour group is only about 1 hour.

Notebook: [`03_fur_colour_tests.ipynb`](03_fur_colour_tests.ipynb)

## 3. Age vs. sleep

![Average sleep by age](figs/age_sleep.png)

- Sleep follows a **U-shape**: highest for kittens and older cats, lowest for cats aged 2–6.
- One-way ANOVA across age groups: **F = 65.2, p < 0.001**. A Kruskal–Wallis test agrees.
- Ages 10 and 11 have only 5 cats and 1 cat, so those bars are not reliable.

Notebook: [`04_age_and_sleep.ipynb`](04_age_and_sleep.ipynb)

## 4. Predicting sleep time

Target: `Sleep_time_hours`. Features: every other column, with categoricals one-hot encoded (or handled natively by CatBoost).

**Evaluation design**
- One fixed 80/20 train/test split shared by every model. The 145-cat test set is used only once, at the end.
- 5-fold cross-validation on the training set to compare models.
- CatBoost chooses its number of trees by early stopping on a validation set taken from the training data, never the test set.

| Model | CV R² (± std) | Test R² | Test RMSE (hours) |
|---|---|---|---|
| Baseline (predict the mean) | −0.01 | 0.00 | 2.65 |
| Linear regression | 0.08 (± 0.04) | 0.14 | 2.46 |
| Random forest | 0.50 (± 0.11) | 0.53 | 1.83 |
| Gradient boosting | 0.48 (± 0.10) | 0.56 | 1.76 |
| **CatBoost** | **0.50 (± 0.07)** | **0.57** | **1.74** |

![Feature importance and predictions](figs/model_results.png)

- The tree models clearly beat linear regression because they can fit the U-shaped age effect, and a straight line can't capture "high, then low, then high again."
- The three tree models are within cross-validation noise of each other; CatBoost is the most stable across folds.
- Age accounts for about 63% of CatBoost's feature importance.

Notebook: [`05_sleep_prediction_models.ipynb`](05_sleep_prediction_models.ipynb)

## Limitations

- Roughly half the variation in sleep is unexplained. Features that likely matter, such as activity level and health, aren't in the data.
- With 725 cats, model scores shift noticeably between cross-validation folds (about ±0.1 R²).
- Several categories are small (lilac fur has 4 cats; ages 10–11 have 6), so results for those groups are not reliable.
- The dataset is a survey built for cleaning practice, so the findings describe this sample, not cats in general.

## Tools

Python (pandas, NumPy, SciPy, scikit-learn, CatBoost), Matplotlib and Seaborn, Jupyter.

## How to run

1. Download `cat_breeds_dirty.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/joannanplkrk/its-raining-cats). You need a free Kaggle account.
2. Put it in this folder, then run:

```bash
pip install -r requirements.txt
jupyter notebook
```

3. Run the notebooks in order, starting with `01_data_cleaning.ipynb`, which creates `cleaned_data.csv`.
