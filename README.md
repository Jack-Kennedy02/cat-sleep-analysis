# What Drives How Much a Cat Sleeps?

An end-to-end analysis of a 725-cat dataset: exploratory analysis, hypothesis testing, and a comparison of regression models that predict daily sleep time.

**Headline findings**
- **Age is the main driver of sleep.** Kittens and senior cats sleep the most and adult cats the least (one-way ANOVA, F = 65.2, p < 0.001). Age was also the top feature in every model.
- **Age and body length move together, up to a point.** Length grows with age (Pearson r = 0.60, p < 0.001) and then falls off after about age 9.
- **Sleep time is only partly predictable.** The best model (CatBoost) explains about 56% of the variance in sleep. A plain linear regression explains about 7%, which points to non-linear effects such as the U-shaped age curve.

## Data

[Cat dataset on Kaggle](https://www.kaggle.com/datasets/joannanplkrk/its-raining-cats) (725 cats, 17 columns): one row per cat, with breed, age, sex, body length, weight, fur colour and pattern, eye colour, indoor/outdoor status, food preference, country, play time and sleep time.

## Questions

1. How does body length change with age?
2. Does fur colour affect sleep or play time?
3. How does age affect sleep?
4. How well can sleep time be predicted from a cat's other attributes?

## 1. Age vs. body length

I averaged body length by age and smoothed the curve with a 3-point rolling mean to reduce noise.

![Body length vs. age (smoothed)](https://github.com/user-attachments/assets/375be131-a36c-4427-837e-5e0bfdeb35b7)

- Pearson correlation: **r = 0.60, p < 0.001**, a moderate positive relationship.
- Length rises through early adulthood, peaks at about 60 cm on average, and declines after about age 9, possibly from muscle loss or reduced flexibility in older cats.

Notebooks: [`Visulizing_Kitties.ipynb`](Visulizing_Kitties.ipynb), [`Statistical_Kitties.ipynb`](Statistical_Kitties.ipynb)

## 2. Fur colour vs. sleep and play

![Average play and sleep time by fur colour](https://github.com/user-attachments/assets/87182742-6284-47ad-b555-a49be9f7ae93)

- **Sleep:** a Kruskal–Wallis test shows a statistically significant difference across fur colours (H = 14.0, p = 0.007). The differences in average hours are small, though, so this is more likely a quirk of the sample than a meaningful effect.
- **Play time:** the test was inconclusive (the ANOVA returned no valid result), so I can't draw a conclusion here yet. See *Limitations*.

Notebook: [`Secoond_Visualizing_Kitties.ipynb`](Secoond_Visualizing_Kitties.ipynb)

## 3. Age vs. sleep

![Average sleep by age](https://github.com/user-attachments/assets/aacbd826-7088-4eba-ac23-0c269fc7c409)

- Sleep follows a **U-shape**: highest for kittens and seniors, lowest for adults.
- One-way ANOVA across age groups: **F = 65.2, p < 0.001**.

Notebook: [`Third_Visualizing_Kitties.ipynb`](Third_Visualizing_Kitties.ipynb)

## 4. Predicting sleep time

Target: `Sleep_time_hours`. Features: all other columns, with categoricals one-hot encoded (or handled natively by CatBoost).

| Model | Test MSE | Test R² |
|---|---|---|
| Linear regression | 6.55 | 0.07 |
| Random forest (100 trees) | 3.18 | 0.49 |
| Gradient boosting (100 trees) | 2.98 | 0.53 |
| **CatBoost** | 3.07 | **0.56** |

The tree-based models clearly beat linear regression, which fits the U-shaped age effect: a straight line can't capture "high, then low, then high again."

![CatBoost feature importance](https://github.com/user-attachments/assets/2d824ff5-0fae-4466-a7d3-65cd0f0dc641)

*CatBoost feature importance. Age dominates.*

Notebook: [`Kitty_Sleep_Predictor.ipynb`](Kitty_Sleep_Predictor.ipynb)

## Limitations and next steps

- **Model comparison isn't fully apples-to-apples.** The models used different train/test splits (70/30 vs. 80/20), which is why CatBoost has the highest R² but not the lowest MSE. Next step: one fixed split plus 5-fold cross-validation for all models.
- **CatBoost's early stopping used the test set** as its validation set, which slightly inflates its score. A separate validation split would fix this.
- **The correlation was computed on smoothed, age-averaged values,** which inflates r compared with using individual cats.
- **The play-time test needs rechecking.** The ANOVA result suggests a data issue (for example, missing or constant values) in that column.
- **About 44% of the variance in sleep is unexplained.** Features like activity level or health status, which aren't in the data, probably matter.

## Tools

Python (pandas, NumPy, SciPy, scikit-learn, CatBoost), Matplotlib and Seaborn, Jupyter.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

The notebooks download the dataset with `kagglehub`, which needs a free Kaggle account and API token.
