# What drives the price of a used cars?
- **Developed By:** `Vandana Goyal`
- **Date:** `Dec 06,2026`

For this project we got about 427,000 used car listings from Craigslist to figure out what drives the asking price, and then built a model that estimates a fair listing price. The assignment is worked on keeping differnt back grounds of users in mind that includes user-car dealers, buyer and maket analysts.

- **Notebook:** `pused_car_price_analysis.ipynb`
- **Data:** `vehicles.csv` from the [Craigslist Cars & Trucks dataset on Kaggle](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data/data)

## The question

Given what we know about a vehicle (age, mileage, make, model, condition, fuel, transmission and so on), what should its asking price be? The other important questions could be:

- Which features matter most for price?
- How much does price drop as a car gets older or racks up miles?
- Can the model spot listings that look overpriced or underpriced?

## The data

The file has 426,880 listings and 18 columns. The target is `price`. Everything else is a possible predictor. `id` and `VIN` are just identifiers, so they are not included in the data analysis and model trainings.

The raw data was not in the useable state by many regression models, so cleaning and data preprations is done as model prepossesing step.

- Removed duplicate listings based on ids.
- Kept prices between $500 and $100,000. There were around 25,000 listings priced at $0 and a few in the millions, and they made model score in negative.
- Dropped cars older than 1990 as the influential factors keep on changing that drives market prices.
- Removed odometer readings above 300,000 miles to deal with outliers.
- Created an `age` column (2026 minus the model year) to generate numeric fields to understand the correlations with prices and odometer readings.
- Filled missing values inside the pipeline: median for numbers, most common value for categories.

## How I modeled it

The data is split into training and test sets so test score calculated from listings the model never saw. Imputing, scaling and one-hot encoding all sit inside a scikit-learn pipeline, which keeps the test data from leaking into the preprocessing.

Three models are worked:

1. **Linear regression** on just odometer and age, as a simple baseline.
2. **Ridge regression** on all features, with grid search over alpha and 5-fold cross-validation.
3. **Lasso regression** on all features, to see whether dropping some features would help.

## Results

| Model | Test R² (Model Score)| Test MAE | Test RMSE |
|---|---:|---:|---:|
| Linear regression (odometer + age) | 0.354| 8585.021 | 11504.630 |
| Ridge (alpha = 0.2) | 0.788 | 4108.531| 6627.828 |
| Lasso (alpha = 1.0) | 0.698 | 5199.034 | 7867.787 |

Ridge came out on top. Grid search picked alpha = 0.2, and 5-fold cross-validation gave a mean R² of about [fill in] with a standard deviation of [fill in], so the score is stable across different slices of the data. In plain terms, the model explains roughly [fill in]% of the variation in asking prices, and a typical prediction is off by about $[fill in].

Lasso did worse than Ridge, which tells me most of the features carry at least a little useful information, so shrinking them all toward zero works better than throwing some away.

## Conclusion

This analysis shows that machine learning can give used-car dealers a consistent, data-driven starting point for pricing. Ridge Regression performed best of the three models I tested, so its estimates are the ones we would use. Dealers and buyers can both lean on them alongside their own market knowledge and negotiation, to make better pricing and inventory decisions.

The model has limits. It predicts what sellers are asking, not what cars actually sell for. The dataset is also a single snapshot of listings, with no transaction dates and no way to follow an individual vehicle over time. Because of that, we couldn't forecast prices over time or measure how a car depreciates. Adding actual sale prices, transaction dates, and vehicle history would make both of those possible, and would likely improve the price estimates too.

## Citation 
1. Used (https://scikit-learn.org/stable/api/index.html) url to take reference of APIs.
2. Read nore about the dataset from url https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data/data 
3. Used LLM models to rephrase the text, correct the grammer in write-ups and syntax error corrections. 
