# Power System Load Type Classification

A Jupyter notebook that classifies the `Load_Type` of a power system as `Light_Load`, `Medium_Load`, or `Maximum_Load` from historical electricity consumption data.

## Features

- **Strict feature compliance**: Uses only the features listed in the brief (`Usage_kWh`, lagging/leading reactive power, `CO2`, `NSM`) plus features derived from the timestamp
- **Time-aware validation**: `TimeSeriesSplit` for cross-validation, the last calendar month held out as the test set
- **Data cleaning baked in**: NSM is recomputed from the timestamp where the source file's value disagrees, missing rows are dropped, power-factor columns (not in the brief) are excluded
- **Multi-model comparison**: Logistic regression, random forest, and gradient boosting are all compared on the same folds before the winner is evaluated
- **Imbalance-aware metrics**: Macro and weighted precision/recall/F1 alongside accuracy, since `Light_Load` dominates
- **Self-contained**: One notebook that runs end-to-end given the CSV

## Tech Stack

- **Notebook**: Jupyter
- **Data**: pandas, numpy
- **ML**: scikit-learn (LogisticRegression, RandomForestClassifier, GradientBoostingClassifier, TimeSeriesSplit, StandardScaler, Pipeline, metrics)
- **Plotting**: matplotlib, seaborn

## Results

When the notebook runs end-to-end, it prints:

- Cross-validation macro-F1 (mean and standard deviation) for each candidate model on the training portion
- A final metrics block on the last-month holdout: accuracy, macro precision/recall/F1, weighted precision/recall/F1
- A per-class breakdown via `classification_report`
- A confusion matrix plot
- A feature-importance plot for the winning model

Run the notebook to see the numbers on your copy of the data. The model selection step picks whichever candidate has the highest macro-F1 across the five time-series folds, so the winner can change if you re-run with different data or settings.

## Getting Started

### Prerequisites

- Python 3.10+
- The dataset CSV with these columns:
  - `Date_Time` (or `date`, or `Date`)
  - `Usage_kWh`
  - `Lagging_Current_Reactive.Power_kVarh`
  - `Leading_Current_Reactive_Power_kVarh`
  - `CO2(tCO2)`
  - `NSM`
  - `Load_Type`

### Installation

##### Clone the repository
```bash
git clone git@github.com:codegeek004/Electricity-Load-Predictor.git 
cd power-load-classification
```

##### Create virtual environment
```bash
python -m venv venv
source venv/bin/activate
```

##### Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

##### Point the notebook at your data
Open the notebook and set `DATA_PATH` in the imports cell to the path of your CSV:
```python
DATA_PATH = "load_data.csv"
```

##### Run the notebook
```bash
jupyter notebook load_type_classification.ipynb
```
Then "Run All" from the Kernel menu, or run cells one by one to follow the analysis.

## Architecture & System Design

### Project Structure

```
project/
├── load_type_classification.ipynb   --> Main notebook, all analysis and models
├── README.md
├── load_data.csv                    --> Input dataset (not committed)
└── requirements.txt
```

The notebook is the entire deliverable. It loads the CSV, cleans it, runs EDA, engineers features, splits the data temporally, compares models with time-series cross-validation, and evaluates the winner on the last month.

### How the notebook is organized

1. **Imports & configuration**: One place to update `DATA_PATH` and the random seed
2. **Load the data**: Read the CSV and surface a clear error if the file is missing
3. **Normalize column names**: Rename source columns to consistent snake_case so the rest of the notebook is robust to capitalization, punctuation, and spacing variations in headers
4. **Initial exploration**: Shape, dtypes, missing values, summary statistics
5. **Data cleaning**: Parse the timestamp, drop power-factor columns (not in the brief), recompute NSM from the timestamp, drop rows missing any of the brief's features
6. **Exploratory data analysis**: Target distribution, per-class boxplots of every numeric feature, correlation heatmap, load-type composition by hour of day
7. **Feature engineering**: Calendar features (`hour`, `day_of_week`, `month`, `day_of_year`, `is_weekend`) and reactive-power summaries (`total_reactive`, `reactive_ratio`)
8. **Train/test split**: Last calendar month held out as the test set
9. **Model selection**: Three model families compared with `TimeSeriesSplit(n_splits=5)` on macro-F1
10. **Final evaluation**: Train the winner on all training data, evaluate on the held-out month, report all metrics plus a confusion matrix
11. **Feature importance**: Tree-based importance for tree winners, maximum coefficient magnitude (across classes) for the linear winner
12. **Conclusion**: A summary table mapping each item in the brief to where it lives in the notebook, plus suggestions for further work

### Validation strategy

```
                      |<-- training data -->|<-- test (held out) -->|
chronological order:  Jan, Feb, ..., second-last month,   last month

For model selection:
  TimeSeriesSplit folds on the training data only
  fold 1: train on Jan,        validate on Feb
  fold 2: train on Jan + Feb,  validate on Mar
  ...
  test (last month) is never touched until step 9
```

### Why `TimeSeriesSplit`?

Random k-fold leaks future information into training folds, which produces optimistic cross-validation scores that don't generalize to the held-out last month. `TimeSeriesSplit` only ever validates on folds that are strictly later than the training data, matching how the model would be used in production.

### Why recompute NSM?

The source file's `NSM` column has many rows that disagree with their own timestamp. For example, a row at `00:45` has NSM = 8070 instead of 2700. The timestamp is the source of truth, so the notebook recomputes NSM as `hour * 3600 + minute * 60 + second` and uses the clean value. The number of inconsistent rows is reported during cleaning so you can see the scale of the problem.

### Why drop the power-factor columns?

The brief lists six features and doesn't include the lagging/leading power-factor columns. Keeping them in the model would technically violate the spec, even if they happen to be informative. Strict adherence to the brief is the safer call for an assignment.

### Why macro-F1 for model selection?

The class distribution is imbalanced: `Light_Load` dominates. Accuracy alone can be misleading: a model that always predicts the majority class gets a high score while being useless on the other two classes. Macro-F1 weights all three classes equally, forcing the selected model to do reasonably well on the rare classes too. The notebook still reports accuracy and weighted metrics in the final evaluation table so you can see both views.

## Reproducing the results

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook load_type_classification.ipynb
```

Then Run All from the Kernel menu. The notebook is self-contained: all results print inline and plots render inline.

## Acknowledgements

- [scikit-learn](https://scikit-learn.org): Models, splits, and metrics
- [pandas](https://pandas.pydata.org): Data manipulation
- [matplotlib](https://matplotlib.org): Plotting
- [seaborn](https://seaborn.pydata.org): Statistical plotting
- [Steel Industry Energy Consumption dataset](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption): Source data described in the brief
