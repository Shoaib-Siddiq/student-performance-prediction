# Student performance prediction

How many failing grades can a model detect without seeing earlier grades? This project compares random forests with linear models on the [UCI Student Performance dataset](https://archive.ics.uci.edu/ml/datasets/student+performance) from Cortez and Silva (2008).

## What accuracy hides

The random forest classified **81.8%** of the 77 test records correctly. It also missed **12 of 16 failures**. Predicting a pass every time would already get 61 of 77 records right.

| Failure probability threshold | Failures detected | Failures missed | False alarms |
| --- | ---: | ---: | ---: |
| 0.50, default | 4 / 16 | 12 | 2 |
| 0.35, selected on training folds | 6 / 16 | 10 | 5 |

The [threshold experiment](src/threshold_eval.py) maximized failure-class F1 using five-fold predictions on the training data. The lower threshold caught two more failures and raised three more false alarms. This is a retrospective comparison on a previously inspected split. The results do not establish which interventions would help a student.

[Threshold counts](reports/threshold_eval.json) · [Classification report](reports/classification_report.txt) · [Confusion matrix](images/confusion_matrix.png)

## Run the demo

From the repository root with Python 3.12, start the Streamlit app using the bundled classifier.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Choose a sample profile in the sidebar and click **Predict**. The app shows the pass/fail prediction and estimated pass probability. Grade regression is a separate experiment in the notebook.

## Data and model comparison

The [data loader](src/data.py) joins math and Portuguese records on 13 shared attributes, producing 382 matched rows. The target is the rounded mean of the two final grades. A grade of 10 or more counts as a pass. The features exclude both previous grades and use the math record for remaining non-key attributes. Matching on attributes can introduce ambiguity because the files lack a unique shared student ID.

| Classifier | Accuracy | Pass precision | Pass recall | Pass F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random forest | 81.8% | 83.1% | 96.7% | 0.894 | 0.704 |
| Logistic regression | 76.6% | 80.3% | 93.4% | 0.864 | 0.661 |

| Grade prediction | R² | RMSE | Mean absolute error |
| --- | ---: | ---: | ---: |
| Random forest | 0.34 | 2.77 | 2.03 |
| Linear regression | 0.09 | 3.26 | 2.45 |

![Actual and predicted final grades for the random forest](images/regression_actual_vs_predicted.png)

[Saved metrics](reports/metrics.json) · [Feature importance](images/feature_importance.png) · [Notebook](notebooks/01-eda-and-modeling.ipynb)

## Reproduce

The [training script](src/models.py) writes fitted models, charts and metrics. The last command reruns the threshold comparison.

```sh
python -m unittest discover -s tests
python src/models.py
python -m src.threshold_eval
```
