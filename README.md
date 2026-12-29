# Aircraft Equipment Fault Detection

> Academic predictive-maintenance prototype | Python · scikit-learn · Streamlit

**Verified evidence:** 29 unit tests passed; saved SVM reproduced 95.8% accuracy and 0.899 F1 on the committed preprocessed test set. These results do not establish operational aircraft safety.

> Academic machine learning project undertaken during the HAL Helicopter Division internship. Original project attribution: Ullas T; guide Jagadesh G (as documented in the original README). Original collaborative contribution records are preserved in the [archived Git history](https://github.com/Ullas08/aircraft-equipment-fault-detection/tree/archive/original-history-2026-12-29). The current main branch is a consolidated project snapshot; it should not be interpreted as evidence of sole authorship.

## 1. Problem statement
Unexpected equipment faults can disrupt aircraft operations. This project explores how machine learning can classify potentially faulty equipment from sensor telemetry and support predictive maintenance research. It is an educational prototype, not an aviation-certified diagnostic system.

## 2. Dataset and objective
The pipeline supports a reproducible synthetic dataset of 5,000 records and an optional NASA C-MAPSS dataset workflow. The goal is to compare six classifiers, select a candidate by F1 score, evaluate performance, and display predictions in an interactive dashboard. The original target F1 was at least 0.90.

## 3. Methodology
1. Generate synthetic sensor data or load the optional C-MAPSS data.
2. Preprocess data using imputation, IQR capping, scaling, SMOTE and feature selection, as documented in the pipeline.
3. Tune six classification models with five-fold GridSearchCV using F1 as the scoring metric.
4. Evaluate models on the test set, generate evaluation charts, and save the selected model.
5. Present predictions and visualizations through Streamlit.

### Project workflow

```mermaid
flowchart LR
    A["Synthetic sensor telemetry"] --> B["Preprocess and split"]
    B --> C["Compare six classifiers"]
    C --> D["Select and evaluate model"]
    D --> E["Saved model and metrics"]
    E --> F["Streamlit dashboard"]
```

## 4. Technologies
Python, NumPy, pandas, scikit-learn, XGBoost, imbalanced-learn (SMOTE), Streamlit and pytest.

| Algorithm | Key hyperparameters |
| --- | --- |
| Logistic regression | C |
| Decision tree | max_depth, min_samples_split |
| Random forest | n_estimators, max_depth |
| Support vector machine | C, kernel, gamma |
| K-nearest neighbours | n_neighbors, metric |
| XGBoost | n_estimators, learning_rate, max_depth |

## 5. Implementation and reproducibility
Clone the repository and run the following from the project directory:

```bash
git clone https://github.com/Ullas08/aircraft-equipment-fault-detection.git
cd aircraft-equipment-fault-detection/aircraft-fault-detection
python -m venv venv
# Linux / macOS
source venv/bin/activate
# Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/run_pipeline.py --dataset synthetic
streamlit run app/app.py
```

The original project provides a dashboard at [Live Demo](https://hal-project-ullast.streamlit.app/). Deployment availability has not been independently tested in this documentation update.

For the optional NASA workflow, obtain C-MAPSS from the [NASA Prognostics Data Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository), extract `train_FD001.txt` into `data/raw/`, then run `python src/run_pipeline.py --dataset cmapss`.

Run the included test suite with `pytest tests/ -v`. The local test run is documented below.

## 6. Results
The committed [metrics table](aircraft-fault-detection/reports/metrics_table.csv) records the following evaluation results (the CSV does not identify the dataset or run configuration):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVM | 0.9580 | 0.8990 | 0.8990 | 0.8990 | 0.9754 |
| XGBoost | 0.9540 | 0.8857 | 0.8942 | 0.8900 | 0.9719 |
| Random forest | 0.9530 | 0.8966 | 0.8750 | 0.8856 | 0.9739 |
| KNN | 0.9380 | 0.8318 | 0.8798 | 0.8551 | 0.9510 |
| Decision tree | 0.8900 | 0.7076 | 0.8029 | 0.7523 | 0.8560 |
| Logistic regression | 0.8310 | 0.5627 | 0.8413 | 0.6744 | 0.9023 |

SVM has the highest recorded F1 (0.899), narrowly below the 0.90 target, and its ROC-AUC (0.9754) exceeds the original 0.92 target. Performance and latency targets must be independently re-evaluated before drawing deployment conclusions.

### Recorded dashboard and evaluation plots

<img src="aircraft-fault-detection/reports/dashboard_screenshot.png" alt="Recorded predictive-maintenance dashboard" width="800">

| Confusion matrices | ROC curves |
| --- | --- |
| ![Confusion matrices](aircraft-fault-detection/reports/confusion_matrices.png) | ![ROC curves](aircraft-fault-detection/reports/roc_curves.png) |

Additional saved figures: [precision-recall curve](aircraft-fault-detection/reports/pr_curve.png) and [feature importance](aircraft-fault-detection/reports/feature_importance.png).

### Local verification (29 December 2026)
- Ran `pytest tests/ -q`: **29 passed**, 10 warnings.
- Streamlit dashboard startup passed.
- Re-ran the saved SVM against the committed preprocessed test set (1,000 rows, 208 faults): accuracy 0.9580, precision 0.8990, recall 0.8990, F1 0.8990, ROC-AUC 0.9754. These match the recorded metrics to four decimal places.
- Tested using Python 3.12, scikit-learn 1.8.0, Streamlit 1.60.0 and pytest 9.2.0. The saved estimator was serialized under scikit-learn 1.7.2; the run emitted a version warning, so matching the original version is preferable for reproduction. No new model training or independent operational dataset evaluation was performed.

## 7. Limitations and next steps
- Synthetic training and evaluation data do not establish real-world aircraft fault detection performance.
- Reproduce saved metrics with documented dataset provenance, split strategy and random seeds; verify preprocessing and resampling are isolated from the test set.
- Check performance on unseen equipment and assess false negatives, calibration and model drift.
- Independently verify dashboard latency and validate performance on additional datasets. This prototype is not intended for operational or safety-critical use.

## 8. Repository structure

| Directory | Contents |
| --- | --- |
| `aircraft-fault-detection/src/` | Dataset generation, preprocessing, model training, evaluation and pipeline orchestration |
| `aircraft-fault-detection/data/` | Dataset files |
| `aircraft-fault-detection/models/` | Serialized model artifacts |
| `aircraft-fault-detection/app/` | Streamlit dashboard |
| `aircraft-fault-detection/tests/` | Tests |
| `aircraft-fault-detection/reports/` | Evaluation metrics and screenshots |

## 9. References
- Saxena, A. et al. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.* IEEE PHM Conference.
- Jardine, A. K. et al. (2006). *A review on machinery diagnostics and prognostics.* Mechanical Systems and Signal Processing, 20(7).
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2825–2830.
- Chawla, N. V. et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR, 16, 321–357.
- [NASA Prognostics Data Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)

## License
[MIT](LICENSE)
