# Experiment Log – APS Failure Detection

## Experimental Setup

- Training dataset: 60,000 records.
- Testing dataset: 16,000 records.
- Original input features: 170.
- Retained features: 169.
- Validation method: Stratified 5-Fold Cross-Validation.
- Random seed: 42.
- Preprocessing: Median imputation, constant feature removal, and standardization.

## Experiment 1: Baseline and Model Comparison

**Objective:** Compare five classification algorithms against a baseline classifier.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.9833 | 0 | 0 | 0 | 0.5000 |
| KNN | 0.9901 | 0.8120 | 0.527 | 0.6390 | 0.9139 |
| Naive Bayes | 0.9637 | 0.2999 | 0.877 | 0.4467 | 0.9559 |
| Decision Tree | 0.9900 | 0.7046 | 0.687 | 0.6956 | 0.8411 |
| Random Forest | 0.9938 | 0.9170 | 0.688 | 0.7858 | 0.9847 |
| Logistic Regression | 0.9914 | 0.8007 | 0.643 | 0.7131 | 0.9655 |

**Conclusion:** Random Forest achieved the highest F1-score and ROC-AUC. The baseline achieved high accuracy but failed to detect any APS failures, demonstrating why accuracy alone is misleading for imbalanced datasets.

## Experiment 2: KNN From Scratch

**Objective:** Verify the correctness of the manually implemented KNN algorithm using NumPy.

| Metric | Manual KNN | Scikit-learn KNN |
|---|---:|---:|
| Accuracy | 0.9860 | 0.9860 |
| F1-Score | 0.3636 | 0.3636 |
| Prediction Agreement | 100% | 100% |

**Conclusion:** Both implementations produced identical predictions on the selected validation subset.

## Experiment 3: Feature Scaling

**Objective:** Investigate the effect of feature scaling on KNN.

| Configuration | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Without Scaling | 0.9874 | 0.431 | 0.5321 | 0.8997 |
| With Scaling | 0.9901 | 0.527 | 0.6390 | 0.9139 |

**Conclusion:** Standardization improved KNN performance because distance calculations are sensitive to differences in feature scales.

## Experiment 4: Feature Selection

**Objective:** Compare all retained features with 50 selected features using SelectKBest.

| Configuration | Recall | F1 | ROC-AUC | Mean Scoring Time (s) |
|---|---:|---:|---:|---:|
| 169 Features | 0.527 | 0.6390 | 0.9139 | 20.8530 |
| 50 Features | 0.572 | 0.6682 | 0.9280 | 12.4548 |

**Conclusion:** Feature selection improved KNN performance and reduced mean scoring time by approximately 40.27%. However, preprocessing and fitting time increased.

## Experiment 5: Hyperparameter Tuning

**Objective:** Investigate the effect of maximum tree depth on Decision Tree performance.

| Maximum Depth | Training F1 | Validation F1 |
|---|---:|---:|
| 1 | 0.0000 | 0.0000 |
| 3 | 0.6063 | 0.5928 |
| 5 | 0.7439 | 0.6541 |
| 10 | 0.8959 | 0.7064 |
| 15 | 0.9483 | 0.7004 |
| 20 | 0.9731 | 0.7130 |
| Unlimited | 1.0000 | 0.6956 |

**Conclusion:** A maximum depth of 20 achieved the highest validation F1-score among the tested configurations. Depth 1 demonstrated underfitting, while unlimited depth demonstrated overfitting. The selected depth still showed a considerable training-validation performance gap.

## Experiment 6: Cost-Sensitive Evaluation

**Objective:** Compare models using the cost of classification errors.

Cost function:

Total Cost = 10 × FP + 500 × FN

| Model | Validation Cost |
|---|---:|
| Baseline | 500,000 |
| KNN | 237,720 |
| Naive Bayes | 82,060 |
| Decision Tree | 159,380 |
| Random Forest | 156,620 |
| Logistic Regression | 180,100 |
| KNN with Feature Selection | 215,400 |
| Tuned Decision Tree | 157,930 |

**Conclusion:** Naive Bayes achieved the lowest cost using default classification decisions. However, further threshold optimization was necessary.

## Experiment 7: Threshold Optimization

**Objective:** Select a classification threshold that minimizes the total validation cost.

| Model | Selected Threshold | Validation Cost |
|---|---:|---:|
| Random Forest | 0.05 | 39,720 |
| Logistic Regression | 0.01 | 65,130 |
| KNN with Feature Selection | 0.01 | 77,630 |
| Naive Bayes | 0.11 | 81,180 |
| KNN | 0.01 | 90,910 |
| Tuned Decision Tree | 0.01 | 138,130 |
| Decision Tree | 0.01 | 159,380 |

**Conclusion:** Random Forest with a threshold of 0.05 achieved the lowest evaluated validation cost. Its recall increased to 95.8%, while precision decreased.

Threshold selection was performed using out-of-fold predictions from the training dataset. These results were used for model selection rather than independent final evaluation.

## Experiment 8: Robustness Testing

**Objective:** Evaluate model sensitivity to missing values, noise, and distribution shifts.

| Condition | Recall | F1 | Total Cost |
|---|---:|---:|---:|
| Clean Validation Data | 0.975 | 0.4930 | 6,460 |
| Missing Values 5% | 0.980 | 0.4400 | 6,950 |
| Missing Values 10% | 0.985 | 0.3948 | 7,510 |
| Missing Values 20% | 0.985 | 0.3370 | 9,220 |
| Noise 5% | 0.990 | 0.0887 | 41,690 |
| Noise 10% | 0.990 | 0.0561 | 67,580 |
| Noise 20% | 1.000 | 0.0374 | 103,030 |
| Distribution Shift 10% | 0.975 | 0.4779 | 6,710 |
| Distribution Shift 20% | 0.975 | 0.4610 | 7,010 |
| Distribution Shift 30% | 0.980 | 0.4429 | 6,890 |

**Conclusion:** The model showed relatively good resistance to the tested missing-value and distribution-shift conditions. However, noise significantly increased false positives and classification costs.

The noise magnitude was based on feature standard deviations, which may be influenced by extreme values. Therefore, these experiments represent synthetic stress tests rather than confirmed real-world sensor conditions.

## Experiment 9: Final Test Evaluation

**Objective:** Evaluate the selected Random Forest model on the independent held-out testing dataset.

Selected threshold: 0.05.

| Metric | Result |
|---|---:|
| Accuracy | 97.13% |
| Precision | 44.79% |
| Recall | 97.33% |
| F1-Score | 61.34% |
| ROC-AUC | Approximately 0.99 |
| True Negative | 15,175 |
| False Positive | 450 |
| False Negative | 10 |
| True Positive | 365 |
| Total Cost | 9,500 |
| Baseline Cost | 187,500 |
| Cost Reduction | 94.93% |

**Conclusion:** The final model detected 365 out of 375 actual APS failures and reduced the classification cost by 94.93% compared with the baseline. No further model tuning was performed using the test dataset.

## Unsuccessful Experiments and Limitations

- The baseline failed to identify APS failures despite its high accuracy.
- KNN without scaling achieved lower classification performance.
- A shallow Decision Tree demonstrated underfitting.
- An unrestricted Decision Tree demonstrated overfitting.
- High sensor noise caused a substantial increase in false positives.
- Lower classification thresholds improved recall but reduced precision.

## Final Decision

Random Forest with a classification threshold of 0.05 was selected for deployment in the Streamlit application because it achieved the lowest evaluated validation cost while maintaining high recall.

The system is intended to support maintenance decisions rather than replace professional inspection.