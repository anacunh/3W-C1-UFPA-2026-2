# 3W 2.0 — Individual Study C1
## Comprehensive Technical Report

**Course:** Special Topics in Artificial Intelligence
**Study:** Comparative evaluation of machine learning and deep learning for multiclass oil-well event classification
**Dataset:** 3W 2.0.0
**Experimental partition:** V5
**Random seed:** 42

This document consolidates the computational evidence from Notebooks 01–06. It supports the final academic course report but does not replace bibliographic verification, visual review and final academic writing.

## 1. Executive summary

The study evaluated 147,490 reserved windows from 8 wells. The selected ML ensemble achieved 25.22% Macro F1, while the selected CNN1D achieved 14.68%. The observed difference favored ML by 10.54 percentage points.

The initial hypothesis of superior DL performance was not supported under the investigated conditions. Complementary analyses identified differences in calibration, generalization, sensor attribution and perturbation sensitivity. The evidence supports explanatory hypotheses but does not establish a complete causal explanation.

## 2. Research objectives and experimental methodology

| component | description |
| --- | --- |
| Research problem | Multiclass classification of normal and undesirable operational conditions in oil wells using the 3W 2.0 dataset. |
| Research objective | Compare machine learning and deep learning in predictive performance, generalization, computational efficiency, explainability and sensor robustness. |
| Research hypothesis | Temporal deep learning representations may provide advantages over statistical feature-based machine learning. |
| Dataset | 3W 2.0.0. |
| Experimental partition | Frozen partition V5 with well-based separation and seed 42. |
| Validation | Development-set cross-validation with well-based grouping. The exact fold composition is preserved in T03 and the original experimental documentation. |
| Reserved test | 147,490 windows from 8 wells and 437 represented files. |
| Eligible classes | 0, 2, 4, 8, 102, 107, 108, 109 |
| Windowing | 100 observations per window with a stride of 50 observations. |
| Input eligibility | Minimum of two complete sensor channels according to the frozen preprocessing protocol. |
| Sensor channels | P-TPT, T-TPT, P-ANULAR, P-JUS-CKGL, P-MON-CKP |
| Missing values | Nonfinite input values are replaced using frozen development-set sensor medians. |
| Machine learning representation | 60 statistical attributes: 12 features for each of the five sensor channels. |
| Statistical features | Mean, standard deviation, minimum, maximum, median, 10th percentile, 90th percentile, interquartile range, amplitude, root mean square, slope and mean absolute difference. |
| Deep learning representation | Temporal windows containing 100 observations and five sensor channels, standardized with frozen development parameters. |
| Machine learning candidates | Random Forest, Extra Trees, XGBoost and ensemble configurations. Complete rankings and comparisons are preserved in T05 and T06. |
| Deep learning candidates | CNN1D, GRU, Transformer and ensemble configurations. Complete rankings and architecture records are preserved in T07, T08 and T09. |
| Selected machine learning configuration | SoftVoting_sqrt_inverse |
| Selected deep learning configuration | CNN1D_uniform |
| Primary metric | Macro F1 calculated over the eight eligible classes, with zero assigned when class F1 is undefined. |
| Complementary metrics | Balanced accuracy, accuracy, weighted F1, class-specific precision, recall and F1. |
| Model selection | Development and cross-validation results only. No reserved-test model selection. |
| Explainable machine learning | TreeSHAP component attributions with normalized aggregation across ensemble members. |
| Explainable deep learning | Integrated Gradients for the true-class logit using a zero baseline in standardized input space. |
| Comparative explainability | Matched class-balanced sample of 800 reserved windows, 100 per eligible class. Normalized sensor profiles are compared descriptively. |
| Sensor robustness | Individual sensor replacement by its frozen development median across all eligible reserved windows, without retraining. |
| Temporal case studies | Four deterministically selected anomalous windows from four distinct wells, representing the four paired classification outcomes. |
| Performance diagnostics | Class support, instance diversity, sensor availability, reference deviations, confidence and calibration. |
| Statistical uncertainty | Paired cluster bootstrap by reserved well, supplemented by complete-class and leave-one-well-out sensitivity analyses. |
| Reproducibility | Frozen protocol, preprocessing parameters, trained models, reserved predictions, artifact manifests and SHA-256 checksums. |

## 3. Dataset and experimental design

## 3.1 Dataset, partition and preprocessing

### T01 — Experimental protocol

Source: `06_01_experimental_protocol.csv`

| parameter | value |
| --- | --- |
| Dataset | 3W 2.0.0 |
| Partition | V5 |
| Random seed | 42 |
| Reserved windows | 147490 |
| Reserved wells | 8 |
| Expected reserved files | 438 |
| Represented reserved files | 437 |
| Eligible classes | 0, 2, 4, 8, 102, 107, 108, 109 |
| Window size | 100 |
| Window stride | 50 |
| ML representation | 60 statistical features |
| DL representation | 100 x 5 temporal input |
| Primary evaluation metric | Macro F1 |
| Selected ML model | SoftVoting_sqrt_inverse |
| Selected DL model | CNN1D_uniform |

### T02 — Development class distribution

Source: `06_02_development_class_distribution.csv`

| label | windows | wells | instances | percentage |
| --- | --- | --- | --- | --- |
| 0 | 167677 | 31 | 412 | 43.405677 |
| 2 | 303 | 5 | 7 | 0.078436 |
| 4 | 25585 | 4 | 181 | 6.623057 |
| 8 | 1861 | 7 | 7 | 0.481747 |
| 102 | 1407 | 5 | 18 | 0.364223 |
| 107 | 128574 | 4 | 33 | 33.283286 |
| 108 | 57127 | 7 | 9 | 14.788171 |
| 109 | 3768 | 6 | 13 | 0.975403 |

### T03 — Cross validation distribution

Source: `06_03_cross_validation_distribution.csv`

| fold | label | train_windows | validation_windows | train_wells | validation_wells | train_pct | validation_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 125348 | 42329 | 20 | 11 | 47.179356 | 35.093435 |
| 1 | 2 | 283 | 20 | 3 | 2 | 0.106518 | 0.016581 |
| 1 | 4 | 20211 | 5374 | 3 | 1 | 7.607157 | 4.455388 |
| 1 | 8 | 1050 | 811 | 5 | 2 | 0.395206 | 0.672371 |
| 1 | 102 | 1246 | 161 | 3 | 2 | 0.468978 | 0.133479 |
| 1 | 107 | 75702 | 52872 | 3 | 1 | 28.493248 | 43.834254 |
| 1 | 108 | 38629 | 18498 | 5 | 2 | 14.539453 | 15.336020 |
| 1 | 109 | 3215 | 553 | 4 | 2 | 1.210084 | 0.458472 |
| 2 | 0 | 85118 | 82559 | 21 | 10 | 35.470711 | 56.417808 |
| 2 | 2 | 279 | 24 | 3 | 2 | 0.116266 | 0.016401 |
| 2 | 4 | 9747 | 15838 | 3 | 1 | 4.061808 | 10.823111 |
| 2 | 8 | 1174 | 687 | 5 | 2 | 0.489234 | 0.469471 |
| 2 | 102 | 1266 | 141 | 3 | 2 | 0.527573 | 0.096354 |
| 2 | 107 | 100500 | 28074 | 2 | 2 | 41.880759 | 19.184747 |
| 2 | 108 | 39718 | 17409 | 5 | 2 | 16.551442 | 11.896675 |
| 2 | 109 | 2165 | 1603 | 4 | 2 | 0.902207 | 1.095432 |
| 3 | 0 | 124888 | 42789 | 21 | 10 | 46.782767 | 35.851997 |
| 3 | 2 | 44 | 259 | 4 | 1 | 0.016482 | 0.217011 |
| 3 | 4 | 21212 | 4373 | 2 | 2 | 7.945968 | 3.664044 |
| 3 | 8 | 1498 | 363 | 4 | 3 | 0.561147 | 0.304150 |
| 3 | 102 | 302 | 1105 | 4 | 1 | 0.113129 | 0.925856 |
| 3 | 107 | 80946 | 47628 | 3 | 1 | 30.322192 | 39.906493 |
| 3 | 108 | 35907 | 21220 | 4 | 3 | 13.450682 | 17.779789 |
| 3 | 109 | 2156 | 1612 | 4 | 2 | 0.807633 | 1.350661 |

### T04 — Development sensor distribution

Source: `06_04_development_sensor_distribution.csv`

| sensor | finite_positions | minimum | p0_1 | p1 | p25 | median | p75 | p99 | p99_9 | maximum | mean | std | negative_positions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P-TPT | 32676352 | -17129300.000000 | -17129300.000000 | -8629852.000000 | 8612447.000000 | 9592750.000000 | 20819640.000000 | 37990900.000000 | 81709768.000000 | 2941989888.000000 | 15391760.970300 | 77901724.120800 | 1391100 |
| T-TPT | 32370315 | -33.750000 | -33.750000 | -33.750000 | 49.265591 | 105.717300 | 116.637497 | 118.237701 | 118.958900 | 119.606102 | 75.723858 | 46.831414 | 2240512 |
| P-ANULAR | 31114224 | -7658084.000000 | -5856377.000000 | -4321998.000000 | 8953976.000000 | 11770250.000000 | 21731220.000000 | 26058470.000000 | 26244200.000000 | 27449760.000000 | 14668263.304200 | 7219659.144210 | 752160 |
| P-JUS-CKGL | 28007386 | -64723.890625 | -43149.261719 | 3993.789062 | 11716650.000000 | 15281320.000000 | 18476310.000000 | 20357310.000000 | 20849310.000000 | 30465340.000000 | 13592887.232000 | 6335483.178380 | 42818 |
| P-MON-CKP | 29471040 | -237026.000000 | 43149.261719 | 145138.406250 | 1472783.000000 | 3307291.000000 | 4111202.000000 | 11886120.000000 | 17461737.660000 | 24747000.000000 | 3736483.700710 | 3096450.723420 | 8398 |

## 4. Machine learning development and selection

### T05 — Ml model ranking

Source: `06_05_ml_model_ranking.csv`

Complete table: 8 rows and 39 columns.
See the full CSV artifact at `final_consolidation/tables/06_05_ml_model_ranking.csv`.

### T06 — Ml model comparison

Source: `06_06_ml_model_comparison.csv`

Complete table: 6 rows and 40 columns.
See the full CSV artifact at `final_consolidation/tables/06_06_ml_model_comparison.csv`.

## 5. Deep learning development and selection

### T07 — Dl model ranking

Source: `06_07_dl_model_ranking.csv`

Complete table: 8 rows and 38 columns.
See the full CSV artifact at `final_consolidation/tables/06_07_dl_model_ranking.csv`.

### T08 — Dl architectures

Source: `06_08_dl_architectures.csv`

| architecture | trainable_parameters | parameter_size_mb | input_timesteps | input_channels | output_classes | verification_loss | gradient_norm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN1D | 43176 | 0.172704 | 100 | 5 | 8 | 2.232097 | 3.248441 |
| GRU | 47624 | 0.190496 | 100 | 5 | 8 | 2.112243 | 1.217755 |
| Transformer | 51368 | 0.205472 | 100 | 5 | 8 | 2.187108 | 1.662566 |

## 6. Reserved-test predictive evaluation

### T10 — Reserved test performance

Source: `06_10_reserved_test_performance.csv`

| approach | model | windows | macro_f1 | balanced_accuracy | accuracy | weighted_f1 | correct_predictions | incorrect_predictions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ML | SoftVoting_sqrt_inverse | 147490 | 0.252202 | 0.251348 | 0.526002 | 0.553621 | 77580 | 69910 |
| DL | CNN1D_uniform | 147490 | 0.146801 | 0.207965 | 0.445359 | 0.466689 | 65686 | 81804 |

### T11 — Final model comparison

Source: `06_11_final_model_comparison.csv`

| metric | ML | DL | ML_minus_DL_pp | DL_minus_ML_pp |
| --- | --- | --- | --- | --- |
| macro_f1 | 0.252202 | 0.146801 | 10.540118 | -10.540118 |
| balanced_accuracy | 0.251348 | 0.207965 | 4.338271 | -4.338271 |
| accuracy | 0.526002 | 0.445359 | 8.064276 | -8.064276 |
| weighted_f1 | 0.553621 | 0.466689 | 8.693149 | -8.693149 |

### T12 — Metric verification

Source: `06_12_metric_verification.csv`

| approach | metric | reference | recomputed | status |
| --- | --- | --- | --- | --- |
| ML | macro_f1 | 0.252202 | 0.252202 | PASS |
| ML | balanced_accuracy | 0.251348 | 0.251348 | PASS |
| ML | accuracy | 0.526002 | 0.526002 | PASS |
| ML | weighted_f1 |  | 0.553621 | Reference not available |
| DL | macro_f1 | 0.146801 | 0.146801 | PASS |
| DL | balanced_accuracy | 0.207965 | 0.207965 | PASS |
| DL | accuracy | 0.445359 | 0.445359 | PASS |
| DL | weighted_f1 |  | 0.466689 | Reference not available |

### T13 — Class specific metrics

Source: `06_13_class_specific_metrics.csv`

| approach | original_label | support | predicted_windows | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| ML | 0 | 102360 | 88379 | 0.716482 | 0.618621 | 0.663965 |
| ML | 2 | 106 | 70 | 0.171429 | 0.113208 | 0.136364 |
| ML | 4 | 22945 | 43557 | 0.080263 | 0.152364 | 0.105140 |
| ML | 8 | 941 | 518 | 0.044402 | 0.024442 | 0.031528 |
| ML | 102 | 342 | 439 | 0.341686 | 0.438596 | 0.384123 |
| ML | 107 | 4733 | 95 | 0.000000 | 0.000000 | 0.000000 |
| ML | 108 | 15940 | 14432 | 0.732885 | 0.663551 | 0.696497 |
| ML | 109 | 123 | 0 | 0.000000 | 0.000000 | 0.000000 |
| DL | 0 | 102360 | 76364 | 0.697907 | 0.520662 | 0.596394 |
| DL | 2 | 106 | 6 | 0.000000 | 0.000000 | 0.000000 |
| DL | 4 | 22945 | 27620 | 0.023208 | 0.027936 | 0.025354 |
| DL | 8 | 941 | 1945 | 0.045758 | 0.094580 | 0.061677 |
| DL | 102 | 342 | 4285 | 0.023571 | 0.295322 | 0.043657 |
| DL | 107 | 4733 | 1363 | 0.000000 | 0.000000 | 0.000000 |
| DL | 108 | 15940 | 35745 | 0.323402 | 0.725220 | 0.447325 |
| DL | 109 | 123 | 162 | 0.000000 | 0.000000 | 0.000000 |

### T14 — Confusion matrices

Source: `06_14_confusion_matrices.csv`

Complete table: 128 rows and 5 columns.
See the full CSV artifact at `final_consolidation/tables/06_14_confusion_matrices.csv`.

### T15 — Paired classification outcomes

Source: `06_15_paired_classification_outcomes.csv`

| paired_outcome | windows | fraction |
| --- | --- | --- |
| Both correct | 56661 | 0.384168 |
| ML only correct | 20919 | 0.141833 |
| DL only correct | 9025 | 0.061191 |
| Both incorrect | 60885 | 0.412808 |

## 7. Generalization and computational efficiency

### T16 — Validation test generalization

Source: `06_16_validation_test_generalization.csv`

| family | validation_macro_f1_mean | reserved_macro_f1 | test_minus_validation_pp |
| --- | --- | --- | --- |
| ML | 0.273400 | 0.252202 | -2.119795 |
| DL | 0.218580 | 0.146801 | -7.177913 |

### T17 — Well level performance

Source: `06_17_well_level_performance.csv`

| well_id | family | windows | supported_classes | macro_f1 | fixed_eight_macro_f1 | balanced_accuracy | accuracy | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WELL-00001 | ML | 40654 | 3 | 0.302824 | 0.113559 | 0.324893 | 0.832292 | 0.775756 |
| WELL-00001 | DL | 40654 | 3 | 0.241287 | 0.090482 | 0.221422 | 0.567226 | 0.618114 |
| WELL-00003 | ML | 9822 | 3 | 0.615127 | 0.230673 | 0.553172 | 0.973834 | 0.980544 |
| WELL-00003 | DL | 9822 | 3 | 0.337948 | 0.126731 | 0.388019 | 0.806251 | 0.869991 |
| WELL-00004 | ML | 7861 | 2 | 0.334479 | 0.083620 | 0.317846 | 0.458211 | 0.490033 |
| WELL-00004 | DL | 7861 | 2 | 0.095586 | 0.023897 | 0.052879 | 0.081542 | 0.147398 |
| WELL-00006 | ML | 46566 | 2 | 0.175959 | 0.043990 | 0.106766 | 0.195336 | 0.321929 |
| WELL-00006 | DL | 46566 | 2 | 0.239371 | 0.059843 | 0.166135 | 0.303956 | 0.437947 |
| WELL-00010 | ML | 16036 | 4 | 0.103657 | 0.051828 | 0.246060 | 0.260913 | 0.109914 |
| WELL-00010 | DL | 16036 | 4 | 0.046580 | 0.023290 | 0.096683 | 0.102519 | 0.049392 |
| WELL-00016 | ML | 1312 | 2 | 0.478737 | 0.119684 | 0.459209 | 0.832317 | 0.867712 |
| WELL-00016 | DL | 1312 | 2 | 0.454837 | 0.113709 | 0.417157 | 0.756098 | 0.824392 |
| WELL-00019 | ML | 22085 | 3 | 0.431162 | 0.161686 | 0.435818 | 0.616165 | 0.618972 |
| WELL-00019 | DL | 22085 | 3 | 0.500861 | 0.187823 | 0.499437 | 0.683314 | 0.700096 |
| WELL-00030 | ML | 3154 | 3 | 0.576886 | 0.216332 | 0.611629 | 0.823399 | 0.825525 |
| WELL-00030 | DL | 3154 | 3 | 0.533234 | 0.199963 | 0.553486 | 0.692771 | 0.737218 |

### T18 — Well paired comparison

Source: `06_18_well_paired_comparison.csv`

| well_id | DL | ML | DL_minus_ML_pp | higher_macro_f1 |
| --- | --- | --- | --- | --- |
| WELL-00001 | 0.241287 | 0.302824 | -6.153706 | ML |
| WELL-00003 | 0.337948 | 0.615127 | -27.717849 | ML |
| WELL-00004 | 0.095586 | 0.334479 | -23.889273 | ML |
| WELL-00006 | 0.239371 | 0.175959 | 6.341235 | DL |
| WELL-00010 | 0.046580 | 0.103657 | -5.707657 | ML |
| WELL-00016 | 0.454837 | 0.478737 | -2.390017 | ML |
| WELL-00019 | 0.500861 | 0.431162 | 6.969952 | DL |
| WELL-00030 | 0.533234 | 0.576886 | -4.365189 | ML |

### T19 — Inference cost

Source: `06_19_inference_cost.csv`

| model | device | windows | inference_seconds | preprocessing_seconds | ms_per_window |
| --- | --- | --- | --- | --- | --- |
| RandomForest | cpu | 147490 | 0.810588 | 0.000000 | 0.005496 |
| ExtraTrees | cpu | 147490 | 0.737447 | 0.000000 | 0.005000 |
| XGBoost | cpu | 147490 | 2.343728 | 0.000000 | 0.015891 |
| SoftVoting_sqrt_inverse | cpu | 147490 | 3.891762 | 8.410304 | 0.026387 |
| CNN1D_uniform | cpu | 147490 | 19.960475 | 1.792868 | 0.135334 |

## 8. Explainable artificial intelligence

### T20 — Shap feature importance

Source: `06_20_shap_feature_importance.csv`

| feature_index | feature | sensor | weighted_normalized_importance |
| --- | --- | --- | --- |
| 21 | T-TPT__rms | T-TPT | 0.054561 |
| 51 | P-MON-CKP__maximum | P-MON-CKP | 0.047045 |
| 14 | T-TPT__minimum | T-TPT | 0.046046 |
| 17 | T-TPT__p10 | T-TPT | 0.038218 |
| 16 | T-TPT__median | T-TPT | 0.034267 |
| 12 | T-TPT__mean | T-TPT | 0.031589 |
| 50 | P-MON-CKP__minimum | P-MON-CKP | 0.031076 |
| 18 | T-TPT__p90 | T-TPT | 0.030749 |
| 22 | T-TPT__slope | T-TPT | 0.030004 |
| 53 | P-MON-CKP__p10 | P-MON-CKP | 0.029041 |
| 15 | T-TPT__maximum | T-TPT | 0.028628 |
| 54 | P-MON-CKP__p90 | P-MON-CKP | 0.027522 |
| 9 | P-TPT__rms | P-TPT | 0.026139 |
| 48 | P-MON-CKP__mean | P-MON-CKP | 0.024390 |
| 3 | P-TPT__maximum | P-TPT | 0.023508 |
| 52 | P-MON-CKP__median | P-MON-CKP | 0.022511 |
| 57 | P-MON-CKP__rms | P-MON-CKP | 0.021317 |
| 38 | P-JUS-CKGL__minimum | P-JUS-CKGL | 0.020985 |
| 36 | P-JUS-CKGL__mean | P-JUS-CKGL | 0.018509 |
| 2 | P-TPT__minimum | P-TPT | 0.018361 |
| 26 | P-ANULAR__minimum | P-ANULAR | 0.018130 |
| 39 | P-JUS-CKGL__maximum | P-JUS-CKGL | 0.017763 |
| 24 | P-ANULAR__mean | P-ANULAR | 0.017632 |
| 4 | P-TPT__median | P-TPT | 0.016773 |
| 41 | P-JUS-CKGL__p10 | P-JUS-CKGL | 0.016585 |
| 40 | P-JUS-CKGL__median | P-JUS-CKGL | 0.016387 |
| 0 | P-TPT__mean | P-TPT | 0.015698 |
| 49 | P-MON-CKP__std | P-MON-CKP | 0.015107 |
| 27 | P-ANULAR__maximum | P-ANULAR | 0.014947 |
| 10 | P-TPT__slope | P-TPT | 0.014413 |
| 6 | P-TPT__p90 | P-TPT | 0.014170 |
| 42 | P-JUS-CKGL__p90 | P-JUS-CKGL | 0.013110 |
| 45 | P-JUS-CKGL__rms | P-JUS-CKGL | 0.012881 |
| 33 | P-ANULAR__rms | P-ANULAR | 0.012670 |
| 11 | P-TPT__mean_abs_diff | P-TPT | 0.012661 |
| 59 | P-MON-CKP__mean_abs_diff | P-MON-CKP | 0.012457 |
| 30 | P-ANULAR__p90 | P-ANULAR | 0.012034 |
| 5 | P-TPT__p10 | P-TPT | 0.011814 |
| 56 | P-MON-CKP__amplitude | P-MON-CKP | 0.011429 |
| 29 | P-ANULAR__p10 | P-ANULAR | 0.010409 |
| 19 | T-TPT__iqr | T-TPT | 0.009575 |
| 20 | T-TPT__amplitude | T-TPT | 0.009299 |
| 13 | T-TPT__std | T-TPT | 0.009031 |
| 8 | P-TPT__amplitude | P-TPT | 0.008804 |
| 28 | P-ANULAR__median | P-ANULAR | 0.007848 |
| 7 | P-TPT__iqr | P-TPT | 0.007722 |
| 44 | P-JUS-CKGL__amplitude | P-JUS-CKGL | 0.007368 |
| 23 | T-TPT__mean_abs_diff | T-TPT | 0.006946 |
| 1 | P-TPT__std | P-TPT | 0.006622 |
| 55 | P-MON-CKP__iqr | P-MON-CKP | 0.006205 |
| 35 | P-ANULAR__mean_abs_diff | P-ANULAR | 0.005196 |
| 47 | P-JUS-CKGL__mean_abs_diff | P-JUS-CKGL | 0.004703 |
| 25 | P-ANULAR__std | P-ANULAR | 0.003591 |
| 37 | P-JUS-CKGL__std | P-JUS-CKGL | 0.003388 |
| 32 | P-ANULAR__amplitude | P-ANULAR | 0.003007 |
| 58 | P-MON-CKP__slope | P-MON-CKP | 0.002908 |
| 31 | P-ANULAR__iqr | P-ANULAR | 0.002286 |
| 46 | P-JUS-CKGL__slope | P-JUS-CKGL | 0.001560 |
| 43 | P-JUS-CKGL__iqr | P-JUS-CKGL | 0.001465 |
| 34 | P-ANULAR__slope | P-ANULAR | 0.000940 |

### T21 — Shap sensor importance

Source: `06_21_shap_sensor_importance.csv`

| sensor | weighted_normalized_importance |
| --- | --- |
| T-TPT | 0.328913 |
| P-MON-CKP | 0.251009 |
| P-TPT | 0.176685 |
| P-JUS-CKGL | 0.134704 |
| P-ANULAR | 0.108690 |

### T22 — Ig sensor importance

Source: `06_22_ig_sensor_importance.csv`

| sensor | mean_absolute_attribution | normalized_importance |
| --- | --- | --- |
| T-TPT | 5.075865 | 0.330053 |
| P-JUS-CKGL | 4.528622 | 0.294469 |
| P-MON-CKP | 4.092139 | 0.266087 |
| P-ANULAR | 1.420576 | 0.092371 |
| P-TPT | 0.261743 | 0.017020 |

### T23 — Comparative sensor attribution

Source: `06_23_comparative_sensor_attribution.csv`

| sensor | ML_SHAP | DL_IG | ML_rank | DL_rank | DL_minus_ML_pp |
| --- | --- | --- | --- | --- | --- |
| T-TPT | 0.328913 | 0.330053 | 1 | 1 | 0.113979 |
| P-MON-CKP | 0.251009 | 0.266087 | 2 | 3 | 1.507854 |
| P-TPT | 0.176685 | 0.017020 | 3 | 5 | -15.966533 |
| P-JUS-CKGL | 0.134704 | 0.294469 | 4 | 2 | 15.976539 |
| P-ANULAR | 0.108690 | 0.092371 | 5 | 4 | -1.631833 |

### T24 — Class specific attribution

Source: `06_24_class_specific_attribution.csv`

| original_label | sensor | ML_SHAP | DL_IG | DL_minus_ML_pp |
| --- | --- | --- | --- | --- |
| 0 | P-ANULAR | 0.097801 | 0.138273 | 4.047131 |
| 0 | P-JUS-CKGL | 0.219330 | 0.205370 | -1.395983 |
| 0 | P-MON-CKP | 0.122374 | 0.318304 | 19.592984 |
| 0 | P-TPT | 0.192094 | 0.009131 | -18.296351 |
| 0 | T-TPT | 0.368400 | 0.328922 | -3.947782 |
| 2 | P-ANULAR | 0.103578 | 0.035518 | -6.805975 |
| 2 | P-JUS-CKGL | 0.069826 | 0.223035 | 15.320970 |
| 2 | P-MON-CKP | 0.295833 | 0.287618 | -0.821540 |
| 2 | P-TPT | 0.177967 | 0.014075 | -16.389260 |
| 2 | T-TPT | 0.352796 | 0.439754 | 8.695802 |
| 4 | P-ANULAR | 0.125155 | 0.101411 | -2.374396 |
| 4 | P-JUS-CKGL | 0.141950 | 0.362260 | 22.030962 |
| 4 | P-MON-CKP | 0.160572 | 0.365753 | 20.518140 |
| 4 | P-TPT | 0.279905 | 0.011425 | -26.848027 |
| 4 | T-TPT | 0.292418 | 0.159151 | -13.326677 |
| 8 | P-ANULAR | 0.091303 | 0.106944 | 1.564097 |
| 8 | P-JUS-CKGL | 0.102187 | 0.220146 | 11.795910 |
| 8 | P-MON-CKP | 0.229500 | 0.246949 | 1.744850 |
| 8 | P-TPT | 0.309527 | 0.037268 | -27.225861 |
| 8 | T-TPT | 0.267483 | 0.388693 | 12.121003 |
| 102 | P-ANULAR | 0.090557 | 0.097273 | 0.671574 |
| 102 | P-JUS-CKGL | 0.115846 | 0.192583 | 7.673744 |
| 102 | P-MON-CKP | 0.211470 | 0.391624 | 18.015384 |
| 102 | P-TPT | 0.127678 | 0.031825 | -9.585314 |
| 102 | T-TPT | 0.454449 | 0.286695 | -16.775395 |
| 107 | P-ANULAR | 0.095791 | 0.134972 | 3.918067 |
| 107 | P-JUS-CKGL | 0.079907 | 0.370821 | 29.091428 |
| 107 | P-MON-CKP | 0.356961 | 0.289608 | -6.735266 |
| 107 | P-TPT | 0.124132 | 0.004346 | -11.978547 |
| 107 | T-TPT | 0.343209 | 0.200253 | -14.295688 |
| 108 | P-ANULAR | 0.083076 | 0.049995 | -3.308083 |
| 108 | P-JUS-CKGL | 0.122435 | 0.288542 | 16.610746 |
| 108 | P-MON-CKP | 0.403758 | 0.274266 | -12.949231 |
| 108 | P-TPT | 0.145010 | 0.022658 | -12.235222 |
| 108 | T-TPT | 0.245721 | 0.364539 | 11.881789 |
| 109 | P-ANULAR | 0.264364 | 0.082878 | -18.148612 |
| 109 | P-JUS-CKGL | 0.226617 | 0.390288 | 16.367152 |
| 109 | P-MON-CKP | 0.170682 | 0.133715 | -3.696769 |
| 109 | P-TPT | 0.149126 | 0.012109 | -13.701769 |
| 109 | T-TPT | 0.189211 | 0.381011 | 19.179993 |

## 9. Sensor robustness

### T25 — Sensor robustness

Source: `06_25_sensor_robustness.csv`

Complete table: 10 rows and 23 columns.
See the full CSV artifact at `final_consolidation/tables/06_25_sensor_robustness.csv`.

### T26 — Class specific robustness

Source: `06_26_class_specific_robustness.csv`

| approach | sensor | original_label | support | baseline_recall | perturbed_recall | drop_recall_pp | baseline_f1 | perturbed_f1 | drop_f1_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ML | P-TPT | 0 | 102360 | 0.618621 | 0.966022 | -34.740133 | 0.663965 | 0.853664 | -18.969880 |
| ML | P-TPT | 2 | 106 | 0.113208 | 0.000000 | 11.320755 | 0.136364 | 0.000000 | 13.636364 |
| ML | P-TPT | 4 | 22945 | 0.152364 | 0.000000 | 15.236435 | 0.105140 | 0.000000 | 10.513970 |
| ML | P-TPT | 8 | 941 | 0.024442 | 0.000000 | 2.444208 | 0.031528 | 0.000000 | 3.152844 |
| ML | P-TPT | 102 | 342 | 0.438596 | 0.204678 | 23.391813 | 0.384123 | 0.197740 | 18.638281 |
| ML | P-TPT | 107 | 4733 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ML | P-TPT | 108 | 15940 | 0.663551 | 0.813551 | -15.000000 | 0.696497 | 0.773101 | -7.660445 |
| ML | P-TPT | 109 | 123 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | P-TPT | 0 | 102360 | 0.520662 | 0.523759 | -0.309691 | 0.596394 | 0.599402 | -0.300741 |
| DL | P-TPT | 2 | 106 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | P-TPT | 4 | 22945 | 0.027936 | 0.024886 | 0.305077 | 0.025354 | 0.022619 | 0.273472 |
| DL | P-TPT | 8 | 941 | 0.094580 | 0.087141 | 0.743889 | 0.061677 | 0.035871 | 2.580655 |
| DL | P-TPT | 102 | 342 | 0.295322 | 0.289474 | 0.584795 | 0.043657 | 0.042811 | 0.084599 |
| DL | P-TPT | 107 | 4733 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | P-TPT | 108 | 15940 | 0.725220 | 0.630050 | 9.516939 | 0.447325 | 0.400263 | 4.706210 |
| DL | P-TPT | 109 | 123 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ML | T-TPT | 0 | 102360 | 0.618621 | 0.560346 | 5.827472 | 0.663965 | 0.611792 | 5.217321 |
| ML | T-TPT | 2 | 106 | 0.113208 | 0.000000 | 11.320755 | 0.136364 | 0.000000 | 13.636364 |
| ML | T-TPT | 4 | 22945 | 0.152364 | 0.152364 | 0.000000 | 0.105140 | 0.095587 | 0.955267 |
| ML | T-TPT | 8 | 941 | 0.024442 | 0.000000 | 2.444208 | 0.031528 | 0.000000 | 3.152844 |
| ML | T-TPT | 102 | 342 | 0.438596 | 0.000000 | 43.859649 | 0.384123 | 0.000000 | 38.412292 |
| ML | T-TPT | 107 | 4733 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ML | T-TPT | 108 | 15940 | 0.663551 | 0.569009 | 9.454203 | 0.696497 | 0.681417 | 1.507985 |
| ML | T-TPT | 109 | 123 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | T-TPT | 0 | 102360 | 0.520662 | 0.464410 | 5.625244 | 0.596394 | 0.552136 | 4.425817 |
| DL | T-TPT | 2 | 106 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | T-TPT | 4 | 22945 | 0.027936 | 0.060187 | -3.225104 | 0.025354 | 0.051900 | -2.654623 |
| DL | T-TPT | 8 | 941 | 0.094580 | 0.005313 | 8.926674 | 0.061677 | 0.010204 | 5.147298 |
| DL | T-TPT | 102 | 342 | 0.295322 | 0.011696 | 28.362573 | 0.043657 | 0.001068 | 4.258913 |
| DL | T-TPT | 107 | 4733 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | T-TPT | 108 | 15940 | 0.725220 | 0.661794 | 6.342535 | 0.447325 | 0.441002 | 0.632266 |
| DL | T-TPT | 109 | 123 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ML | P-ANULAR | 0 | 102360 | 0.618621 | 0.613404 | 0.521688 | 0.663965 | 0.657143 | 0.682234 |
| ML | P-ANULAR | 2 | 106 | 0.113208 | 0.113208 | 0.000000 | 0.136364 | 0.132597 | 0.376695 |
| ML | P-ANULAR | 4 | 22945 | 0.152364 | 0.152277 | 0.008716 | 0.105140 | 0.105382 | -0.024252 |
| ML | P-ANULAR | 8 | 941 | 0.024442 | 0.026567 | -0.212540 | 0.031528 | 0.038402 | -0.687401 |
| ML | P-ANULAR | 102 | 342 | 0.438596 | 0.505848 | -6.725146 | 0.384123 | 0.430348 | -4.622534 |
| ML | P-ANULAR | 107 | 4733 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ML | P-ANULAR | 108 | 15940 | 0.663551 | 0.662861 | 0.069009 | 0.696497 | 0.696667 | -0.017022 |
| ML | P-ANULAR | 109 | 123 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | P-ANULAR | 0 | 102360 | 0.520662 | 0.381077 | 13.958578 | 0.596394 | 0.473837 | 12.255711 |
| DL | P-ANULAR | 2 | 106 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | P-ANULAR | 4 | 22945 | 0.027936 | 0.000000 | 2.793637 | 0.025354 | 0.000000 | 2.535351 |
| DL | P-ANULAR | 8 | 941 | 0.094580 | 0.094580 | 0.000000 | 0.061677 | 0.072594 | -1.091674 |
| DL | P-ANULAR | 102 | 342 | 0.295322 | 0.333333 | -3.801170 | 0.043657 | 0.072083 | -2.842667 |
| DL | P-ANULAR | 107 | 4733 | 0.000000 | 0.040566 | -4.056624 | 0.000000 | 0.023228 | -2.322768 |
| DL | P-ANULAR | 108 | 15940 | 0.725220 | 0.747867 | -2.264743 | 0.447325 | 0.448655 | -0.133032 |
| DL | P-ANULAR | 109 | 123 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ML | P-JUS-CKGL | 0 | 102360 | 0.618621 | 0.898906 | -28.028527 | 0.663965 | 0.819531 | -15.556590 |
| ML | P-JUS-CKGL | 2 | 106 | 0.113208 | 0.113208 | 0.000000 | 0.136364 | 0.102564 | 3.379953 |
| ML | P-JUS-CKGL | 4 | 22945 | 0.152364 | 0.152364 | 0.000000 | 0.105140 | 0.210914 | -10.577400 |
| ML | P-JUS-CKGL | 8 | 941 | 0.024442 | 0.000000 | 2.444208 | 0.031528 | 0.000000 | 3.152844 |
| ML | P-JUS-CKGL | 102 | 342 | 0.438596 | 0.523392 | -8.479532 | 0.384123 | 0.191137 | 19.298571 |
| ML | P-JUS-CKGL | 107 | 4733 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ML | P-JUS-CKGL | 108 | 15940 | 0.663551 | 0.535383 | 12.816813 | 0.696497 | 0.621694 | 7.480230 |
| ML | P-JUS-CKGL | 109 | 123 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | P-JUS-CKGL | 0 | 102360 | 0.520662 | 0.577120 | -5.645760 | 0.596394 | 0.655100 | -5.870589 |
| DL | P-JUS-CKGL | 2 | 106 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | P-JUS-CKGL | 4 | 22945 | 0.027936 | 0.027936 | 0.000000 | 0.025354 | 0.034035 | -0.868159 |
| DL | P-JUS-CKGL | 8 | 941 | 0.094580 | 0.044633 | 4.994687 | 0.061677 | 0.017485 | 4.419163 |
| DL | P-JUS-CKGL | 102 | 342 | 0.295322 | 0.345029 | -4.970760 | 0.043657 | 0.041896 | 0.176083 |
| DL | P-JUS-CKGL | 107 | 4733 | 0.000000 | 0.161631 | -16.163110 | 0.000000 | 0.046176 | -4.617613 |
| DL | P-JUS-CKGL | 108 | 15940 | 0.725220 | 0.581681 | 14.353827 | 0.447325 | 0.559228 | -11.190284 |
| DL | P-JUS-CKGL | 109 | 123 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ML | P-MON-CKP | 0 | 102360 | 0.618621 | 0.848789 | -23.016803 | 0.663965 | 0.811651 | -14.768644 |
| ML | P-MON-CKP | 2 | 106 | 0.113208 | 0.254717 | -14.150943 | 0.136364 | 0.009693 | 12.667058 |
| ML | P-MON-CKP | 4 | 22945 | 0.152364 | 0.271693 | -11.932883 | 0.105140 | 0.279070 | -17.393007 |
| ML | P-MON-CKP | 8 | 941 | 0.024442 | 0.000000 | 2.444208 | 0.031528 | 0.000000 | 3.152844 |
| ML | P-MON-CKP | 102 | 342 | 0.438596 | 0.774854 | -33.625731 | 0.384123 | 0.097462 | 28.666062 |
| ML | P-MON-CKP | 107 | 4733 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ML | P-MON-CKP | 108 | 15940 | 0.663551 | 0.047114 | 61.643664 | 0.696497 | 0.078006 | 61.849106 |
| ML | P-MON-CKP | 109 | 123 | 0.000000 | 0.097561 | -9.756098 | 0.000000 | 0.176471 | -17.647059 |
| DL | P-MON-CKP | 0 | 102360 | 0.520662 | 0.792673 | -27.201055 | 0.596394 | 0.776061 | -17.966700 |
| DL | P-MON-CKP | 2 | 106 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | P-MON-CKP | 4 | 22945 | 0.027936 | 0.000000 | 2.793637 | 0.025354 | 0.000000 | 2.535351 |
| DL | P-MON-CKP | 8 | 941 | 0.094580 | 0.002125 | 9.245484 | 0.061677 | 0.003353 | 5.832417 |
| DL | P-MON-CKP | 102 | 342 | 0.295322 | 0.859649 | -56.432749 | 0.043657 | 0.050368 | -0.671154 |
| DL | P-MON-CKP | 107 | 4733 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| DL | P-MON-CKP | 108 | 15940 | 0.725220 | 0.088770 | 63.644918 | 0.447325 | 0.161705 | 28.562010 |
| DL | P-MON-CKP | 109 | 123 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

### T27 — Attribution and sensitivity

Source: `06_27_attribution_and_sensitivity.csv`

| sensor | DL_drop_macro_f1_pp | ML_drop_macro_f1_pp | DL_relative_drop_pct | ML_relative_drop_pct | ML_SHAP | DL_IG | DL_minus_ML_drop_pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P-ANULAR | 1.050115 | -0.536535 | 7.153330 | -2.127402 | 0.108690 | 0.092371 | 1.586650 |
| P-JUS-CKGL | -2.243925 | 0.897201 | -15.285502 | 3.557470 | 0.134704 | 0.294469 | -3.141126 |
| P-MON-CKP | 2.286490 | 7.065795 | 15.575455 | 28.016406 | 0.251009 | 0.266087 | -4.779305 |
| P-TPT | 0.918024 | 2.413892 | 6.253534 | 9.571261 | 0.176685 | 0.017020 | -1.495867 |
| T-TPT | 1.476209 | 7.860259 | 10.055860 | 31.166516 | 0.328913 | 0.330053 | -6.384050 |

### T28 — Attribution sensitivity agreement

Source: `06_28_attribution_sensitivity_agreement.csv`

| approach | attribution_vs_sensitivity_rho | highest_attribution_sensor | largest_performance_drop_sensor |
| --- | --- | --- | --- |
| ML | 1.000000 | T-TPT | T-TPT |
| DL | 0.200000 | T-TPT | P-MON-CKP |

## 10. Temporal case studies

### T29 — Temporal case studies

Source: `06_29_temporal_case_studies.csv`

| case_id | context_windows | ml_accuracy | dl_accuracy |
| --- | --- | --- | --- |
| A | 21 | 1.000000 | 1.000000 |
| B | 21 | 1.000000 | 0.190476 |
| C | 21 | 0.000000 | 1.000000 |
| D | 21 | 0.000000 | 0.000000 |

## 11. Performance diagnostics

### T30 — Class support diagnostic

Source: `06_30_class_support_diagnostic.csv`

| original_label | windows | window_fraction_pct | distinct_files | distinct_wells | ML_precision | ML_recall | ML_f1 | ML_predicted_windows | DL_precision | DL_recall | DL_f1 | DL_predicted_windows | DL_minus_ML_f1_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 102360 | 69.401315 | 275 | 8 | 0.716482 | 0.618621 | 0.663965 | 88379 | 0.697907 | 0.520662 | 0.596394 | 76364 | -6.757045 |
| 2 | 106 | 0.071869 | 4 | 2 | 0.171429 | 0.113208 | 0.136364 | 70 | 0.000000 | 0.000000 | 0.000000 | 6 | -13.636364 |
| 4 | 22945 | 15.556987 | 162 | 3 | 0.080263 | 0.152364 | 0.105140 | 43557 | 0.023208 | 0.027936 | 0.025354 | 27620 | -7.978619 |
| 8 | 941 | 0.638009 | 5 | 2 | 0.044402 | 0.024442 | 0.031528 | 518 | 0.045758 | 0.094580 | 0.061677 | 1945 | 3.014862 |
| 102 | 342 | 0.231880 | 4 | 2 | 0.341686 | 0.438596 | 0.384123 | 439 | 0.023571 | 0.295322 | 0.043657 | 4285 | -34.046612 |
| 107 | 4733 | 3.209031 | 3 | 2 | 0.000000 | 0.000000 | 0.000000 | 95 | 0.000000 | 0.000000 | 0.000000 | 1363 | 0.000000 |
| 108 | 15940 | 10.807512 | 5 | 2 | 0.732885 | 0.663551 | 0.696497 | 14432 | 0.323402 | 0.725220 | 0.447325 | 35745 | -24.917163 |
| 109 | 123 | 0.083395 | 1 | 1 | 0.000000 | 0.000000 | 0.000000 | 0 | 0.000000 | 0.000000 | 0.000000 | 162 | 0.000000 |

### T31 — Class support associations

Source: `06_31_class_support_associations.csv`

| approach | support_measure | spearman_rho |
| --- | --- | --- |
| ML | windows | 0.371264 |
| ML | distinct_files | 0.618193 |
| ML | distinct_wells | 0.480219 |
| DL | windows | 0.658733 |
| DL | distinct_files | 0.790184 |
| DL | distinct_wells | 0.559017 |

### T32 — Sensor availability

Source: `06_32_sensor_availability.csv`

| complete_sensors | approach | windows | classes | files | wells | macro_f1_observed_classes | macro_f1_fixed_classes | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | ML | 13 | 1 | 6 | 2 | 0.000000 | 0.000000 | 0.000000 |
| 2 | DL | 13 | 1 | 6 | 2 | 0.555556 | 0.069444 | 0.384615 |
| 3 | ML | 16045 | 4 | 93 | 3 | 0.103854 | 0.051927 | 0.261328 |
| 3 | DL | 16045 | 4 | 93 | 3 | 0.046575 | 0.023287 | 0.102462 |
| 4 | ML | 39746 | 6 | 92 | 3 | 0.437613 | 0.328210 | 0.673426 |
| 4 | DL | 39746 | 6 | 92 | 3 | 0.284624 | 0.213468 | 0.594928 |
| 5 | ML | 91686 | 6 | 256 | 4 | 0.253784 | 0.190338 | 0.508485 |
| 5 | DL | 91686 | 6 | 256 | 4 | 0.127259 | 0.095444 | 0.440536 |

### T33 — Class sensor availability

Source: `06_33_class_sensor_availability.csv`

| original_label | complete_sensors | windows | files | wells | ML_recall | DL_recall |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 3 | 4258 | 7 | 2 | 0.984265 | 0.386097 |
| 0 | 4 | 18975 | 49 | 3 | 0.763215 | 0.675626 |
| 0 | 5 | 79127 | 220 | 4 | 0.564270 | 0.490743 |
| 2 | 3 | 33 | 1 | 1 | 0.000000 | 0.000000 |
| 2 | 4 | 73 | 3 | 1 | 0.164384 | 0.000000 |
| 4 | 2 | 13 | 6 | 2 | 0.000000 | 0.384615 |
| 4 | 3 | 11712 | 86 | 2 | 0.000171 | 0.000000 |
| 4 | 4 | 6046 | 43 | 1 | 0.577903 | 0.105194 |
| 4 | 5 | 5174 | 36 | 1 | 0.000000 | 0.000000 |
| 8 | 4 | 774 | 4 | 1 | 0.029716 | 0.114987 |
| 8 | 5 | 167 | 1 | 1 | 0.000000 | 0.000000 |
| 102 | 3 | 42 | 1 | 1 | 0.000000 | 0.000000 |
| 102 | 4 | 300 | 3 | 1 | 0.500000 | 0.336667 |
| 107 | 5 | 4733 | 3 | 2 | 0.000000 | 0.000000 |
| 108 | 4 | 13578 | 4 | 1 | 0.633746 | 0.736485 |
| 108 | 5 | 2362 | 1 | 1 | 0.834886 | 0.660457 |
| 109 | 5 | 123 | 1 | 1 | 0.000000 | 0.000000 |

### T34 — Sensor reference deviation

Source: `06_34_sensor_reference_deviation.csv`

| sensor | observed_windows | fully_missing_pct | mean_observed_fraction | median_window_mean_z | median_absolute_window_mean_z | p95_absolute_window_mean_z | median_window_std_z | windows_abs_mean_z_above_3_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P-TPT | 131454 | 10.872602 | 0.891264 | 0.023370 | 0.052121 | 0.110575 | 0.000024 | 0.000000 |
| T-TPT | 147490 | 0.000000 | 0.999994 | 0.811429 | 0.817280 | 2.383538 | 0.000083 | 0.000000 |
| P-ANULAR | 109369 | 25.846498 | 0.741529 | 0.488350 | 0.572996 | 1.317637 | 0.000084 | 0.018287 |
| P-JUS-CKGL | 129807 | 11.989287 | 0.880106 | -2.019800 | 2.019800 | 2.671999 | 0.000003 | 0.000000 |
| P-MON-CKP | 147490 | 0.000000 | 0.999995 | 0.878361 | 0.913770 | 3.188959 | 0.002119 | 16.477727 |

### T35 — Predictive calibration

Source: `06_35_predictive_calibration.csv`

| approach | mean_confidence | mean_confidence_correct | mean_confidence_incorrect | mean_true_class_probability | high_confidence_windows | high_confidence_errors | high_confidence_error_fraction_pct | multiclass_brier_score | negative_log_likelihood | ece_10_bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ML | 0.684412 | 0.741858 | 0.620663 | 0.512889 | 3148 | 60 | 1.905972 | 0.534931 | 0.967405 | 0.182808 |
| DL | 0.907965 | 0.900755 | 0.913753 | 0.422715 | 108485 | 62108 | 57.250311 | 1.020952 | 3.412126 | 0.489890 |

### T36 — Reliability diagram data

Source: `06_36_reliability_diagram_data.csv`

| approach | bin_lower | bin_upper | windows | mean_confidence | observed_accuracy |
| --- | --- | --- | --- | --- | --- |
| ML | 0.200000 | 0.300000 | 100 | 0.282875 | 0.290000 |
| ML | 0.300000 | 0.400000 | 1321 | 0.366317 | 0.298259 |
| ML | 0.400000 | 0.500000 | 10038 | 0.478247 | 0.341502 |
| ML | 0.500000 | 0.600000 | 44609 | 0.553002 | 0.285637 |
| ML | 0.600000 | 0.700000 | 22523 | 0.654343 | 0.516983 |
| ML | 0.700000 | 0.800000 | 26873 | 0.762958 | 0.439958 |
| ML | 0.800000 | 0.900000 | 38878 | 0.843492 | 0.885642 |
| ML | 0.900000 | 1.000000 | 3148 | 0.930166 | 0.980940 |
| DL | 0.200000 | 0.300000 | 2 | 0.293753 | 0.000000 |
| DL | 0.300000 | 0.400000 | 2411 | 0.359213 | 0.269183 |
| DL | 0.400000 | 0.500000 | 3676 | 0.458258 | 0.314200 |
| DL | 0.500000 | 0.600000 | 5736 | 0.560457 | 0.729603 |
| DL | 0.600000 | 0.700000 | 3553 | 0.643558 | 0.365325 |
| DL | 0.700000 | 0.800000 | 13092 | 0.754747 | 0.834326 |
| DL | 0.800000 | 0.900000 | 10535 | 0.855470 | 0.104319 |
| DL | 0.900000 | 1.000000 | 108485 | 0.986031 | 0.427497 |

### T37 — Well file generalization

Source: `06_37_well_file_generalization.csv`

Complete table: 445 rows and 12 columns.
See the full CSV artifact at `final_consolidation/tables/06_37_well_file_generalization.csv`.

### T38 — Integrated sensor diagnostic

Source: `06_38_integrated_sensor_diagnostic.csv`

| sensor | DL_drop_macro_f1_pp | ML_drop_macro_f1_pp | DL_relative_drop_pct | ML_relative_drop_pct | ML_SHAP | DL_IG | DL_minus_ML_drop_pp | observed_windows | fully_missing_pct | mean_observed_fraction | median_window_mean_z | median_absolute_window_mean_z | p95_absolute_window_mean_z | median_window_std_z | windows_abs_mean_z_above_3_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P-ANULAR | 1.050115 | -0.536535 | 7.153330 | -2.127402 | 0.108690 | 0.092371 | 1.586650 | 109369 | 25.846498 | 0.741529 | 0.488350 | 0.572996 | 1.317637 | 0.000084 | 0.018287 |
| P-JUS-CKGL | -2.243925 | 0.897201 | -15.285502 | 3.557470 | 0.134704 | 0.294469 | -3.141126 | 129807 | 11.989287 | 0.880106 | -2.019800 | 2.019800 | 2.671999 | 0.000003 | 0.000000 |
| P-MON-CKP | 2.286490 | 7.065795 | 15.575455 | 28.016406 | 0.251009 | 0.266087 | -4.779305 | 147490 | 0.000000 | 0.999995 | 0.878361 | 0.913770 | 3.188959 | 0.002119 | 16.477727 |
| P-TPT | 0.918024 | 2.413892 | 6.253534 | 9.571261 | 0.176685 | 0.017020 | -1.495867 | 131454 | 10.872602 | 0.891264 | 0.023370 | 0.052121 | 0.110575 | 0.000024 | 0.000000 |
| T-TPT | 1.476209 | 7.860259 | 10.055860 | 31.166516 | 0.328913 | 0.330053 | -6.384050 | 147490 | 0.000000 | 0.999994 | 0.811429 | 0.817280 | 2.383538 | 0.000083 | 0.000000 |

## 12. Statistical uncertainty and file coverage

### T39 — Bootstrap uncertainty

Source: `06_39_bootstrap_uncertainty.csv`

| analysis | metric | approach | replicates | point_estimate | bootstrap_mean | bootstrap_std | ci95_lower | ci95_upper | fraction_above_zero | fraction_below_zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_replicates | macro_f1 | ML | 10000 | 0.252202 | 0.232838 | 0.056657 | 0.137309 | 0.337917 | 1.000000 | 0.000000 |
| all_replicates | macro_f1 | DL | 10000 | 0.146801 | 0.137866 | 0.034332 | 0.072435 | 0.197801 | 1.000000 | 0.000000 |
| all_replicates | macro_f1 | DL_minus_ML | 10000 | -0.105401 | -0.094972 | 0.055702 | -0.212618 | -0.003239 | 0.017100 | 0.982900 |
| all_replicates | balanced_accuracy_fixed | ML | 10000 | 0.251348 | 0.231435 | 0.057646 | 0.118995 | 0.329514 | 1.000000 | 0.000000 |
| all_replicates | balanced_accuracy_fixed | DL | 10000 | 0.207965 | 0.184230 | 0.039868 | 0.081440 | 0.238915 | 1.000000 | 0.000000 |
| all_replicates | balanced_accuracy_fixed | DL_minus_ML | 10000 | -0.043383 | -0.047206 | 0.033609 | -0.114292 | 0.015191 | 0.080500 | 0.919500 |
| all_replicates | accuracy | ML | 10000 | 0.526002 | 0.536749 | 0.138551 | 0.283532 | 0.794548 | 1.000000 | 0.000000 |
| all_replicates | accuracy | DL | 10000 | 0.445359 | 0.448480 | 0.089476 | 0.273637 | 0.628764 | 1.000000 | 0.000000 |
| all_replicates | accuracy | DL_minus_ML | 10000 | -0.080643 | -0.088269 | 0.083071 | -0.249151 | 0.057317 | 0.161400 | 0.838500 |
| all_replicates | weighted_f1 | ML | 10000 | 0.553621 | 0.551998 | 0.113928 | 0.326974 | 0.764288 | 1.000000 | 0.000000 |
| all_replicates | weighted_f1 | DL | 10000 | 0.466689 | 0.473827 | 0.093069 | 0.270325 | 0.642182 | 1.000000 | 0.000000 |
| all_replicates | weighted_f1 | DL_minus_ML | 10000 | -0.086931 | -0.078171 | 0.064861 | -0.193713 | 0.045610 | 0.137300 | 0.862700 |
| complete_class_replicates | macro_f1 | ML | 4248 | 0.252202 | 0.241628 | 0.052460 | 0.148307 | 0.336091 | 1.000000 | 0.000000 |
| complete_class_replicates | macro_f1 | DL | 4248 | 0.146801 | 0.139992 | 0.028254 | 0.083120 | 0.186344 | 1.000000 | 0.000000 |
| complete_class_replicates | macro_f1 | DL_minus_ML | 4248 | -0.105401 | -0.101637 | 0.057791 | -0.216583 | -0.005006 | 0.014360 | 0.985640 |
| complete_class_replicates | balanced_accuracy_fixed | ML | 4248 | 0.251348 | 0.240659 | 0.053195 | 0.139919 | 0.325854 | 1.000000 | 0.000000 |
| complete_class_replicates | balanced_accuracy_fixed | DL | 4248 | 0.207965 | 0.194173 | 0.027204 | 0.136931 | 0.237296 | 1.000000 | 0.000000 |
| complete_class_replicates | balanced_accuracy_fixed | DL_minus_ML | 4248 | -0.043383 | -0.046487 | 0.035411 | -0.115351 | 0.016828 | 0.099812 | 0.900188 |
| complete_class_replicates | accuracy | ML | 4248 | 0.526002 | 0.540985 | 0.143739 | 0.286315 | 0.797503 | 1.000000 | 0.000000 |
| complete_class_replicates | accuracy | DL | 4248 | 0.445359 | 0.452229 | 0.083422 | 0.289650 | 0.620419 | 1.000000 | 0.000000 |
| complete_class_replicates | accuracy | DL_minus_ML | 4248 | -0.080643 | -0.088756 | 0.082805 | -0.245994 | 0.049793 | 0.164783 | 0.835217 |
| complete_class_replicates | weighted_f1 | ML | 4248 | 0.553621 | 0.555415 | 0.114758 | 0.332950 | 0.767845 | 1.000000 | 0.000000 |
| complete_class_replicates | weighted_f1 | DL | 4248 | 0.466689 | 0.475497 | 0.083379 | 0.302080 | 0.625991 | 1.000000 | 0.000000 |
| complete_class_replicates | weighted_f1 | DL_minus_ML | 4248 | -0.086931 | -0.079918 | 0.061732 | -0.186275 | 0.036546 | 0.125235 | 0.874765 |

### T40 — Leave one well out

Source: `06_40_leave_one_well_out.csv`

| excluded_well | remaining_wells | remaining_windows | remaining_classes | ML_macro_f1 | DL_macro_f1 | DL_minus_ML_macro_f1_pp |
| --- | --- | --- | --- | --- | --- | --- |
| WELL-00001 | 7 | 106836 | 8 | 0.233934 | 0.154616 | -7.931817 |
| WELL-00003 | 7 | 137668 | 8 | 0.183084 | 0.137586 | -4.549853 |
| WELL-00004 | 7 | 139629 | 8 | 0.241403 | 0.156509 | -8.489390 |
| WELL-00006 | 7 | 100924 | 8 | 0.283666 | 0.162982 | -12.068430 |
| WELL-00010 | 7 | 131454 | 8 | 0.265470 | 0.153753 | -11.171784 |
| WELL-00016 | 7 | 146178 | 7 | 0.252393 | 0.146690 | -10.570286 |
| WELL-00019 | 7 | 125405 | 8 | 0.290090 | 0.098153 | -19.193688 |
| WELL-00030 | 7 | 144336 | 8 | 0.249325 | 0.145636 | -10.368924 |

### T41 — Reserved file coverage

Source: `06_41_reserved_file_coverage.csv`

| well_id | filename | represented_in_test_windows | metadata_source | exclusion_reason_verified |
| --- | --- | --- | --- | --- |

## 13. Integrated scientific discussion

### Predictive performance

**Experimental evidence:** ML achieved 25.22% Macro F1, compared with 14.68% for DL. The ML advantage was 10.54 percentage points.

**Interpretation:** The selected statistical feature-based tree ensemble outperformed the selected temporal CNN1D configuration under the frozen evaluation protocol.

**Qualification:** This comparison does not establish universal superiority of machine learning over deep learning.

**Supporting artifacts:** T10, T11, T13, T14

### Research hypothesis

**Experimental evidence:** The selected DL configuration did not exceed the selected ML configuration in reserved-test Macro F1.

**Interpretation:** The initial hypothesis of DL superiority was not supported under the investigated experimental conditions.

**Qualification:** Alternative architectures, representations and training strategies may produce different outcomes.

**Supporting artifacts:** T05, T07, T10, T11

### Class imbalance

**Experimental evidence:** The largest-to-smallest reserved class ratio was 965.66:1. Both selected approaches achieved zero F1 for classes 107 and 109.

**Interpretation:** Extreme imbalance and limited independent event diversity are plausible contributors to minority-class recognition difficulty.

**Qualification:** Class imbalance alone does not establish the cause of the observed ML-DL performance difference.

**Supporting artifacts:** T02, T13, T30, T31

### Generalization

**Experimental evidence:** Mean cross-validation Macro F1 decreased from 27.34% to 25.22% for ML and from 21.86% to 14.68% for DL on the reserved test.

**Interpretation:** The selected DL configuration exhibited a larger descriptive validation-to-test performance reduction.

**Qualification:** Mean fold-level validation scores and pooled reserved-test scores use different aggregation structures. The difference is not direct proof of overfitting.

**Supporting artifacts:** T16, T17, T18, T37

### Distribution shift

**Experimental evidence:** Development and reserved-test class distributions differ. Sensor reference deviations and availability also vary.

**Interpretation:** Differences between development and reserved wells may contribute to generalization difficulties.

**Qualification:** The available descriptive evidence does not establish a complete distribution-shift mechanism or its causal effect.

**Supporting artifacts:** T02, T04, T30, T32, T33, T34

### Predictive calibration

**Experimental evidence:** ML ECE was 0.1828, whereas DL ECE was 0.4899. The DL model also exhibited greater confidence among incorrect predictions.

**Interpretation:** The selected DL configuration showed substantially greater miscalibration and overconfidence.

**Qualification:** Calibration was assessed descriptively. No recalibration was fitted on the reserved test.

**Supporting artifacts:** T35, T36

### Sensor attribution

**Experimental evidence:** T-TPT received the highest normalized attribution for both approaches. P-TPT contributed more to the ML attribution profile, whereas P-JUS-CKGL contributed more to the DL profile.

**Interpretation:** The selected models appear to exploit sensor information differently despite using the same underlying channels.

**Qualification:** TreeSHAP component outputs and Integrated Gradients logit attributions are not directly equivalent. The comparison is descriptive and noncausal.

**Supporting artifacts:** T20, T21, T22, T23, T24

### Sensor robustness

**Experimental evidence:** Mean signed Macro F1 degradation was 3.54 pp for ML and 0.70 pp for DL.

**Interpretation:** The selected DL configuration exhibited smaller mean signed degradation under individual median replacement.

**Qualification:** Different baseline performance, possible floor effects and improvements in some perturbation scenarios must be considered. Smaller degradation does not necessarily indicate better operational reliability.

**Supporting artifacts:** T25, T26, T27

### Attribution and predictive sensitivity

**Experimental evidence:** Replacing P-JUS-CKGL improved DL Macro F1 by approximately 2.24 percentage points despite its relatively high Integrated Gradients attribution.

**Interpretation:** Attribution magnitude does not necessarily correspond to beneficial predictive dependence.

**Qualification:** Median replacement can create artificial input patterns. The result does not prove spurious correlation and does not justify selecting sensor removal using the reserved test.

**Supporting artifacts:** T27, T28, T38

### Complementary classification behavior

**Experimental evidence:** ML alone correctly classified 20,919 windows, whereas DL alone correctly classified 9,025 windows. Both approaches failed on 60,885 windows.

**Interpretation:** The approaches exhibit complementary behavior, although substantial shared classification difficulty remains.

**Qualification:** The complementary outcomes are descriptive. No new ensemble is selected from reserved-test outcomes.

**Supporting artifacts:** T15, T29

### Temporal case studies

**Experimental evidence:** Four cases from distinct wells represent both-correct, ML-only-correct, DL-only-correct and both-incorrect outcomes.

**Interpretation:** The cases illustrate local temporal consistency, class confusion and different sensor replacement responses.

**Qualification:** The cases are deterministic illustrations rather than statistically representative samples.

**Supporting artifacts:** T29 and case-study figures

### Computational efficiency

**Experimental evidence:** Total CPU preprocessing and inference time was 12.30 s for ML and 21.75 s for DL.

**Interpretation:** The selected ML configuration was computationally faster under the recorded evaluation conditions.

**Qualification:** The result is hardware- and implementation-specific and does not establish universal computational superiority.

**Supporting artifacts:** T19

### Statistical uncertainty

**Experimental evidence:** The paired DL-minus-ML Macro F1 difference was -10.54 pp, with an exploratory 95% bootstrap interval from -21.26 to -0.32 pp. ML was superior in 98.29% of bootstrap replicates.

**Interpretation:** The Macro F1 advantage of the selected ML configuration was consistent across most paired well-level resamples.

**Qualification:** Only eight independent reserved well clusters were available. The bootstrap result is exploratory and is not the probability that ML is universally superior.

**Supporting artifacts:** T39

### Well-level sensitivity

**Experimental evidence:** ML retained higher Macro F1 in all eight leave-one-well-out sensitivity scenarios.

**Interpretation:** The observed Macro F1 advantage was not exclusively dependent on one reserved well.

**Qualification:** The sensitivity analysis uses the same reserved population and does not constitute independent external validation.

**Supporting artifacts:** T40

### Training behavior and overfitting

**Experimental evidence:** The recovered DL training history contains 270 epoch records but lacks validation-loss trajectories.

**Interpretation:** Overfitting remains a possible explanatory hypothesis.

**Qualification:** The available training history is insufficient to establish overfitting directly.

**Supporting artifacts:** T09

### Architecture and representation

**Experimental evidence:** The final comparison involves a tree ensemble using 60 statistical features and a CNN1D using temporal inputs.

**Interpretation:** Statistical representation, model inductive bias and ensemble aggregation may contribute to the observed difference.

**Qualification:** Architecture, representation and ensemble effects were not independently isolated in the final comparison.

**Supporting artifacts:** T01, T05, T06, T07, T08

## 14. Methodological limitations

| limitation | evidence | status |
| --- | --- | --- |
| Limited independent test clusters | Eight reserved wells | Documented |
| Temporal dependence | Overlapping windows | Documented |
| Class and instance imbalance | Unequal class and file coverage | Documented |
| Architecture and representation confounding | Tree ensemble versus temporal CNN1D | Documented |
| Exploratory statistical inference | Paired bootstrap with eight well clusters | Documented |
| Overfitting not established | Validation loss unavailable in training history | Documented |
| Reserved file coverage | 437 of 438 reserved files represented | Pending source verification |
| Causal explanation not established | Observational diagnostic and perturbation analyses | Documented |
| Incomplete distribution shift assessment | Descriptive class and sensor distribution evidence | Documented |
| Different validation and test aggregation | Mean fold-level Macro F1 versus pooled reserved-test Macro F1. | Documented |
| Different XAI output scales | Normalized TreeSHAP component attributions versus Integrated Gradients logit attributions. | Documented |
| Artificial sensor perturbations | Median replacement does not reproduce every possible physical sensor failure. | Documented |
| Illustrative temporal cases | Four deterministically selected cases are not statistically representative. | Documented |
| Hardware-specific computational cost | Recorded CPU preprocessing and inference times. | Documented |
| Weighted F1 reference availability | Weighted F1 was recomputed from frozen predictions, but no corresponding reference was available in the previous JSON summaries. | Documented |
| Operational deployment not established | Substantial classification errors and zero F1 for multiple minority classes. | Documented |

## 15. Research questions and conclusions

### Which approach achieved the best predictive performance?

The selected ML ensemble achieved the highest Macro F1 (25.22%), exceeding CNN1D by 10.54 percentage points.

### Was the initial DL superiority hypothesis supported?

No. The hypothesis was not supported under the evaluated experimental conditions.

### Which approach generalized better?

ML exhibited a smaller descriptive validation-to-test Macro F1 reduction and higher reserved-test performance.

### Which approach exhibited better calibration?

ML, with ECE of 0.1828, compared with 0.4899 for DL.

### Which sensors were most relevant?

T-TPT received the highest normalized attribution for both selected approaches. Sensor rankings otherwise differed.

### Which approach was less sensitive to sensor replacement?

DL exhibited smaller mean signed degradation, but ML retained higher absolute Macro F1 in all five investigated perturbation scenarios.

### Did DL provide complementary classification information?

Yes. DL correctly classified 9,025 reserved windows that were incorrectly classified by ML.

### Was the ML advantage consistent across wells?

ML retained higher Macro F1 in all eight leave-one-well-out sensitivity scenarios.

### Which approach was computationally faster?

ML required 12.30 s including preprocessing and inference, compared with 21.75 s for DL on CPU.

### Can the causes of the performance difference be established?

Not conclusively. Imbalance, independent event diversity, distribution differences, calibration, sensor dependence and representation provide evidence-based explanatory hypotheses rather than established causal mechanisms.

## 16. Recommendations for future research

- Increase independent event and well diversity, especially for underrepresented classes.
- Investigate class-balanced learning strategies using development data only.
- Compare ML and DL under controlled representation and ensemble conditions.
- Preserve epoch-level validation metrics to assess training dynamics and overfitting.
- Evaluate probability calibration using independent development or calibration partitions.
- Investigate alternative temporal representations and missing-sensor strategies.
- Assess physically realistic sensor failure scenarios.
- Perform external validation using additional wells.
- Avoid operational deployment claims without adequate minority-event recognition and independent validation.

## 17. Scientific figure catalogue

Figure captions are preliminary and require visual review.

### Dataset Characterization

**01_class — 01_class_distribution_well_coverage**

Class distribution well coverage.

Interpretation: Interpret according to the original analysis.

- PDF: `final_consolidation/figures/dataset_characterization/01_class_distribution_well_coverage.pdf`
- PNG: `final_consolidation/figures/dataset_characterization/01_class_distribution_well_coverage.png`

**01_sensor — 01_sensor_availability**

Sensor availability.

Interpretation: Interpret according to the original analysis.

- PNG: `final_consolidation/figures/dataset_characterization/01_sensor_availability.png`

### Deep Learning

**04_dl — 04_dl_class_performance**

Dl class performance.

Interpretation: Training history does not contain validation-loss trajectories sufficient to establish overfitting.

- PDF: `final_consolidation/figures/deep_learning/04_dl_class_performance.pdf`
- PNG: `final_consolidation/figures/deep_learning/04_dl_class_performance.png`

**04_dl — 04_dl_confusion_matrix**

Dl confusion matrix.

Interpretation: Training history does not contain validation-loss trajectories sufficient to establish overfitting.

- PDF: `final_consolidation/figures/deep_learning/04_dl_confusion_matrix.pdf`
- PNG: `final_consolidation/figures/deep_learning/04_dl_confusion_matrix.png`

**04_dl — 04_dl_model_comparison**

Dl model comparison.

Interpretation: Training history does not contain validation-loss trajectories sufficient to establish overfitting.

- PDF: `final_consolidation/figures/deep_learning/04_dl_model_comparison.pdf`
- PNG: `final_consolidation/figures/deep_learning/04_dl_model_comparison.png`

**04_dl — 04_dl_training_curves**

Dl training curves.

Interpretation: Training history does not contain validation-loss trajectories sufficient to establish overfitting.

- PDF: `final_consolidation/figures/deep_learning/04_dl_training_curves.pdf`
- PNG: `final_consolidation/figures/deep_learning/04_dl_training_curves.png`

**04_ml — 04_ml_dl_class_comparison_oof**

Ml dl class comparison oof.

Interpretation: Training history does not contain validation-loss trajectories sufficient to establish overfitting.

- PDF: `final_consolidation/figures/deep_learning/04_ml_dl_class_comparison_oof.pdf`
- PNG: `final_consolidation/figures/deep_learning/04_ml_dl_class_comparison_oof.png`

### Explainable AI

**05_09 — 05_09_shap_features**

Aggregated TreeSHAP importance of the statistical input features.

Interpretation: TreeSHAP and Integrated Gradients use different attribution methods and output scales. Normalized profiles support descriptive comparison.

- PDF: `final_consolidation/figures/explainable_ai/05_09_shap_features.pdf`
- PNG: `final_consolidation/figures/explainable_ai/05_09_shap_features.png`

**05_10 — 05_10_shap_sensors**

Sensor-level importance derived from normalized TreeSHAP component attributions.

Interpretation: TreeSHAP and Integrated Gradients use different attribution methods and output scales. Normalized profiles support descriptive comparison.

- PDF: `final_consolidation/figures/explainable_ai/05_10_shap_sensors.pdf`
- PNG: `final_consolidation/figures/explainable_ai/05_10_shap_sensors.png`

**05_11 — 05_11_shap_class_sensors**

Class-specific sensor attribution derived from TreeSHAP.

Interpretation: TreeSHAP and Integrated Gradients use different attribution methods and output scales. Normalized profiles support descriptive comparison.

- PDF: `final_consolidation/figures/explainable_ai/05_11_shap_class_sensors.pdf`
- PNG: `final_consolidation/figures/explainable_ai/05_11_shap_class_sensors.png`

**05_12 — 05_12_ig_sensors**

Sensor-level importance derived from Integrated Gradients for CNN1D.

Interpretation: TreeSHAP and Integrated Gradients use different attribution methods and output scales. Normalized profiles support descriptive comparison.

- PDF: `final_consolidation/figures/explainable_ai/05_12_ig_sensors.pdf`
- PNG: `final_consolidation/figures/explainable_ai/05_12_ig_sensors.png`

**05_13 — 05_13_xai_sensor_comparison**

Comparison of normalized sensor attribution profiles obtained using TreeSHAP and Integrated Gradients.

Interpretation: TreeSHAP and Integrated Gradients use different attribution methods and output scales. Normalized profiles support descriptive comparison.

- PDF: `final_consolidation/figures/explainable_ai/05_13_xai_sensor_comparison.pdf`
- PNG: `final_consolidation/figures/explainable_ai/05_13_xai_sensor_comparison.png`

**05_14 — 05_14_xai_class_comparison**

Class-specific comparison of sensor attribution profiles for ML and DL.

Interpretation: TreeSHAP and Integrated Gradients use different attribution methods and output scales. Normalized profiles support descriptive comparison.

- PDF: `final_consolidation/figures/explainable_ai/05_14_xai_class_comparison.pdf`
- PNG: `final_consolidation/figures/explainable_ai/05_14_xai_class_comparison.png`

**05_15 — 05_15_ig_temporal_profile**

Temporal distribution of Integrated Gradients attribution across input windows.

Interpretation: TreeSHAP and Integrated Gradients use different attribution methods and output scales. Normalized profiles support descriptive comparison.

- PDF: `final_consolidation/figures/explainable_ai/05_15_ig_temporal_profile.pdf`
- PNG: `final_consolidation/figures/explainable_ai/05_15_ig_temporal_profile.png`

### Internal Feature Importance

**05_08 — 05_08_ml_feature_importance**

Normalized internal feature importance of the machine learning ensemble components.

Interpretation: Internal tree importance is not equivalent to SHAP attribution or causal importance.

- PDF: `final_consolidation/figures/internal_feature_importance/05_08_ml_feature_importance.pdf`
- PNG: `final_consolidation/figures/internal_feature_importance/05_08_ml_feature_importance.png`

### Machine Learning

**03_ml — 03_ml_class_performance**

Ml class performance.

Interpretation: Model selection was restricted to development and cross-validation results.

- PDF: `final_consolidation/figures/machine_learning/03_ml_class_performance.pdf`
- PNG: `final_consolidation/figures/machine_learning/03_ml_class_performance.png`

**03_ml — 03_ml_confusion_matrix**

Ml confusion matrix.

Interpretation: Model selection was restricted to development and cross-validation results.

- PDF: `final_consolidation/figures/machine_learning/03_ml_confusion_matrix.pdf`
- PNG: `final_consolidation/figures/machine_learning/03_ml_confusion_matrix.png`

**03_ml — 03_ml_model_comparison**

Ml model comparison.

Interpretation: Model selection was restricted to development and cross-validation results.

- PDF: `final_consolidation/figures/machine_learning/03_ml_model_comparison.pdf`
- PNG: `final_consolidation/figures/machine_learning/03_ml_model_comparison.png`

**03_sensor — 03_sensor_missingness_by_class**

Sensor missingness by class.

Interpretation: Model selection was restricted to development and cross-validation results.

- PDF: `final_consolidation/figures/machine_learning/03_sensor_missingness_by_class.pdf`
- PNG: `final_consolidation/figures/machine_learning/03_sensor_missingness_by_class.png`

### Performance Diagnostics

**05_24 — 05_24_class_support_performance**

Class support performance.

Interpretation: Observed associations support explanatory hypotheses but do not establish causality.

- PDF: `final_consolidation/figures/performance_diagnostics/05_24_class_support_performance.pdf`
- PNG: `final_consolidation/figures/performance_diagnostics/05_24_class_support_performance.png`

**05_25 — 05_25_sensor_availability**

Sensor availability.

Interpretation: Observed associations support explanatory hypotheses but do not establish causality.

- PDF: `final_consolidation/figures/performance_diagnostics/05_25_sensor_availability.pdf`
- PNG: `final_consolidation/figures/performance_diagnostics/05_25_sensor_availability.png`

**05_26 — 05_26_predictive_calibration**

Predictive calibration.

Interpretation: Observed associations support explanatory hypotheses but do not establish causality.

- PDF: `final_consolidation/figures/performance_diagnostics/05_26_predictive_calibration.pdf`
- PNG: `final_consolidation/figures/performance_diagnostics/05_26_predictive_calibration.png`

**05_27 — 05_27_sensor_reference_deviation**

Sensor reference deviation.

Interpretation: Observed associations support explanatory hypotheses but do not establish causality.

- PDF: `final_consolidation/figures/performance_diagnostics/05_27_sensor_reference_deviation.pdf`
- PNG: `final_consolidation/figures/performance_diagnostics/05_27_sensor_reference_deviation.png`

### Predictive Evaluation

**05_01 — 05_01_global_performance**

Global predictive performance of the selected ML and DL configurations on the reserved test set.

Interpretation: Compare identical reserved windows. Macro F1 is the primary metric.

- PDF: `final_consolidation/figures/predictive_evaluation/05_01_global_performance.pdf`
- PNG: `final_consolidation/figures/predictive_evaluation/05_01_global_performance.png`

**05_02 — 05_02_confusion_ML**

Row-normalized confusion matrix for the selected machine learning ensemble.

Interpretation: Compare identical reserved windows. Macro F1 is the primary metric.

- PDF: `final_consolidation/figures/predictive_evaluation/05_02_confusion_ML.pdf`
- PNG: `final_consolidation/figures/predictive_evaluation/05_02_confusion_ML.png`

**05_03 — 05_03_confusion_DL**

Row-normalized confusion matrix for the selected CNN1D configuration.

Interpretation: Compare identical reserved windows. Macro F1 is the primary metric.

- PDF: `final_consolidation/figures/predictive_evaluation/05_03_confusion_DL.pdf`
- PNG: `final_consolidation/figures/predictive_evaluation/05_03_confusion_DL.png`

**05_04 — 05_04_class_level_f1**

Class-specific F1 scores for the selected ML and DL approaches.

Interpretation: Compare identical reserved windows. Macro F1 is the primary metric.

- PDF: `final_consolidation/figures/predictive_evaluation/05_04_class_level_f1.pdf`
- PNG: `final_consolidation/figures/predictive_evaluation/05_04_class_level_f1.png`

**05_05 — 05_05_paired_errors**

Paired classification outcomes for identical reserved-test windows.

Interpretation: Compare identical reserved windows. Macro F1 is the primary metric.

- PDF: `final_consolidation/figures/predictive_evaluation/05_05_paired_errors.pdf`
- PNG: `final_consolidation/figures/predictive_evaluation/05_05_paired_errors.png`

**05_06 — 05_06_well_level_macro_f1**

Comparison of Macro F1 across individual reserved wells.

Interpretation: Compare identical reserved windows. Macro F1 is the primary metric.

- PDF: `final_consolidation/figures/predictive_evaluation/05_06_well_level_macro_f1.pdf`
- PNG: `final_consolidation/figures/predictive_evaluation/05_06_well_level_macro_f1.png`

**05_07 — 05_07_inference_cost**

Computational cost of preprocessing and inference for the selected approaches.

Interpretation: Compare identical reserved windows. Macro F1 is the primary metric.

- PDF: `final_consolidation/figures/predictive_evaluation/05_07_inference_cost.pdf`
- PNG: `final_consolidation/figures/predictive_evaluation/05_07_inference_cost.png`

### Preprocessing and Experimental Design

**02_ptpt — 02_ptpt_well_diagnostics**

Ptpt well diagnostics.

Interpretation: Preserve well-based partitioning and frozen development preprocessing parameters.

- PDF: `final_consolidation/figures/preprocessing_and_experimental_design/02_ptpt_well_diagnostics.pdf`
- PNG: `final_consolidation/figures/preprocessing_and_experimental_design/02_ptpt_well_diagnostics.png`

**02_sensor — 02_sensor_quality_matrix**

Sensor quality matrix.

Interpretation: Preserve well-based partitioning and frozen development preprocessing parameters.

- PDF: `final_consolidation/figures/preprocessing_and_experimental_design/02_sensor_quality_matrix.pdf`
- PNG: `final_consolidation/figures/preprocessing_and_experimental_design/02_sensor_quality_matrix.png`

**02_well — 02_well_class_distribution**

Well class distribution.

Interpretation: Preserve well-based partitioning and frozen development preprocessing parameters.

- PDF: `final_consolidation/figures/preprocessing_and_experimental_design/02_well_class_distribution.pdf`
- PNG: `final_consolidation/figures/preprocessing_and_experimental_design/02_well_class_distribution.png`

### Sensor Robustness

**05_16 — 05_16_sensor_robustness**

Change in reserved-test Macro F1 following individual sensor median replacement.

Interpretation: One sensor is replaced at a time using its frozen development median. Negative degradation indicates improved performance after replacement.

- PDF: `final_consolidation/figures/sensor_robustness/05_16_sensor_robustness.pdf`
- PNG: `final_consolidation/figures/sensor_robustness/05_16_sensor_robustness.png`

**05_17 — 05_17_class_sensor_robustness**

Class-specific F1 sensitivity to individual sensor replacement.

Interpretation: One sensor is replaced at a time using its frozen development median. Negative degradation indicates improved performance after replacement.

- PDF: `final_consolidation/figures/sensor_robustness/05_17_class_sensor_robustness.pdf`
- PNG: `final_consolidation/figures/sensor_robustness/05_17_class_sensor_robustness.png`

**05_18 — 05_18_attribution_vs_robustness**

Association between normalized sensor attribution and predictive sensitivity.

Interpretation: One sensor is replaced at a time using its frozen development median. Negative degradation indicates improved performance after replacement.

- PDF: `final_consolidation/figures/sensor_robustness/05_18_attribution_vs_robustness.pdf`
- PNG: `final_consolidation/figures/sensor_robustness/05_18_attribution_vs_robustness.png`

### Statistical Uncertainty

**05_28 — 05_28_performance_uncertainty**

Reserved-test performance and exploratory 95% well-level bootstrap intervals.

Interpretation: Paired cluster bootstrap uses eight reserved wells. Intervals are exploratory.

- PDF: `final_consolidation/figures/statistical_uncertainty/05_28_performance_uncertainty.pdf`
- PNG: `final_consolidation/figures/statistical_uncertainty/05_28_performance_uncertainty.png`

**05_29 — 05_29_paired_macro_f1_bootstrap**

Distribution of paired Macro F1 differences across 10,000 well-level bootstrap replicates.

Interpretation: Paired cluster bootstrap uses eight reserved wells. Intervals are exploratory.

- PDF: `final_consolidation/figures/statistical_uncertainty/05_29_paired_macro_f1_bootstrap.pdf`
- PNG: `final_consolidation/figures/statistical_uncertainty/05_29_paired_macro_f1_bootstrap.png`

**05_30 — 05_30_leave_one_well_out**

Sensitivity of the ML and DL Macro F1 difference to individual well exclusion.

Interpretation: Paired cluster bootstrap uses eight reserved wells. Intervals are exploratory.

- PDF: `final_consolidation/figures/statistical_uncertainty/05_30_leave_one_well_out.pdf`
- PNG: `final_consolidation/figures/statistical_uncertainty/05_30_leave_one_well_out.png`

### Temporal Case Studies

**05_19 — 05_19_case_A**

Case a.

Interpretation: Cases were selected deterministically from paired classification outcomes. They are illustrative, not statistically representative.

- PDF: `final_consolidation/figures/temporal_case_studies/05_19_case_A.pdf`
- PNG: `final_consolidation/figures/temporal_case_studies/05_19_case_A.png`

**05_20 — 05_20_case_B**

Case b.

Interpretation: Cases were selected deterministically from paired classification outcomes. They are illustrative, not statistically representative.

- PDF: `final_consolidation/figures/temporal_case_studies/05_20_case_B.pdf`
- PNG: `final_consolidation/figures/temporal_case_studies/05_20_case_B.png`

**05_21 — 05_21_case_C**

Case c.

Interpretation: Cases were selected deterministically from paired classification outcomes. They are illustrative, not statistically representative.

- PDF: `final_consolidation/figures/temporal_case_studies/05_21_case_C.pdf`
- PNG: `final_consolidation/figures/temporal_case_studies/05_21_case_C.png`

**05_22 — 05_22_case_D**

Case d.

Interpretation: Cases were selected deterministically from paired classification outcomes. They are illustrative, not statistically representative.

- PDF: `final_consolidation/figures/temporal_case_studies/05_22_case_D.pdf`
- PNG: `final_consolidation/figures/temporal_case_studies/05_22_case_D.png`

**05_23 — 05_23_case_probability_comparison**

Case probability comparison.

Interpretation: Cases were selected deterministically from paired classification outcomes. They are illustrative, not statistically representative.

- PDF: `final_consolidation/figures/temporal_case_studies/05_23_case_probability_comparison.pdf`
- PNG: `final_consolidation/figures/temporal_case_studies/05_23_case_probability_comparison.png`

## 18. Complete scientific table catalogue

| table_id | filename | report_section | rows | columns | suggested_placement |
| --- | --- | --- | --- | --- | --- |
| T01 | 06_01_experimental_protocol.csv | Experimental Protocol | 15 | 2 | Main report candidate |
| T02 | 06_02_development_class_distribution.csv | Dataset and Preprocessing | 8 | 5 | Main report candidate |
| T03 | 06_03_cross_validation_distribution.csv | Dataset and Preprocessing | 24 | 8 | Main report candidate |
| T04 | 06_04_development_sensor_distribution.csv | Dataset and Preprocessing | 5 | 14 | Main report candidate |
| T05 | 06_05_ml_model_ranking.csv | Machine Learning | 8 | 39 | Main report candidate |
| T06 | 06_06_ml_model_comparison.csv | Machine Learning | 6 | 40 | Appendix or supplementary evidence |
| T07 | 06_07_dl_model_ranking.csv | Deep Learning | 8 | 38 | Main report candidate |
| T08 | 06_08_dl_architectures.csv | Deep Learning | 3 | 8 | Main report candidate |
| T09 | 06_09_dl_training_history.csv | Deep Learning | 270 | 12 | Appendix or supplementary evidence |
| T10 | 06_10_reserved_test_performance.csv | Predictive Evaluation | 2 | 9 | Main report candidate |
| T11 | 06_11_final_model_comparison.csv | Predictive Evaluation | 4 | 5 | Main report candidate |
| T12 | 06_12_metric_verification.csv | Predictive Evaluation | 8 | 5 | Appendix or supplementary evidence |
| T13 | 06_13_class_specific_metrics.csv | Predictive Evaluation | 16 | 7 | Main report candidate |
| T14 | 06_14_confusion_matrices.csv | Predictive Evaluation | 128 | 5 | Appendix or supplementary evidence |
| T15 | 06_15_paired_classification_outcomes.csv | Predictive Evaluation | 4 | 3 | Main report candidate |
| T16 | 06_16_validation_test_generalization.csv | Generalization and Computational Cost | 2 | 4 | Main report candidate |
| T17 | 06_17_well_level_performance.csv | Generalization and Computational Cost | 16 | 9 | Main report candidate |
| T18 | 06_18_well_paired_comparison.csv | Generalization and Computational Cost | 8 | 5 | Appendix or supplementary evidence |
| T19 | 06_19_inference_cost.csv | Generalization and Computational Cost | 5 | 6 | Main report candidate |
| T20 | 06_20_shap_feature_importance.csv | Explainable AI | 60 | 4 | Appendix or supplementary evidence |
| T21 | 06_21_shap_sensor_importance.csv | Explainable AI | 5 | 2 | Appendix or supplementary evidence |
| T22 | 06_22_ig_sensor_importance.csv | Explainable AI | 5 | 3 | Appendix or supplementary evidence |
| T23 | 06_23_comparative_sensor_attribution.csv | Explainable AI | 5 | 6 | Main report candidate |
| T24 | 06_24_class_specific_attribution.csv | Explainable AI | 40 | 5 | Appendix or supplementary evidence |
| T25 | 06_25_sensor_robustness.csv | Sensor Robustness | 10 | 23 | Main report candidate |
| T26 | 06_26_class_specific_robustness.csv | Sensor Robustness | 80 | 10 | Main report candidate |
| T27 | 06_27_attribution_and_sensitivity.csv | Sensor Robustness | 5 | 8 | Appendix or supplementary evidence |
| T28 | 06_28_attribution_sensitivity_agreement.csv | Sensor Robustness | 2 | 4 | Main report candidate |
| T29 | 06_29_temporal_case_studies.csv | Temporal Case Studies | 4 | 4 | Main report candidate |
| T30 | 06_30_class_support_diagnostic.csv | Performance Diagnostics | 8 | 14 | Main report candidate |
| T31 | 06_31_class_support_associations.csv | Performance Diagnostics | 6 | 3 | Appendix or supplementary evidence |
| T32 | 06_32_sensor_availability.csv | Performance Diagnostics | 8 | 9 | Main report candidate |
| T33 | 06_33_class_sensor_availability.csv | Performance Diagnostics | 17 | 7 | Appendix or supplementary evidence |
| T34 | 06_34_sensor_reference_deviation.csv | Performance Diagnostics | 5 | 9 | Appendix or supplementary evidence |
| T35 | 06_35_predictive_calibration.csv | Performance Diagnostics | 2 | 11 | Main report candidate |
| T36 | 06_36_reliability_diagram_data.csv | Performance Diagnostics | 16 | 6 | Appendix or supplementary evidence |
| T37 | 06_37_well_file_generalization.csv | Performance Diagnostics | 445 | 12 | Appendix or supplementary evidence |
| T38 | 06_38_integrated_sensor_diagnostic.csv | Performance Diagnostics | 5 | 16 | Appendix or supplementary evidence |
| T39 | 06_39_bootstrap_uncertainty.csv | Statistical Uncertainty | 24 | 11 | Main report candidate |
| T40 | 06_40_leave_one_well_out.csv | Statistical Uncertainty | 8 | 7 | Main report candidate |
| T41 | 06_41_reserved_file_coverage.csv | Methodological Limitations | 0 | 5 | Appendix or supplementary evidence |
| T42 | 06_42_scientific_evidence_matrix.csv | Integrated Scientific Discussion | 10 | 5 | Main report candidate |

## 19. Supplementary training and methodological evidence

The complete DL training history is retained in T09, including all 270 recorded epochs.

The original methodological documents and configuration records are indexed in the methodological evidence catalogue.

The experimental configuration bundle preserves the frozen protocol, preprocessing parameters, selected models and complementary analysis summaries.

## 20. Reproducibility and computational integrity

- Original Notebook 05 artifacts verified: 181.
- Consolidated scientific tables: 42.
- Consolidated figure files: 87.
- Methodological evidence files: 130.
- Frozen protocol SHA-256: `497240d1830ddb39f5feea667049c4cc021edd550db649ffd85ee61435028725`.
- Reserved predictions SHA-256: `e2eba74a16245a2bdda4c8a2a4506f6a87f6067e976473194a6ee368968e7321`.
- No additional training or optimization performed.
- No reserved-test model selection performed.

## 21. Bibliographic verification and academic submission

The technical evidence is complete for the consolidated computational workflow. Scientific references must be verified against original publications before submission.

The final academic report must include a contextualized introduction, theoretical background, literature-supported discussion, reviewed figures and complete references.

No unverified bibliographic reference is presented as a confirmed source in this technical report.
