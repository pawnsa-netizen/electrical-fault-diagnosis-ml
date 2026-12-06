# Reference solution and interpretation guide

## Data preparation

Inspect the audit and class counts. Non-numeric and infinite values are treated as missing. Repeated feature rows with matching labels are collapsed. Conflicting labels trigger a review. Document feature names, units, physical meaning and valid ranges using the dataset source before applying domain-specific bounds. The exported train and test tables preserve missing values for the pipeline. Both classifiers fit mean imputation on the training partition. Logistic regression also standardises inputs because its regularisation depends on feature scale. The forest uses feature thresholds and does not require scaling.

## Comparing models

Start with the clean held-out scores and row counts in the comparison table. Use the per-class tables and confusion matrices to identify which fault pairs are confused, and check the training-to-test gap for each model. A large gap suggests examining model complexity, class support and split quality. If you tune model settings, do so within the training partition and reserve the test set for final evaluation.

Logistic regression provides a linear baseline for tabular inputs. A tree or forest can capture interactions and nonlinear boundaries. An SVM can suit moderately sized numeric data with a well-chosen kernel and scaling. An MLP can learn nonlinear interactions but typically needs more tuning and enough representative training data.

Permutation importance measures how much held-out macro F1 changes when each feature is shuffled. Review the spread over repeats, consider correlated measurements together, and use electrical documentation to explain plausible associations.

## Error costs and robustness

A false alarm can cause an unnecessary inspection or interruption. A missed fault can leave equipment operating in a damaging condition. Where missed faults carry higher cost, prioritise fault recall and use validation data to select an operating threshold or weighting. Where interruptions are expensive, also set a precision or false-alarm constraint. Compare fault-type errors separately because a misidentified fault can still trigger an alarm.

Noise is added to held-out readings at several fractions of the training standard deviation. Missingness tests mask individual test readings, which are then processed by the original fitted imputer. The reduced-row test estimates sensitivity of the scores to evaluation sample size. The optional high-load subset compares a change in operating conditions using a threshold set by the training load distribution. Compare class coverage and proportions before attributing a score change to load. These experiments describe the supplied dataset and the specified perturbations.

## Worked results on the assigned CSV

### Phase 1 — Audit and physical interpretation

The first CSV line groups the columns by measurement family. The second contains the column names. The file has 1,788 rows, 19 input columns and one target, with 149 rows in each of 12 classes. The archive contains no missing values or exact full-row duplicates. Its sensor-only columns form 1,081 distinct signatures, 123 of which occur under multiple labels. These conflicting observations remain in the analysis because they illustrate what the available measurements can and cannot distinguish.

| Columns | Interpretation |
|---|---|
| `R` | Resistance setting. Each class spans 149 settings. Use it to inspect a resistance regime and exclude it from the predictors because its availability at inference is unclear. |
| `i25a–i25c` | A/B/C grid currents. Compare phase imbalance and changes in current draw. |
| `ira–irc` | A/B/C rotor currents. Compare changes across rotor phases. |
| `isa–isc` | A/B/C stator currents. Compare phase imbalance and changes in winding currents. |
| `v25a–v25c` | A/B/C grid voltages. Differences can indicate phase-specific voltage changes. |
| `pg,qg`, `pr,qr`, `ps,qs` | Grid, rotor and stator power pairs. The usual P/Q notation denotes active/reactive power. Compare changes in transferred power or reactive demand. |
| `Target` | Class 1 is healthy per the assignment. Use numeric identifiers for classes 2–12 because the CSV provides no fault-name key. |

Units, acquisition method and valid equipment limits are unspecified in the supplied archive. Signed readings and outliers were preserved. All 149 healthy observations have exactly the same sensor readings. The healthy histograms and box plots therefore describe essentially one point. Spread in fault readings in these plots is evidence of variability in this table.

### Phase 2 — Model comparison

| Evaluation | Model | Accuracy | Macro F1 | Missed faults |
|---|---|---:|---:|---:|
| Conventional stratified split (447 test rows, 12 classes) | Logistic regression | 45.86% | 0.487 | 192 |
| Conventional stratified split | Random forest | 44.74% | 0.449 | 76 |
| Grouped by sensor signature (371 test rows, 11 fault classes) | Logistic regression | 54.99% | 0.597 | 104 |
| Grouped by sensor signature | Random forest | 56.60% | 0.580 | 1 |

Both splits use seed 42. The conventional split shares 63 sensor signatures across training and test and shows zero false alarms on repeated versions of the healthy signature. A signature-disjoint split cannot contain healthy data on both sides because there is only one such signature. The grouped run therefore holds out unseen fault signatures and puts the healthy signature in training. Its false-alarm rate and healthy/faulty precision are unmeasurable. The scores in the two splits cover different class distributions.

In the conventional split the forest detects 81.46% of faults, compared with 53.17% for logistic regression. In the grouped split it detects 99.73%, compared with 71.97%. The forest often detects a fault while assigning the wrong fault type. Its grouped train accuracy is 71.00%, versus 56.60% on test. The gap is consistent with some overfitting, although the train/test class populations also differ. Logistic regression has weaker accuracy on training (44.53%) and higher grouped macro F1 than the forest. The differing class mix makes that train/test gap an unreliable stand-alone test for overfitting. Collecting more independent operating runs, grouping by run, and tuning tree depth with grouped validation would make the comparison stronger.

### Phase 3 — Interpretation and robustness

On grouped test data, shuffling grid voltage phase C reduced logistic macro F1 by 0.235 on average, and shuffling grid current phase B reduced it by 0.201. For the forest, phase B grid current contributed the largest drop (0.166), followed by phase C grid voltage (0.084). These results suggest that phase-specific grid conditions help separate labels. Correlation between channels and the absence of measurement documentation limit causal interpretation.

| Grouped test scenario | Logistic macro F1 | Forest macro F1 |
|---|---:|---:|
| Clean inputs | 0.597 | 0.580 |
| Gaussian noise at 20% of each channel’s training SD | 0.475 | 0.394 |
| Approximately 20% of individual readings masked | 0.403 | 0.484 |
| Randomly retain 80% of test rows | 0.598 | 0.585 |
| High-resistance subset (88 rows, eight classes) | 0.125 | 0.132 |

Noise can blur phase patterns and mean imputation can flatten differences between modes. The smaller random subset gives similar scores in this one draw. The resistance subset has a different class mix, so the drop describes performance in that subset. The CSV provides a resistance setting and no documented operating-load variable, so the experiment supports a resistance-regime comparison.

For an application where missed faults are costly, the forest is the stronger screening candidate on this dataset. Its lower macro F1 than logistic regression in the grouped evaluation still matters if the detected fault type triggers different maintenance actions. Before choosing a threshold or concluding that either model is suitable for deployment, validate on independent healthy runs and fault events under representative operating conditions.
