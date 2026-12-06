# Machine Learning for Fault Diagnosis in Electrical Systems

**Artificial Intelligence and Digital Transformation**  
Department of Electrical Engineering, Amirkabir University of Technology  
Assignment design by Mahsa Panjehbashi, teaching assistant  
Instructor, Prof. Farzaneh Abdollahi  
Audience, third-semester undergraduate electrical engineering students
  
Designed in December 2025

## Overview

Electrical systems produce measurable quantities such as current, voltage, power and temperature. Unusual readings can indicate a fault. Fault diagnosis asks whether a system is operating normally and, if a fault is present, what type it is.

In this project, you will train a supervised model to predict the system condition from labelled measurements. The label represents the condition you want the model to predict. Equipment health monitoring and predictive maintenance are applications of industrial digital transformation. Motors and transformers can generate measurements such as temperature, current, power, vibration and voltage. Analysing these signals can help engineers identify changes in behaviour and investigate emerging problems.

Your goal is to connect a data-driven prediction to the underlying electrical behaviour and its engineering consequences. Choose models you can evaluate and explain clearly.

## Phase 1 — Data preparation and exploration

Use the [Electrical System Fault Diagnosis Dataset](https://www.kaggle.com/datasets/rahulvyasm/electrical-system-fault-diagnosis-dataset). The original brief describes the CSV as one observation per row, with feature columns and a condition label. Class 1 indicates healthy operation and classes 2–12 indicate individual faults. Verify the schema and class mapping in the supplied data, and cite documentation for physical units and fault names where available.

1. **Inspect the dataset.** Report the number of observations, column names and data types. Explain what each feature measures, what changes in it mean physically, and how it might help distinguish normal operation from faults.
2. **Check data quality.** Look for missing, invalid and extreme values. Consider sensor errors and physical plausibility. A negative value is only invalid when the quantity and measurement convention require it to be nonnegative. Explain any deletion, mean or median imputation, or other treatment. Retain physically plausible extremes, which may carry fault information.
3. **Scale where appropriate.** Choose and justify an approach such as standardisation or min–max scaling. Reserve the test set before fitting imputation, scaling or any other data-dependent transformation. Apply transformations fitted on training data to the held-out data.
4. **Explore distributions.** Use histograms to compare healthy and faulty samples for each feature, scatter plots to examine relationships and apparent separation, and box plots to inspect typical ranges and extremes.

Deliver a structurally clean dataset ready for modelling. Show what the raw data contained, any weaknesses you identified, and what changed during preparation.

## Phase 2 — Model selection and evaluation

Candidate methods include logistic regression, decision trees or random forests, support vector machines and multilayer perceptrons.

1. Choose and justify a train/test ratio. Retain adequate representation of each class, including healthy and faulty samples, in both sets where feasible. Keep observations from the same run together if run identifiers exist.
2. Train your first model on the training set and evaluate it on the held-out test set.
3. Train a second model and compare both under the same split and evaluation conditions.
4. Report accuracy, precision, recall, F1 score and confusion matrices. Explain what high or low values mean. Report per-class metrics for fault identification and also evaluate the binary healthy/faulty decision by collapsing predictions and labels.
5. Investigate which features drive predictions. Consider feature importance for tree models, coefficients for logistic regression, or sensitivity analysis for neural networks. Relate the findings to electrical behaviour.
6. Discuss which data and applications suit each candidate method. Compare training and test performance to assess generalisation and overfitting. Explain why a model could perform well on training data and poorly on test data, and identify possible remedies. Compare the operational cost of false alarms and missed faults, explain whether precision or recall should take priority, and describe how this would affect model selection and settings.

## Phase 3 — Interpretation and robustness

1. Use held-out results to explain how well the models distinguish healthy operation and fault types. Identify influential features with a defensible method and interpret them in physical terms.
2. Analyse false alarms and missed faults. Explain their potential consequences and how to mitigate them in a realistic operating context.
3. Assess robustness under plausible changes. Consider Gaussian measurement noise, changes in operating load and incomplete observations. If you randomly remove rows, distinguish sensitivity to having fewer observations from robustness to missing sensor readings within a row. Use a documented load feature for load analysis and state any data limitations. Compare against the clean test baseline and explain changes in metrics using statistical and physical reasoning.

Submit a report covering all three phases, your results, and answers to the discussion questions.
