# Electrical Fault Diagnosis with Machine Learning Lab

A teaching assignment designed by Mahsa Panjehbashi for third-semester electrical engineering students in **Artificial Intelligence and Digital Transformation** at Amirkabir University of Technology, instructed by Prof. Farzaneh Abdollahi. Designed in December 2025.

- [English assignment](ASSIGNMENT.md)
- [Worked solution and results](REFERENCE.md)

## Reproduce the results

Download and extract the [Kaggle dataset](https://www.kaggle.com/datasets/rahulvyasm/electrical-system-fault-diagnosis-dataset). Use Python 3.12 and run:

```sh
python -m pip install -r requirements.txt
python reference.py faultdata-new.csv --out results/grouped
python reference.py faultdata-new.csv --row-split --out results/row
```

The first run keeps identical sensor signatures together. The second reproduces the assignment's conventional all-class split to show how repeated observations affect interpretation. Each run exports the cleaned partitions, audit, plots, per-class metrics, confusion matrices and perturbation results.
