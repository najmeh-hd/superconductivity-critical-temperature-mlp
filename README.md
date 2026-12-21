# Prediction of Critical Temperatures of Superconducting Materials Using MLP

## Overview

This project investigates the prediction of superconducting critical temperatures using a Multilayer Perceptron (MLP) neural network.

The model uses physical and chemical features of superconducting materials to estimate their critical temperatures.

## Dataset

- **Source:** [UCI Machine Learning Repository – Superconductivity Data](https://archive.ics.uci.edu/dataset/464/superconductivity)
- Original samples: 21,263
- Input features: 81
- Target variable: `critical_temp` (Kelvin)
- Samples after duplicate removal: 21,197
- Missing values: 0

## Methodology

The project includes the following steps:

1. Data inspection and preprocessing
2. Removal of duplicate samples
3. Train-test split (80/20)
4. Feature standardization using StandardScaler
5. Training an MLP neural network
6. Comparing different network configurations
7. Evaluating model performance

### Neural Network Architecture

The selected MLP architecture consists of:

- Input layer: 81 features
- Hidden layers: 64 and 32 neurons
- Activation function: ReLU
- Optimizer: Adam
- Learning rate: 0.001

## Results

The selected model achieved the following results on the test set:

| Metric | Result |
|---|---:|
| MSE | 134.62 |
| RMSE | 11.60 K |
| R² | 0.8856 |

The model explains approximately 88.56% of the variance in the target values on the test set.

## Visualizations

### Actual vs. Predicted Values

![Actual vs Predicted](actual_vs_predicted.png)

### Residual Plot

![Residual Plot](residual_plot.png)

## Model Comparison

Different network configurations and learning rates were investigated to examine their effects on predictive performance.

The comparison results are available in `model_comparison.csv`.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Project Context

This project was completed as part of the Introduction to Artificial Intelligence course at Ferdowsi University of Mashhad.

## Author

**Najmeh Havedanlou**
