# Part 1: Neural Network Fundamentals and Training Behavior Analysis

## Objective
Build and analyze a simple neural network model to predict customer churn 
using a structured dataset with multiple input features.

## Dataset
- **File:** `customer_churn_nn.csv`
- **Source:** [AI Project Synthetic Datasets - Google Drive]
- **Rows:** 2000 | **Columns:** 17
- **Target:** `churn` (1 = Churned, 0 = Retained)

## Approach

### Task 1 - Dataset Understanding
- Loaded and explored the dataset
- Checked shape, data types, missing values, and class distribution
- Found severe class imbalance: 1969 retained vs 31 churned

### Task 2 - Data Preprocessing
- Dropped `customer_id` (non-predictive)
- One-hot encoded categorical columns: region, plan_type, contract_type, payment_method
- Scaled numerical features using StandardScaler
- Train-test split: 80/20 with stratification

### Task 3 - Neural Network Architecture
- Input layer: 28 features
- Hidden layer 1: Dense(64, ReLU) + Dropout(0.3)
- Hidden layer 2: Dense(32, ReLU) + Dropout(0.3)
- Output layer: Dense(1, Sigmoid)
- Optimizer: Adam | Loss: Binary Crossentropy
- Class weights used to handle imbalance

### Task 4 - Model Evaluation
- Training Accuracy: 95.75% | Training Loss: 0.1024
- Testing Accuracy: 95.00% | Testing Loss: 0.1492
- Confusion Matrix and Classification Report generated

### Task 5 - Hyperparameter Experimentation
| Experiment | Train Acc | Test Acc | Test Loss |
|------------|-----------|----------|-----------|
| Baseline (2L-64N-lr0.001-relu) | 0.9762 | 0.9575 | 0.1395 |
| Shallow (1L-32N-lr0.001-relu)  | 0.8769 | 0.8775 | 0.3052 |
| Deep (3L-128N-lr0.001-relu)    | 0.9906 | 0.9575 | 0.2290 |
| High LR (2L-64N-lr0.01-relu)   | 0.9675 | 0.9350 | 0.2016 |
| Tanh+bs64 (2L-64N-tanh)        | 0.8231 | 0.8275 | 0.3798 |

**Best Model:** Baseline (2 layers, 64 neurons, lr=0.001, ReLU)

### Task 6 - Final Reflection
- Weights and biases are learnable parameters updated via backpropagation
- Activation functions introduce non-linearity essential for complex learning
- High learning rate causes instability; low rate causes slow convergence
- Baseline model showed no significant overfitting

## Results
- Evaluation outputs and model comparison table are in the `results/` folder

## Requirements
See `requirements.txt`