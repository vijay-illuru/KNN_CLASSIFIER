#  K-Nearest Neighbors (KNN) Classifier – Iris Dataset

This project demonstrates the implementation of the **K-Nearest Neighbors (KNN)** algorithm using **Python** and **scikit-learn** on the classic **Iris dataset**.  
The objective is to classify iris flowers into their respective species based on four numerical features.

---

##  Project Overview

- **Algorithm:** K-Nearest Neighbors (KNN)
- **Type:** Supervised Machine Learning (Classification)
- **Dataset:** Iris Dataset (CSV format)
- **Language:** Python
- **Libraries:** pandas, numpy, scikit-learn

---

##  Dataset Description

The Iris dataset contains **150 samples** with the following columns:

- `SepalLengthCm`
- `SepalWidthCm`
- `PetalLengthCm`
- `PetalWidthCm`
- `Species` (target variable)

### Classes
- Iris-setosa  
- Iris-versicolor  
- Iris-virginica  

---

## Project Workflow

1. Load the dataset from CSV  
2. Remove unnecessary columns (`Id`)  
3. Split features and target labels  
4. Train-test split  
5. Feature scaling using `StandardScaler`  
6. Train KNN classifier  
7. Evaluate using accuracy, confusion matrix, and classification report  
8. Tune **K** to find the best value

---

## Key Concepts

- Distance-based learning
- Feature scaling
- Majority voting
- Hyperparameter tuning (K selection)

---

