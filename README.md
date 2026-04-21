# Fraud Detection using Machine Learning and Reinforcement Learning

## Objective
This project compares multiple approaches for detecting fraudulent credit card transactions in a highly imbalanced dataset. It starts with standard machine learning models, improves them using imbalance handling techniques, and finally explores a reinforcement learning approach using a Deep Q-Network (DQN).

---

## Dataset
The dataset contains 284,807 transactions with 31 features.  
Most features are anonymized (V1–V28), along with Time, Amount, and Class:

- 0 → Normal transaction  
- 1 → Fraudulent transaction  

Only 0.17% of transactions are fraud, making this a highly imbalanced problem.

---

## Methodology

1. Baseline Model (Logistic Regression)  
2. Class-weighted model  
3. Threshold tuning  
4. Reinforcement Learning (Q-learning)  
5. Deep Q-Network (DQN)  

---

## Results

| Method | Accuracy | Recall (Fraud) | Precision (Fraud) |
|--------|----------|----------------|-------------------|
| Baseline LR | 99.92% | 0.69 | 0.84 |
| Weighted LR | 97.55% | 0.92 | 0.06 |
| Threshold (0.2) | 90.30% | 0.94 | 0.02 |
| DQN | 99.88% | 0.82 | 0.62 |

---

## Key Insights

- Accuracy is misleading for imbalanced data  
- Recall is critical in fraud detection  
- Threshold controls model behavior  
- RL requires state representation  
- DQN provides the best balance between recall and precision  

---

## How to Run

1. Install dependencies:
   pip install -r requirements.txt

2. Open the notebook in Jupyter or Colab  

3. Run all cells  

---

## Conclusion

Traditional models struggle with imbalanced data and tend to miss fraud cases.  
Imbalance handling improves recall but increases false positives.  

The DQN model learns from data and reward signals, achieving a strong balance between detecting fraud and limiting false alarms, making it a promising approach for real-world applications.