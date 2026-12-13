<h1 align="center">🏦 Loan Approval Predictor</h1>

<p align="center">
  A simple web app that uses machine learning to estimate <b>whether a loan application would be approved, and how likely it is.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white" alt="Pandas">
</p>

<p align="center">
  🎓 Educational project built on a public Kaggle dataset. <b>Not a real bank decision.</b>
</p>


## 📌 Table of Contents
- [Problem Statement](#-problem-statement)
- [What the App Answers](#-what-the-app-answers)
- [Features](#-features)
- [Screenshots](#-screenshots)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [How to Use](#-how-to-use)
- [How the Model Works](#-how-the-model-works)
- [Results](#-results)
- [Design Decisions](#-design-decisions)
- [Limitations and Future Improvements](#-limitations-and-future-improvements)
- [Author](#-author)

---

## 🎯 Problem Statement
Banks review many loan applications, and each one depends on details such as income, credit history and loan amount. Checking every application by hand is slow, and it is hard for an applicant to know in advance how strong their application looks.

This project solves that in a simple way:

- It learns patterns from past loan applications and their outcomes.
- It takes a new applicant's details and predicts **Approved** or **Rejected**.
- It also shows the **approval probability**, so the result is not just a yes or no.

## ❓ What the App Answers
| Question | Where you see it |
|---|---|
| **Would this application be approved?** | 🔮 *Predict* page, result card (Approved / Rejected) |
| **How confident is the model?** | 📊 *Approval probability* and the probability bar |
| **Which details matter most?** | 📈 *Most influential inputs* chart |
| **How good is the model?** | 🏆 *Model performance* page (accuracy, precision, recall, F1, confusion matrix) |

## ✨ Features
| Need | Feature |
|---|---|
| Enter applicant details easily | Clean form with personal details, income, loan amount, loan term in years and credit score band |
| Understand the result quickly | Green or red result card with an approval probability bar |
| Try the app in seconds | **Try a strong profile** and **Try a weak profile** buttons fill the form for you |
| Trust the model | Performance page with metrics, model comparison and a confusion matrix |
| Know what drives decisions | Chart of the most influential inputs |

**More details**
- 🔮 **Predict:** form, result card, approval probability and a loan-to-income note
- 📊 **Model performance:** accuracy, precision, recall, F1, two-model comparison, confusion matrix and dataset split
- ℹ️ **About:** dataset, steps followed, why a Pipeline is used and limitations
- 🧠 **Two models compared:** Logistic Regression and Decision Tree, and the one with the best F1 score is saved

## 📸 Screenshots
**Predict: fill the form and get a result with approval probability**

<img src="docs/screenshots/predict.png" alt="Predict page" width="900">


## 💻 Tech Stack
| Tool | Used for |
|---|---|
| **Python** | Application logic |
| **Pandas** | Loading and cleaning data |
| **scikit-learn** | Pipeline, Logistic Regression, Decision Tree and metrics |
| **joblib** | Saving and loading the trained pipeline |
| **Streamlit** | Web user interface |
| **Matplotlib** | Confusion matrix chart |

## 📁 Project Structure
```
loan-approval-prediction/
├── data/
│   └── loan_data.csv        # dataset (491 labelled applicants)
├── model/                   # created by train_model.py
│   ├── loan_pipeline.pkl    # saved pipeline (cleaning + encoding + model)
│   └── metrics.json         # numbers shown on the Performance page
├── docs/screenshots/        # images used in this README
├── .streamlit/config.toml   # app theme
├── train_model.py           # training and saving the model
├── app.py                   # Streamlit app (all pages)
├── requirements.txt         # Python libraries needed
└── README.md
```
Training and the web app are kept in **separate files**, so the model is trained once and the app only loads it.

## 🚀 Getting Started

**1. Clone the repository**
```bash
git clone https://github.com/alok-kumar06/Loan-Approval-Prediction.git
cd Loan-Approval-Prediction
```

**2. (Optional) Create a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux
```

**3. Install the libraries**
```bash
pip install -r requirements.txt
```

**4. Train the model**
```bash
python train_model.py
```
This creates `model/loan_pipeline.pkl` and `model/metrics.json`.

**5. Run the app**
```bash
streamlit run app.py
```
The app opens in your browser at `http://localhost:8501`.

> If `streamlit` is not recognised, use `python -m streamlit run app.py`.

## 📖 How to Use
1. Open the **Predict** page.
2. Fill in the applicant details, or click **Try a strong profile** / **Try a weak profile**.
3. Click **Predict approval** to see the result and the approval probability.
4. Open **Model performance** to see how well the model works.

## 🧠 How the Model Works
```
Phase 1: train_model.py                  Phase 2: app.py
-----------------------                  ---------------
Load data/loan_data.csv                  User fills the form
Drop Loan_ID                             Build a one-row DataFrame
Pipeline: fill missing + encode          Load model/loan_pipeline.pkl
80/20 split (stratified)                 predict_proba on the row
Train 2 models and compare               Show Approved / Rejected + probability
Save best pipeline + metrics.json
```

The form uses friendly units. The app converts them to what the model was trained on:

| Form input | Model input |
|---|---|
| Loan amount `150000` | `150` (the dataset stores thousands) |
| Loan term `30 years` | `360` (the dataset stores months) |
| Credit score `Below 600` | `Credit_History = 0` |
| Credit score `600 - 800` or `Above 800` | `Credit_History = 1` |

## 🏆 Results
Measured on a 20% test set (99 applicants) from the 491-row dataset:

| Model | Accuracy | Precision | Recall | F1 | 5-fold CV F1 |
|---|---|---|---|---|---|
| 🥇 Logistic Regression (saved) | 0.838 | 0.835 | 0.957 | 0.892 | 0.870 |
| 🌳 Decision Tree (max_depth=4) | 0.818 | 0.840 | 0.913 | 0.875 | 0.835 |

- The test set is small, so scores can shift by a few points with a different split. The 5-fold CV column is a steadier estimate.
- **Credit history** is the biggest factor in the prediction, by a wide margin.
- If you retrain, quote the numbers you get.

## 💡 Design Decisions
- **Pipeline:** cleaning, encoding and the model are saved as one object, so the app applies exactly the same steps as training and there are no column mismatches.
- **Missing values:** median for numbers and most frequent value for categories, learned from training data only, so the test set does not leak in.
- **Credit_History as a category:** it means good or bad, even though it is stored as 0/1.
- **F1, precision and recall, not only accuracy:** the classes are imbalanced (about 70% approved).
- **Decision Tree as the second model:** it learns simple if-else rules that are easy to explain.

## 🔮 Limitations and Future Improvements
- [ ] Small dataset, so results are indicative only
- [ ] The dataset only records credit as good or bad, so `600 - 800` and `Above 800` give the same result
- [ ] The data includes gender and marital status, which a real lender must not use
- [ ] The model predicts what past decisions looked like, not whether someone can truly repay
- [ ] Try more models and tune their settings
- [ ] Add explanations for each individual prediction
- [ ] Online deployment

## 👤 Author
**Alok Kumar** <br>
B.Tech Computer Science & Engineering (Data Science)

[![LinkedIn](https://img.shields.io/badge/-LinkedIn-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alok-kumar-91b0a829b/)
[![GitHub](https://img.shields.io/badge/-GitHub-181717?logo=github&logoColor=white)](https://github.com/alok-kumar06)

---
<p align="center">If you found this project useful, give it a ⭐</p>
