\# OE Flight Sequence — Spoilage Prediction



\## Business Problem

American Airlines runs thousands of OE (Operating Experience) training flights every year where a Check Airman flies with a student pilot. Sometimes these sequences get spoiled — meaning the training does not complete as planned. This causes delays in pilot certification and operational disruptions.



\## Objective

Predict whether a training flight sequence will be spoiled before departure using pre-departure operational data — with a business target of 70% precision to minimize false alarms.



\## Dataset

\- SEQUENCE\_SPOILAGE — 9,025 sequence records with operational features

\- ASSIGNMENT\_HISTORY — 57,067 assignment rows with coordinator comments

\- Date range: March 2024 to August 2025

\- Spoilage rate: 30.1%



\## Approach

\- Time-based train/val/test split (70/15/15)

\- Leakage prevention — removed all post-departure columns and rows

\- GenAI comment classification using GPT-4o-mini (OpenAI)

\- 58 features engineered across 4 groups

\- Feature selection using LightGBM importance and rolling cross-validation

\- Bayesian encoding for categorical variables (fit on train only)

\- 7 models trained and compared



\## Models

\- Logistic Regression

\- Random Forest

\- CatBoost

\- LightGBM

\- XGBoost

\- SSL+XGBoost (Semi-Supervised)

\- Weighted Ensemble



\## Results



| Model | Precision | Recall | F1 | AUC |

|---|---|---|---|---|

| \*\*Logistic Regression\*\* | \*\*72.55%\*\* | 20.00% | 31.36% | 0.7186 |

| SSL+XGBoost | 64.39% | 22.97% | 33.86% | 0.7118 |

| RandomForest | 60.28% | 22.97% | 33.27% | 0.7108 |

| CatBoost | 44.87% | 41.35% | 43.04% | 0.6590 |

| LightGBM | 44.10% | 38.38% | 41.04% | 0.6700 |

| XGBoost | 43.12% | 38.11% | 40.46% | 0.6545 |

| WeightedEnsemble | 42.72% | 46.76% | 44.65% | 0.6629 |



\*\*Best Model: Logistic Regression — 72.55% precision — meets 70% business target\*\*



\## Key Findings

\- Logistic Regression was the only model meeting the 70% precision business target

\- 87% of spoiled sequences had zero pre-departure coordinator comments

\- Minimum flight time per leg was the strongest predictor of spoilage

\- Comment timing and sequence complexity were key risk drivers



\## Prerequisites

Before running the notebook:



1\. Install required packages:
pip install -r requirements.txt
2. Create a `.env` file in the project folder:
OPENAI\_API\_KEY=sk-your-actual-key-here
3. Place data files in the same folder:
SEQUENCE\_SPOILAGE 1.csv

ASSIGNMENT\_HISTORY 1.csv
4. Run the notebook:
Kernel → Restart \& Run All

\## Tech Stack

\- Python 3.10+

\- scikit-learn, LightGBM, XGBoost, CatBoost

\- OpenAI GPT-4o-mini for comment classification

\- Pandas, NumPy, Matplotlib



\## Project Structure
├── OE\_Spoilage\_Improved\_v12.ipynb   # Main notebook

├── requirements.txt                  # Python dependencies

├── .gitignore                        # Files to exclude from GitHub

├── README.md                         # Project documentation

└── .env                              # API key (not uploaded to GitHub)

\## Course

ADTA 5940 — Analytics Capstone Experience

University of North Texas — Spring 2026

Instructor: Dr. Jingjing Tong

Team: Group 5 — Vankayalapati Adithya | Gunja Bindu | Thanishma Bollineni

