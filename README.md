# IEEE Fraud Detection System

This repository contains a rebuilt version of the notebook workflow for the IEEE Fraud Detection challenge.

## Setup

1. Create a virtual environment:
   `python -m venv .venv`
2. Activate it:
   - Windows: `.venv\Scripts\activate`
3. Install dependencies:
   `pip install -r requirements.txt`
4. Place the competition CSV files in the `ieee-fraud-detection/` folder:
   - `train_transaction.csv`
   - `train_identity.csv`

## Run

`python src/fraud_detection/train.py`
