Fraud Detection with Transformers

Problem Definition:
    - Detecting whether users are regular users, bots, or fraudsters based on their actions throughout their sessions. for example an e-commerce website.
    - User actions: click_count, page_duration, amount_spend, cart_events, scroll_depth.
    - analizing time series model with transformer

Dataset:
    - Synthetic dataset
    - 20 time steps
    - 5 features at each step
    - 3 labels:
        - 0: normal
        - 1: bot
        - 2: fraud
    - 500 samples for each label. total 1500 sample

Technologies:
    - transformer: pytorch

Plan:
    - create_dataset.py
    - preprocessing.py
    - model.py
    - train.py
    - test.py

How to use:
1. create a venv: (python -m venv venv) and activate
2. install dependencies: pip install -r requirements.txt
3. run scripts in order of plan