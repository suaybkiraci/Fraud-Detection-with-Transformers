import numpy as np
import pandas as pd

np.random.seed(42)

seq_len=20
n_features=5
n_samples=1500
n_samples_per_class=500

data= []
labels= []

# Class 0: Regular Users
for _ in range(n_samples_per_class):
    # generate synthetic at 20 time steps for each feature
    click_count = np.random.normal(loc=3,scale=1,size=seq_len)
    page_duration = np.random.normal(loc=5,scale=2,size=seq_len)
    amount_spent = np.random.normal(loc=10,scale=5,size=seq_len)
    scroll_depth = np.random.normal(loc=50,scale=15,size=seq_len)
    cart_events = np.random.poisson(lam=0.5,size=seq_len)

    sample = np.stack([click_count, page_duration, amount_spent, scroll_depth, cart_events], axis=1)
    data.append(sample)
    labels.append(0)

# Class 1: Bots
for _ in range(n_samples_per_class):
    # bot behavior: so speedy clicks, minimal page duration
    click_count = np.random.normal(loc=10,scale=3,size=seq_len)
    page_duration = np.random.normal(loc=1,scale=0.5,size=seq_len)
    amount_spent = np.zeros(seq_len) # bots don't spend money
    scroll_depth = np.random.normal(loc=10,scale=5,size=seq_len)
    cart_events = np.zeros(seq_len)

    sample = np.stack([click_count, page_duration, amount_spent, scroll_depth, cart_events], axis=1)
    data.append(sample)
    labels.append(1)

# Class 2: Fraudulent Users
for _ in range(n_samples_per_class):
    # fraudulent behavior: high amount spent, erratic clicks
    click_count = np.random.normal(loc=7,scale=4,size=seq_len)
    page_duration = np.random.normal(loc=3,scale=1.5,size=seq_len)
    amount_spent = np.random.exponential(scale=20,size=seq_len)
    scroll_depth = np.random.normal(loc=80,scale=20,size=seq_len)
    cart_events = np.random.poisson(lam=2,size=seq_len)

    sample = np.stack([click_count, page_duration, amount_spent, scroll_depth, cart_events], axis=1)
    data.append(sample)
    labels.append(2)

data = np.array(data)
labels = np.array(labels)

# Shuffle the dataset
indices = np.arange(n_samples)
np.random.shuffle(indices)
data = data[indices]
labels = labels[indices]

np.save('X.npy', data)
np.save('y.npy', labels)