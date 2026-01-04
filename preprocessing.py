import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader

X= np.load('X.npy') # (1500, 20, 5)
y= np.load('y.npy') # (1500,)

# normalization
scaler= StandardScaler()
X_reshaped= X.reshape(-1, X.shape[-1]) # (1500*20, 5)
X_scaled= scaler.fit_transform(X_reshaped)
X= X_scaled.reshape(X.shape) # (1500, 20, 5)

# train-test split
X_train, X_test, y_train, y_test= train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

X_train_tensor= torch.tensor(X_train, dtype=torch.float32)
y_train_tensor= torch.tensor(y_train, dtype=torch.long)
X_test_tensor= torch.tensor(X_test, dtype=torch.float32)
y_test_tensor= torch.tensor(y_test, dtype=torch.long)

train_dataset= TensorDataset(X_train_tensor, y_train_tensor)
test_dataset= TensorDataset(X_test_tensor, y_test_tensor)

train_loader= DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader= DataLoader(test_dataset, batch_size=32, shuffle=False)

