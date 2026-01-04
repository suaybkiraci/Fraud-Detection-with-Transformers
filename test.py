import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import test_loader
from model import TransformerClassifier

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = TransformerClassifier()
model.load_state_dict(torch.load('transformer_classifier.pth', map_location=device))
model.to(device)
model.eval()

all_labels = []
all_preds = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())
        
print(classification_report(all_labels, all_preds, target_names=['Regular Users', 'Bots', 'Fraudulent Users']))

cm= confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Regular Users', 'Bots', 'Fraudulent Users'], yticklabels=['Regular Users', 'Bots', 'Fraudulent Users'])
plt.xlabel('Predicted')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

