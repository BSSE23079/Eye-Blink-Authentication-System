import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 1. Load and Prepare Data
df = pd.read_csv('biometric_data.csv')
X = df.drop('label', axis=1)
y = df['label']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Use MLP (Neural Network) to get Loss and Accuracy over iterations
# We use a small network suitable for your dataset size
mlp = MLPClassifier(hidden_layer_sizes=(10, 5), max_iter=1000,
                    random_state=42, learning_rate_init=0.01)

# To capture accuracy at each step, we use partial_fit
train_loss = []
train_acc = []

# Split for internal validation
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Manual training loop to capture metrics
for i in range(200):
    mlp.partial_fit(X_train, y_train, classes=np.unique(y))
    train_loss.append(mlp.loss_)
    train_acc.append(mlp.score(X_train, y_train))

# --- PLOT 1: LOSS CURVE ---
plt.figure(figsize=(8, 5))
plt.plot(train_loss, color='#e74c3c', linewidth=2)
plt.title('Model Loss Curve', fontsize=14, fontweight='bold')
plt.xlabel('Epochs / Iterations', fontsize=12)
plt.ylabel('Loss (Categorical Cross-Entropy)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=300)
print("Saved: loss_curve.png")

# --- PLOT 2: ACCURACY GRAPH ---
plt.figure(figsize=(8, 5))
plt.plot(train_acc, color='#2980b9', linewidth=2)
plt.title('Model Accuracy Graph', fontsize=14, fontweight='bold')
plt.xlabel('Epochs / Iterations', fontsize=12)
plt.ylabel('Accuracy Score', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('accuracy_curve.png', dpi=300)
print("Saved: accuracy_curve.png")

plt.show()