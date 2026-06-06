import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import joblib

# 1. LOAD DATASET
try:
    df = pd.read_csv('biometric_data.csv')
    print("Dataset loaded successfully!")
    print("\nData Distribution:")
    print(df['label'].value_counts().rename({1: 'Genuine (User)', 0: 'Imposter'}))
except FileNotFoundError:
    print("Error: biometric_data.csv not found.")
    exit()

# 2. PREPARE FEATURES AND TARGET
X = df.drop('label', axis=1)
y = df['label']

# 3. SPLIT DATA
# We use stratify=y to ensure both classes are represented in the test set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 4. FEATURE SCALING
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. TRAIN MODEL (Relaxed Configuration)
# C=1.0: Allows some 'slack' so the model isn't too strict.
# gamma='scale': Standard reach for decision boundaries.
# class_weight='balanced': Fixes the issue if you have more imposters than users.
model = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', probability=True)
model.fit(X_train_scaled, y_train)

# 6. SAVE MODEL AND SCALER
joblib.dump(model, 'biometric_svm_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

# 7. EVALUATE
y_pred = model.predict(X_test_scaled)

# Metrics Calculation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)

# FAR and FRR Calculation
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
far = fp / (fp + tn) if (fp + tn) > 0 else 0
frr = fn / (fn + tp) if (fn + tp) > 0 else 0

# PRINT REPORT
print("\n" + "="*35)
print("  BIOMETRIC PERFORMANCE REPORT")
print("="*35)
print(f"Total Samples:      {len(df)}")
print(f"Accuracy:           {accuracy:.2f}")
print(f"Precision:          {precision:.2f} (Security)")
print(f"Recall:             {recall:.2f} (Usability)")
print("-" * 35)
print(f"False Acceptance (FAR): {far:.2%}")
print(f"False Rejection (FRR):  {frr:.2%}")
print("="*35)

# 8. VISUALIZE CONFUSION MATRIX
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Predicted Imposter', 'Predicted User'],
            yticklabels=['Actual Imposter', 'Actual User'])
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.title('Blink Biometric Confusion Matrix')
plt.savefig('confusion_matrix.png')
print("\nSuccess: Confusion Matrix saved as 'confusion_matrix.png'")
plt.show()