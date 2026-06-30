#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Improved Model Training for Voice Gender Recognition
Target: 90%+ Confidence
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🚀 VOICE GENDER RECOGNITION - IMPROVED MODEL TRAINING")
print("="*70)

# Load dataset
print("\n📂 Loading dataset...")
data = pd.read_csv("voice.csv")
print(f"✓ Dataset loaded: {data.shape[0]} samples, {data.shape[1]} features")

# Prepare data
X = data.drop("label", axis=1)
y = data["label"]

print(f"\nClass Distribution:")
print(f"  Male: {(y == 'male').sum()}")
print(f"  Female: {(y == 'female').sum()}")

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Feature scaling (important for better predictions)
print("\n🔧 Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✓ Features scaled")

# Split data with stratified sampling
print("\n📊 Splitting data (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, 
    test_size=0.2, 
    random_state=42,
    stratify=y_encoded
)
print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")

# Train multiple models with optimized hyperparameters
print("\n" + "="*70)
print("🧠 TRAINING MODELS WITH OPTIMIZED HYPERPARAMETERS")
print("="*70)

models = {}

# 1. Optimized Random Forest
print("\n1️⃣  Random Forest with Optimization...")
rf_params = {
    'n_estimators': 200,
    'max_depth': 15,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'random_state': 42,
    'n_jobs': -1,
    'class_weight': 'balanced'
}
rf_model = RandomForestClassifier(**rf_params)
rf_model.fit(X_train, y_train)

rf_train_acc = rf_model.score(X_train, y_train)
rf_test_acc = rf_model.score(X_test, y_test)
rf_pred = rf_model.predict(X_test)
rf_proba = rf_model.predict_proba(X_test)
rf_confidence = np.max(rf_proba, axis=1).mean()

print(f"   Training Accuracy: {rf_train_acc:.2%}")
print(f"   Test Accuracy: {rf_test_acc:.2%}")
print(f"   Average Confidence: {rf_confidence:.2%}")
print(f"   Precision: {precision_score(y_test, rf_pred):.2%}")
print(f"   Recall: {recall_score(y_test, rf_pred):.2%}")
print(f"   F1-Score: {f1_score(y_test, rf_pred):.2%}")

models['RandomForest'] = {
    'model': rf_model,
    'accuracy': rf_test_acc,
    'confidence': rf_confidence,
    'f1': f1_score(y_test, rf_pred)
}

# 2. Gradient Boosting
print("\n2️⃣  Gradient Boosting...")
gb_params = {
    'n_estimators': 150,
    'learning_rate': 0.1,
    'max_depth': 7,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'subsample': 0.8,
    'random_state': 42
}
gb_model = GradientBoostingClassifier(**gb_params)
gb_model.fit(X_train, y_train)

gb_train_acc = gb_model.score(X_train, y_train)
gb_test_acc = gb_model.score(X_test, y_test)
gb_pred = gb_model.predict(X_test)
gb_proba = gb_model.predict_proba(X_test)
gb_confidence = np.max(gb_proba, axis=1).mean()

print(f"   Training Accuracy: {gb_train_acc:.2%}")
print(f"   Test Accuracy: {gb_test_acc:.2%}")
print(f"   Average Confidence: {gb_confidence:.2%}")
print(f"   Precision: {precision_score(y_test, gb_pred):.2%}")
print(f"   Recall: {recall_score(y_test, gb_pred):.2%}")
print(f"   F1-Score: {f1_score(y_test, gb_pred):.2%}")

models['GradientBoosting'] = {
    'model': gb_model,
    'accuracy': gb_test_acc,
    'confidence': gb_confidence,
    'f1': f1_score(y_test, gb_pred)
}

# 3. SVM with Probability
print("\n3️⃣  Support Vector Machine...")
svm_model = SVC(
    kernel='rbf',
    C=10,
    gamma='scale',
    probability=True,
    random_state=42,
    class_weight='balanced'
)
svm_model.fit(X_train, y_train)

svm_train_acc = svm_model.score(X_train, y_train)
svm_test_acc = svm_model.score(X_test, y_test)
svm_pred = svm_model.predict(X_test)
svm_proba = svm_model.predict_proba(X_test)
svm_confidence = np.max(svm_proba, axis=1).mean()

print(f"   Training Accuracy: {svm_train_acc:.2%}")
print(f"   Test Accuracy: {svm_test_acc:.2%}")
print(f"   Average Confidence: {svm_confidence:.2%}")
print(f"   Precision: {precision_score(y_test, svm_pred):.2%}")
print(f"   Recall: {recall_score(y_test, svm_pred):.2%}")
print(f"   F1-Score: {f1_score(y_test, svm_pred):.2%}")

models['SVM'] = {
    'model': svm_model,
    'accuracy': svm_test_acc,
    'confidence': svm_confidence,
    'f1': f1_score(y_test, svm_pred)
}

# Find best model
print("\n" + "="*70)
print("🏆 MODEL SELECTION")
print("="*70)

best_model_name = max(models, key=lambda x: models[x]['f1'])
best_model = models[best_model_name]['model']
best_accuracy = models[best_model_name]['accuracy']
best_confidence = models[best_model_name]['confidence']

print(f"\n✅ Best Model: {best_model_name}")
print(f"   Accuracy: {best_accuracy:.2%}")
print(f"   Confidence: {best_confidence:.2%}")

# Cross-validation
print("\n🔄 Cross-validation (5-fold)...")
cv_scores = cross_val_score(best_model, X_scaled, y_encoded, cv=5, scoring='accuracy')
print(f"   CV Scores: {cv_scores}")
print(f"   Mean CV Accuracy: {cv_scores.mean():.2%} (+/- {cv_scores.std():.2%})")

# Save best model
print("\n" + "="*70)
print("💾 SAVING MODELS")
print("="*70)

joblib.dump(best_model, 'best_gender_model.pkl')
joblib.dump(encoder, 'label_encoder.pkl')
joblib.dump(scaler, 'feature_scaler.pkl')  # Save scaler for inference

print(f"\n✓ Saved: best_gender_model.pkl")
print(f"✓ Saved: label_encoder.pkl")
print(f"✓ Saved: feature_scaler.pkl")

# Summary
print("\n" + "="*70)
print("📊 TRAINING SUMMARY")
print("="*70)

print(f"\nBest Model: {best_model_name}")
print(f"Test Accuracy: {best_accuracy:.2%}")
print(f"Average Confidence: {best_confidence:.2%}")
print(f"CV Mean Accuracy: {cv_scores.mean():.2%}")

print("\n✅ Model Training Complete!")
print("="*70)

# Detailed comparison
print("\nModel Comparison:")
print("-" * 70)
print(f"{'Model':<20} {'Accuracy':<15} {'Confidence':<15} {'F1-Score':<15}")
print("-" * 70)
for name, metrics in models.items():
    print(f"{name:<20} {metrics['accuracy']:<15.2%} {metrics['confidence']:<15.2%} {metrics['f1']:<15.2%}")
print("-" * 70)

print(f"\n🎯 Target: 90% Confidence")
print(f"📈 Achieved: {best_confidence:.2%} Average Confidence")
print(f"✅ Model Ready for Deployment!")
