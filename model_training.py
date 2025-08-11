#!/usr/bin/env python3
"""
Model Training for Hand Sign Recognition
Train various classifiers and select the best one
"""

import numpy as np
import pandas as pd
import joblib
import json
import os
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, GridSearchCV
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class HandSignModelTrainer:
    def __init__(self, processed_data_path="dataset/processed", models_path="models"):
        self.processed_data_path = processed_data_path
        self.models_path = models_path
        os.makedirs(models_path, exist_ok=True)
        
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        
    def load_data(self):
        """Load processed training data"""
        print("Loading processed data...")
        
        try:
            self.X_train = np.load(os.path.join(self.processed_data_path, 'X_train.npy'))
            self.X_val = np.load(os.path.join(self.processed_data_path, 'X_val.npy'))
            self.X_test = np.load(os.path.join(self.processed_data_path, 'X_test.npy'))
            self.y_train = np.load(os.path.join(self.processed_data_path, 'y_train.npy'))
            self.y_val = np.load(os.path.join(self.processed_data_path, 'y_val.npy'))
            self.y_test = np.load(os.path.join(self.processed_data_path, 'y_test.npy'))
            
            # Load metadata
            with open(os.path.join(self.processed_data_path, 'metadata.json'), 'r') as f:
                self.metadata = json.load(f)
            
            # Load preprocessors
            self.scaler = joblib.load(os.path.join(self.processed_data_path, 'scaler.pkl'))
            self.label_encoder = joblib.load(os.path.join(self.processed_data_path, 'label_encoder.pkl'))
            
            print(f"Data loaded successfully:")
            print(f"  Training: {len(self.X_train)} samples")
            print(f"  Validation: {len(self.X_val)} samples")
            print(f"  Testing: {len(self.X_test)} samples")
            print(f"  Features: {self.X_train.shape[1]}")
            print(f"  Classes: {len(self.metadata['class_names'])}")
            
            return True
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def initialize_models(self):
        """Initialize different classifiers to test"""
        print("Initializing models...")
        
        self.models = {
            'SVM': SVC(probability=True, random_state=42),
            'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'K-Nearest Neighbors': KNeighborsClassifier()
        }
        
        print(f"Initialized {len(self.models)} models")
    
    def train_and_evaluate_models(self):
        """Train all models and evaluate performance"""
        print("Training and evaluating models...")
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            try:
                # Train model
                model.fit(self.X_train, self.y_train)
                
                # Evaluate on validation set
                y_val_pred = model.predict(self.X_val)
                val_accuracy = accuracy_score(self.y_val, y_val_pred)
                
                # Cross-validation on training set
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5)
                
                results[name] = {
                    'model': model,
                    'val_accuracy': val_accuracy,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'y_val_pred': y_val_pred
                }
                
                print(f"  Validation Accuracy: {val_accuracy:.4f}")
                print(f"  CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
                
                # Track best model
                if val_accuracy > self.best_score:
                    self.best_score = val_accuracy
                    self.best_model = model
                    self.best_model_name = name
                    
            except Exception as e:
                print(f"  Error training {name}: {e}")
        
        self.results = results
        print(f"\nBest model: {self.best_model_name} (Accuracy: {self.best_score:.4f})")
        
        return results
    
    def hyperparameter_tuning(self):
        """Perform hyperparameter tuning on the best model"""
        print(f"\nPerforming hyperparameter tuning on {self.best_model_name}...")
        
        if self.best_model_name == 'SVM':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'kernel': ['rbf', 'poly'],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            }
        elif self.best_model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            }
        elif self.best_model_name == 'Gradient Boosting':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        elif self.best_model_name == 'Logistic Regression':
            param_grid = {
                'C': [0.01, 0.1, 1, 10, 100],
                'solver': ['liblinear', 'lbfgs']
            }
        elif self.best_model_name == 'K-Nearest Neighbors':
            param_grid = {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance']
            }
        else:
            print("No hyperparameter tuning defined for this model")
            return self.best_model
        
        # Grid search
        grid_search = GridSearchCV(
            self.best_model, param_grid, cv=5, 
            scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        # Update best model
        self.best_model = grid_search.best_estimator_
        
        # Evaluate tuned model on validation set
        y_val_pred = self.best_model.predict(self.X_val)
        tuned_accuracy = accuracy_score(self.y_val, y_val_pred)
        print(f"Tuned model validation accuracy: {tuned_accuracy:.4f}")
        
        return self.best_model
    
    def final_evaluation(self):
        """Evaluate the best model on test set"""
        print(f"\nFinal evaluation of {self.best_model_name} on test set...")
        
        # Test set predictions
        y_test_pred = self.best_model.predict(self.X_test)
        test_accuracy = accuracy_score(self.y_test, y_test_pred)
        
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Classification report
        class_names = self.metadata['class_names']
        report = classification_report(
            self.y_test, y_test_pred, 
            target_names=class_names, 
            output_dict=True
        )
        
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_test_pred, target_names=class_names))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_test_pred)
        
        # Save evaluation results
        evaluation = {
            'test_accuracy': test_accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'model_name': self.best_model_name
        }
        
        with open(os.path.join(self.models_path, 'evaluation.json'), 'w') as f:
            json.dump(evaluation, f, indent=2)
        
        # Plot confusion matrix
        self.plot_confusion_matrix(cm, class_names)
        
        return evaluation
    
    def plot_confusion_matrix(self, cm, class_names):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {self.best_model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        # Save plot
        plt.savefig(os.path.join(self.models_path, 'confusion_matrix.png'), dpi=300)
        print(f"Confusion matrix saved to: {os.path.join(self.models_path, 'confusion_matrix.png')}")
        plt.close()
    
    def save_model(self):
        """Save the trained model and metadata"""
        print("Saving model...")
        
        # Save the model
        model_path = os.path.join(self.models_path, 'best_model.pkl')
        joblib.dump(self.best_model, model_path)
        
        # Save model metadata
        model_info = {
            'model_name': self.best_model_name,
            'model_type': str(type(self.best_model)),
            'accuracy': self.best_score,
            'feature_names': self.metadata['feature_names'],
            'class_names': self.metadata['class_names'],
            'num_features': self.metadata['num_features'],
            'num_classes': self.metadata['num_classes'],
            'scaler_path': os.path.join(self.processed_data_path, 'scaler.pkl'),
            'label_encoder_path': os.path.join(self.processed_data_path, 'label_encoder.pkl')
        }
        
        with open(os.path.join(self.models_path, 'model_info.json'), 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"Model saved to: {model_path}")
        print(f"Model info saved to: {os.path.join(self.models_path, 'model_info.json')}")
    
    def train_complete_pipeline(self, tune_hyperparameters=True):
        """Complete training pipeline"""
        print("Starting complete training pipeline...")
        
        # Load data
        if not self.load_data():
            return False
        
        # Initialize models
        self.initialize_models()
        
        # Train and evaluate
        self.train_and_evaluate_models()
        
        # Hyperparameter tuning
        if tune_hyperparameters:
            self.hyperparameter_tuning()
        
        # Final evaluation
        self.final_evaluation()
        
        # Save model
        self.save_model()
        
        print("\nTraining pipeline completed successfully!")
        return True

def main():
    trainer = HandSignModelTrainer()
    
    print("Hand Sign Model Trainer")
    print("=======================")
    
    # Check if processed data exists
    if not os.path.exists(trainer.processed_data_path):
        print(f"Processed data directory not found: {trainer.processed_data_path}")
        print("Please run data preprocessing first")
        return
    
    required_files = ['X_train.npy', 'y_train.npy', 'metadata.json']
    for file in required_files:
        if not os.path.exists(os.path.join(trainer.processed_data_path, file)):
            print(f"Required file not found: {file}")
            print("Please run data preprocessing first")
            return
    
    # Ask user for hyperparameter tuning
    tune = input("Perform hyperparameter tuning? (y/n, default=y): ").strip().lower()
    tune_hyperparams = tune != 'n'
    
    try:
        success = trainer.train_complete_pipeline(tune_hyperparameters=tune_hyperparams)
        if success:
            print("\nModel training completed!")
            print("Your model is ready for use in the FastAPI backend.")
        else:
            print("Model training failed")
    except Exception as e:
        print(f"Error during training: {e}")

if __name__ == "__main__":
    main()
