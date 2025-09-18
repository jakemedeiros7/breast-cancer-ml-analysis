#!/usr/bin/env python3
"""
Breast Cancer Classification Analysis
Comprehensive machine learning analysis using sklearn's breast cancer dataset
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
import os

warnings.filterwarnings('ignore')
plt.style.use('dark_background')

class BreastCancerAnalysis:
    def __init__(self):
        self.data = None
        self.X = None
        self.y = None
        self.feature_names = None
        self.target_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        
        # Create assets directory
        os.makedirs('assets', exist_ok=True)
        
        # Set plotting style
        plt.rcParams['figure.facecolor'] = '#1a1a1a'
        plt.rcParams['axes.facecolor'] = '#1a1a1a'
        plt.rcParams['axes.edgecolor'] = '#ffffff'
        plt.rcParams['axes.labelcolor'] = '#ffffff'
        plt.rcParams['text.color'] = '#ffffff'
        plt.rcParams['xtick.color'] = '#ffffff'
        plt.rcParams['ytick.color'] = '#ffffff'
        
    def load_data(self):
        """Load and prepare the breast cancer dataset"""
        cancer = load_breast_cancer()
        self.X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
        self.y = pd.Series(cancer.target, name='diagnosis')
        self.feature_names = cancer.feature_names
        self.target_names = cancer.target_names
        
        print("Dataset loaded successfully")
        print(f"Shape: {self.X.shape}")
        print(f"Target distribution:\n{pd.Series(self.y).value_counts()}")
        
    def exploratory_analysis(self):
        """Perform comprehensive exploratory data analysis"""
        
        # Overall data distribution
        fig, axes = plt.subplots(5, 6, figsize=(20, 16))
        fig.suptitle('Feature Distributions - All Data', fontsize=16, color='white', y=0.98)
        axes = axes.ravel()
        
        for idx, feature in enumerate(self.feature_names):
            axes[idx].hist(self.X[feature], bins=30, alpha=0.7, color='#87ceeb', edgecolor='white')
            axes[idx].set_title(feature, fontsize=10, color='white')
            axes[idx].tick_params(colors='white')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('assets/all_data_distribution.png', facecolor='#1a1a1a', 
                   bbox_inches='tight', dpi=150)
        plt.close()
        
        # Malignant cases (target = 0)
        malignant_data = self.X[self.y == 0]
        fig, axes = plt.subplots(5, 6, figsize=(20, 16))
        fig.suptitle('Feature Distributions - Malignant Cases', fontsize=16, color='#ff69b4', y=0.98)
        axes = axes.ravel()
        
        for idx, feature in enumerate(self.feature_names):
            axes[idx].hist(malignant_data[feature], bins=30, alpha=0.7, color='#ff69b4', edgecolor='white')
            axes[idx].set_title(feature, fontsize=10, color='white')
            axes[idx].tick_params(colors='white')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('assets/malignant_distribution.png', facecolor='#1a1a1a', 
                   bbox_inches='tight', dpi=150)
        plt.close()
        
        # Benign cases (target = 1)
        benign_data = self.X[self.y == 1]
        fig, axes = plt.subplots(5, 6, figsize=(20, 16))
        fig.suptitle('Feature Distributions - Benign Cases', fontsize=16, color='#98fb98', y=0.98)
        axes = axes.ravel()
        
        for idx, feature in enumerate(self.feature_names):
            axes[idx].hist(benign_data[feature], bins=30, alpha=0.7, color='#98fb98', edgecolor='white')
            axes[idx].set_title(feature, fontsize=10, color='white')
            axes[idx].tick_params(colors='white')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('assets/benign_distribution.png', facecolor='#1a1a1a', 
                   bbox_inches='tight', dpi=150)
        plt.close()
        
        # Summary statistics comparison
        summary_stats = pd.DataFrame({
            'All_Mean': self.X.mean(),
            'All_Std': self.X.std(),
            'Malignant_Mean': malignant_data.mean(),
            'Malignant_Std': malignant_data.std(),
            'Benign_Mean': benign_data.mean(),
            'Benign_Std': benign_data.std()
        })
        
        print("\nSummary Statistics:")
        print(summary_stats.round(3))
        
    def prepare_data(self):
        """Split and scale the data"""
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(self.X_train)
        X_test_scaled = self.scaler.transform(self.X_test)
        
        self.X_train = pd.DataFrame(X_train_scaled, columns=self.feature_names)
        self.X_test = pd.DataFrame(X_test_scaled, columns=self.feature_names)
        
        print(f"\nData split completed:")
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        
    def train_models(self):
        """Train and evaluate multiple classification models"""
        
        # Define models
        models = {
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Support Vector Machine': SVC(kernel='rbf', probability=True, random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
        }
        
        # Cross-validation setup
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Fit model
            model.fit(self.X_train, self.y_train)
            
            # Cross-validation scores
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=cv, scoring='accuracy')
            cv_roc_scores = cross_val_score(model, self.X_train, self.y_train, cv=cv, scoring='roc_auc')
            
            # Test predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Store results
            self.models[name] = model
            self.results[name] = {
                'cv_accuracy': cv_scores,
                'cv_roc_auc': cv_roc_scores,
                'test_accuracy': model.score(self.X_test, self.y_test),
                'test_roc_auc': roc_auc_score(self.y_test, y_pred_proba),
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'classification_report': classification_report(self.y_test, y_pred, output_dict=True),
                'confusion_matrix': confusion_matrix(self.y_test, y_pred)
            }
            
    def generate_performance_comparison(self):
        """Create comprehensive performance comparison visualizations"""
        
        # Model performance metrics
        metrics_data = []
        for name, results in self.results.items():
            metrics_data.append({
                'Model': name,
                'CV_Accuracy_Mean': results['cv_accuracy'].mean(),
                'CV_Accuracy_Std': results['cv_accuracy'].std(),
                'CV_ROC_AUC_Mean': results['cv_roc_auc'].mean(),
                'CV_ROC_AUC_Std': results['cv_roc_auc'].std(),
                'Test_Accuracy': results['test_accuracy'],
                'Test_ROC_AUC': results['test_roc_auc']
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # Performance comparison charts
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16, color='white')
        
        # Cross-validation accuracy
        models = metrics_df['Model']
        cv_acc = metrics_df['CV_Accuracy_Mean']
        cv_acc_std = metrics_df['CV_Accuracy_Std']
        
        axes[0, 0].bar(models, cv_acc, yerr=cv_acc_std, capsize=5, 
                      color=['#87ceeb', '#ff69b4', '#98fb98'], alpha=0.8, edgecolor='white')
        axes[0, 0].set_title('Cross-Validation Accuracy', color='white')
        axes[0, 0].set_ylabel('Accuracy', color='white')
        axes[0, 0].tick_params(colors='white')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Cross-validation ROC-AUC
        cv_roc = metrics_df['CV_ROC_AUC_Mean']
        cv_roc_std = metrics_df['CV_ROC_AUC_Std']
        
        axes[0, 1].bar(models, cv_roc, yerr=cv_roc_std, capsize=5, 
                      color=['#87ceeb', '#ff69b4', '#98fb98'], alpha=0.8, edgecolor='white')
        axes[0, 1].set_title('Cross-Validation ROC-AUC', color='white')
        axes[0, 1].set_ylabel('ROC-AUC', color='white')
        axes[0, 1].tick_params(colors='white')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Test set performance
        test_acc = metrics_df['Test_Accuracy']
        test_roc = metrics_df['Test_ROC_AUC']
        
        x = np.arange(len(models))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, test_acc, width, label='Accuracy', 
                      color='#87ceeb', alpha=0.8, edgecolor='white')
        axes[1, 0].bar(x + width/2, test_roc, width, label='ROC-AUC', 
                      color='#ff69b4', alpha=0.8, edgecolor='white')
        axes[1, 0].set_title('Test Set Performance', color='white')
        axes[1, 0].set_ylabel('Score', color='white')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(models)
        axes[1, 0].legend()
        axes[1, 0].tick_params(colors='white')
        axes[1, 0].grid(True, alpha=0.3)
        
        # ROC Curves
        for name, results in self.results.items():
            fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
            axes[1, 1].plot(fpr, tpr, linewidth=2, 
                          label=f"{name} (AUC = {results['test_roc_auc']:.3f})")
        
        axes[1, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[1, 1].set_title('ROC Curves', color='white')
        axes[1, 1].set_xlabel('False Positive Rate', color='white')
        axes[1, 1].set_ylabel('True Positive Rate', color='white')
        axes[1, 1].legend()
        axes[1, 1].tick_params(colors='white')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('assets/model_comparison.png', facecolor='#1a1a1a', 
                   bbox_inches='tight', dpi=150)
        plt.close()
        
        # Confusion matrices
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Confusion Matrices', fontsize=16, color='white')
        
        colors = ['Blues', 'Reds', 'Greens']
        for idx, (name, results) in enumerate(self.results.items()):
            cm = results['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap=colors[idx], 
                       ax=axes[idx], cbar_kws={'label': 'Count'})
            axes[idx].set_title(name, color='white')
            axes[idx].set_xlabel('Predicted', color='white')
            axes[idx].set_ylabel('Actual', color='white')
            axes[idx].tick_params(colors='white')
        
        plt.tight_layout()
        plt.savefig('assets/confusion_matrices.png', facecolor='#1a1a1a', 
                   bbox_inches='tight', dpi=150)
        plt.close()
        
        return metrics_df
        
    def generate_report(self, metrics_df):
        """Generate comprehensive analysis report"""
        
        print("\n" + "="*80)
        print("BREAST CANCER CLASSIFICATION ANALYSIS REPORT")
        print("="*80)
        
        print(f"\nDataset Overview:")
        print(f"- Total samples: {len(self.X)}")
        print(f"- Features: {len(self.feature_names)}")
        print(f"- Malignant cases: {sum(self.y == 0)} ({sum(self.y == 0)/len(self.y)*100:.1f}%)")
        print(f"- Benign cases: {sum(self.y == 1)} ({sum(self.y == 1)/len(self.y)*100:.1f}%)")
        
        print(f"\nModel Performance Summary:")
        print(metrics_df.round(4))
        
        # Find best model
        best_model = metrics_df.loc[metrics_df['Test_ROC_AUC'].idxmax(), 'Model']
        best_score = metrics_df.loc[metrics_df['Test_ROC_AUC'].idxmax(), 'Test_ROC_AUC']
        
        print(f"\nBest performing model: {best_model}")
        print(f"Test ROC-AUC Score: {best_score:.4f}")
        
        print("\nDetailed Classification Reports:")
        for name, results in self.results.items():
            print(f"\n{name}:")
            print(f"Cross-validation Accuracy: {results['cv_accuracy'].mean():.4f} ± {results['cv_accuracy'].std():.4f}")
            print(f"Cross-validation ROC-AUC: {results['cv_roc_auc'].mean():.4f} ± {results['cv_roc_auc'].std():.4f}")
            print(f"Test Accuracy: {results['test_accuracy']:.4f}")
            print(f"Test ROC-AUC: {results['test_roc_auc']:.4f}")
            
            # Classification metrics
            report = results['classification_report']
            print(f"Precision (Malignant): {report['0']['precision']:.4f}")
            print(f"Recall (Malignant): {report['0']['recall']:.4f}")
            print(f"F1-Score (Malignant): {report['0']['f1-score']:.4f}")
        
    def run_complete_analysis(self):
        """Execute the complete analysis pipeline"""
        print("Starting Breast Cancer Classification Analysis...")
        
        # Load and explore data
        self.load_data()
        self.exploratory_analysis()
        
        # Prepare and train models
        self.prepare_data()
        self.train_models()
        
        # Generate comparisons and report
        metrics_df = self.generate_performance_comparison()
        self.generate_report(metrics_df)
        
        print("\nAnalysis complete! Check the 'assets' folder for generated visualizations.")
        print("Run the HTML page to view the complete results.")

if __name__ == "__main__":
    analysis = BreastCancerAnalysis()
    analysis.run_complete_analysis()