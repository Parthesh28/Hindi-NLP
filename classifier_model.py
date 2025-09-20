# -*- coding: utf-8 -*-
"""
Simplified Hindi news text classification model training.
Uses only Logistic Regression with raw 'Content' and n-gram range (1, 3).
No stopword removal or tokenization needed.
"""
import os
import pandas as pd
import joblib
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report

# --- CONFIGURATION ---
DATASET_PATH = './hindi2vec/hindi_news_dataset.csv'
OUTPUT_DIR = 'hindi_classifier_model'

def load_and_preprocess_data(dataset_path):
    """Loads, cleans, and preprocesses the Hindi news dataset."""
    print("Loading and preprocessing data...")
    
    # Load dataset and keep only necessary columns
    df = pd.read_csv(dataset_path)
    df = df[['Content', 'News Categories']].copy()
    df['Content'].fillna('', inplace=True)
    
    # Convert category strings to lists and filter top 20
    df['News Categories'] = df['News Categories'].apply(eval)
    df['News Categories Tuple'] = df['News Categories'].apply(tuple)
    top_20_categories = df['News Categories Tuple'].value_counts().head(20).index
    
    original_size = len(df)
    df = df[df['News Categories Tuple'].isin(top_20_categories)].reset_index(drop=True)
    print(f"Dataset size reduced from {original_size} to {len(df)} articles.")
    
    return df[['Content', 'News Categories']]

def main():
    """Main training workflow."""
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load and preprocess data
    df = load_and_preprocess_data(DATASET_PATH)
    
    # Prepare features and labels
    X = df['Content']  # Use raw content directly
    y_labels = df['News Categories']
    
    # Train-test split
    X_train, X_test, y_train_labels, y_test_labels = train_test_split(
        X, y_labels, test_size=0.2, random_state=42, stratify=df['News Categories'].astype(str)
    )
    
    # Vectorization and label binarization
    print("Vectorizing text and binarizing labels...")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 3))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    mlb = MultiLabelBinarizer()
    y_train_bin = mlb.fit_transform(y_train_labels)
    y_test_bin = mlb.transform(y_test_labels)
    
    # Train Logistic Regression with GridSearch
    print("Training Logistic Regression model...")
    model = OneVsRestClassifier(LogisticRegression(max_iter=500, random_state=42))
    param_grid = {
        'estimator__C': [10, 100],
        'estimator__solver': ['liblinear', 'saga']
    }
    
    grid_search = GridSearchCV(model, param_grid, cv=3, scoring='accuracy', verbose=1, n_jobs=-1)
    grid_search.fit(X_train_tfidf, y_train_bin)
    
    # Evaluation
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV accuracy: {grid_search.best_score_:.4f}")
    
    y_pred = grid_search.predict(X_test_tfidf)
    report = classification_report(y_test_bin, y_pred, target_names=mlb.classes_, zero_division=0)
    print("Classification Report:\n", report)
    
    # Save models
    joblib.dump(grid_search.best_estimator_, os.path.join(OUTPUT_DIR, 'model.joblib'))
    joblib.dump(tfidf, os.path.join(OUTPUT_DIR, 'tfidf_vectorizer.joblib'))
    joblib.dump(mlb, os.path.join(OUTPUT_DIR, 'multi_label_binarizer.joblib'))
    
    print(f"Models saved to {OUTPUT_DIR}/")
    print("Training complete!")

if __name__ == '__main__':
    main()