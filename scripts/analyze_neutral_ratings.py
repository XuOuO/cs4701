
import joblib
import pandas as pd
import sys
import os
from pathlib import Path
from sklearn.metrics import confusion_matrix

# Add current directory to path to import from train_baseline
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train_baseline import texts_to_bow

def analyze():
    print("Loading model...")
    artifact = joblib.load('models/logistic/v1/model.joblib')
    model = artifact['model']
    token_to_id = artifact['token_to_id']
    cfg = artifact.get('tokenizer_config', {})
    use_tfidf = artifact.get('tfidf', False)
    tfidf_transformer = artifact.get('tfidf_transformer')
    lowercase = cfg.get('lowercase', True)
    max_ngram = cfg.get('max_ngram', 1)
    ngram_separator = cfg.get('ngram_separator', '__')
    feature_type = artifact.get('feature_type', 'word')
    char_min_ngram = artifact.get('char_min_ngram', 3)
    char_max_ngram = artifact.get('char_max_ngram', 5)

    print("Loading test data...")
    df = pd.read_csv('data/processed/test_reviews.csv')
    
    # Vectorize
    print("Vectorizing...")
    X = texts_to_bow(
        df['text'].fillna('').astype(str),
        token_to_id,
        lowercase,
        max_ngram,
        ngram_separator,
        feature_type=feature_type,
        char_min_ngram=char_min_ngram,
        char_max_ngram=char_max_ngram,
    )
    if use_tfidf and tfidf_transformer:
        X = tfidf_transformer.transform(X)
        
    print("Predicting...")
    preds = model.predict(X)
    df['predicted'] = preds
    
    # Pivot table: Rating vs Predicted
    print("\n=== Distribution of Predictions by Star Rating ===")
    pivot = pd.crosstab(df['rating'], df['predicted'], margins=True)
    print(pivot)
    
    print("\n=== Normalized Distribution (Row %) ===")
    pivot_norm = pd.crosstab(df['rating'], df['predicted'], normalize='index').round(3) * 100
    print(pivot_norm)
    
    # Check specific confusion: 4 stars
    print("\n=== 4-Star Reviews Analysis ===")
    four_stars = df[df['rating'] == 4.0]
    print(f"Total 4-star reviews: {len(four_stars)}")
    print(four_stars['predicted'].value_counts(normalize=True).round(3) * 100)
    
    # Check specific confusion: 3 stars
    print("\n=== 3-Star Reviews Analysis ===")
    three_stars = df[df['rating'] == 3.0]
    print(f"Total 3-star reviews: {len(three_stars)}")
    print(three_stars['predicted'].value_counts(normalize=True).round(3) * 100)

if __name__ == "__main__":
    analyze()
