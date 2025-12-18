
import pandas as pd
import joblib
import json
from pathlib import Path
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
import sys
import os

# Import training utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train_baseline import texts_to_bow, load_vocab, read_split

def train_ensemble():
    print("Loading data splits...")
    train_df = read_split(Path("data/processed/train_reviews.csv"))
    val_df = read_split(Path("data/processed/val_reviews.csv"))
    test_df = read_split(Path("data/processed/test_reviews.csv"))
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Load vocab
    print("Loading vocab...")
    token_to_id, vocab_meta = load_vocab(Path("models/logistic/tokenizer/vocab.json"))
    
    # --- Feature 1: Word N-grams (Baseline) ---
    print("Generating Word Features...")
    lowercase = True
    max_ngram = 2
    ngram_separator = "__"
    
    x_train_word = texts_to_bow(train_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, feature_type="word")
    x_val_word = texts_to_bow(val_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, feature_type="word")
    x_test_word = texts_to_bow(test_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, feature_type="word")
    
    # --- Feature 2: Character N-grams ---
    print("Generating Character Features...")
    # Using settings from previous char experiments (C=2.0 usually good, but we stick to C=1.0 for fair comparison)
    char_min_ngram = 3
    char_max_ngram = 5
    
    x_train_char = texts_to_bow(train_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, 
                                feature_type="char", char_min_ngram=char_min_ngram, char_max_ngram=char_max_ngram)
    x_val_char = texts_to_bow(val_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, 
                              feature_type="char", char_min_ngram=char_min_ngram, char_max_ngram=char_max_ngram)
    x_test_char = texts_to_bow(test_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, 
                               feature_type="char", char_min_ngram=char_min_ngram, char_max_ngram=char_max_ngram)

    # --- Combine Features ---
    print("Combining Features (Word + Char)...")
    x_train_combined = hstack([x_train_word, x_train_char])
    x_val_combined = hstack([x_val_word, x_val_char])
    x_test_combined = hstack([x_test_word, x_test_char])
    
    # TF-IDF on Combined
    print("Applying TF-IDF...")
    tfidf = TfidfTransformer()
    x_train_final = tfidf.fit_transform(x_train_combined)
    x_val_final = tfidf.transform(x_val_combined)
    x_test_final = tfidf.transform(x_test_combined)
    
    # Train
    print("Training Logistic Regression (Ensemble)...")
    clf = LogisticRegression(
        max_iter=2000,
        multi_class='multinomial',
        solver='lbfgs',
        class_weight='balanced',
        C=1.0
    )
    clf.fit(x_train_final, train_df['label'])
    
    # Evaluate
    print("\n=== TEST REPORT (Ensemble: Word + Char) ===")
    preds = clf.predict(x_test_final)
    print(classification_report(test_df['label'], preds))
    
    macro_f1 = f1_score(test_df['label'], preds, average='macro')
    print(f"Macro F1: {macro_f1}")
    
    # Save metrics for comparison
    metrics = {
        "test": {
            "macro_f1": macro_f1
        }
    }
    out_path = Path("models/logistic/experiments/metrics_ensemble.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {out_path}")

if __name__ == "__main__":
    train_ensemble()
