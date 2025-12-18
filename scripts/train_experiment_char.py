
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
import sys
import os

# Import training utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train_baseline import texts_to_bow, load_vocab, read_split

def train_char_experiment():
    print("Loading data splits...")
    train_df = read_split(Path("data/processed/train_reviews.csv"))
    val_df = read_split(Path("data/processed/val_reviews.csv"))
    test_df = read_split(Path("data/processed/test_reviews.csv"))
    
    # Load vocab (needed for token_to_id structure, though we use char ngrams)
    print("Loading vocab...")
    token_to_id, vocab_meta = load_vocab(Path("models/logistic/tokenizer/vocab.json"))
    
    # Settings
    lowercase = True
    max_ngram = 2 # Ignored for char
    ngram_separator = "__"
    char_min_ngram = 3
    char_max_ngram = 5
    
    print("Generating Character Features...")
    x_train = texts_to_bow(train_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, 
                           feature_type="char", char_min_ngram=char_min_ngram, char_max_ngram=char_max_ngram)
    x_val = texts_to_bow(val_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, 
                         feature_type="char", char_min_ngram=char_min_ngram, char_max_ngram=char_max_ngram)
    x_test = texts_to_bow(test_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, 
                          feature_type="char", char_min_ngram=char_min_ngram, char_max_ngram=char_max_ngram)
    
    # TF-IDF
    print("Applying TF-IDF...")
    tfidf = TfidfTransformer()
    x_train = tfidf.fit_transform(x_train)
    x_val = tfidf.transform(x_val)
    x_test = tfidf.transform(x_test)
    
    # C Sweep
    c_values = [0.5, 1.0, 2.0, 4.0]
    results = {}
    
    for c in c_values:
        print(f"\nTraining with C={c}...")
        clf = LogisticRegression(
            max_iter=2000,
            multi_class='multinomial',
            solver='lbfgs',
            class_weight='balanced',
            C=c
        )
        clf.fit(x_train, train_df['label'])
        
        preds = clf.predict(x_test)
        macro_f1 = f1_score(test_df['label'], preds, average='macro')
        print(f"C={c} -> Macro F1: {macro_f1}")
        results[f"C{c}"] = macro_f1
        
        # Save metrics for each C
        metrics_path = Path(f"models/logistic/experiments/metrics_char_C{str(c).replace('.', '')}.json")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("w") as f:
            json.dump({"test": {"macro_f1": macro_f1}}, f, indent=2)

    print("\nSummary of C Sweep:")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    train_char_experiment()
