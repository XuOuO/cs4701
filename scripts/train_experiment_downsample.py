
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.utils import resample
import sys
import os

# Import training utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train_baseline import texts_to_bow, load_vocab, read_split

def train_downsample_experiment():
    print("Loading data splits...")
    train_df = read_split(Path("data/processed/train_reviews.csv"))
    val_df = read_split(Path("data/processed/val_reviews.csv"))
    test_df = read_split(Path("data/processed/test_reviews.csv"))
    
    print("Original Train Distribution:")
    print(train_df['label'].value_counts())
    
    # Downsample Positive Class
    print("\nDownsampling Positive class...")
    train_pos = train_df[train_df['label'] == 'positive']
    train_neg = train_df[train_df['label'] == 'negative']
    train_neu = train_df[train_df['label'] == 'neutral']
    
    # Target size: Match the size of the Neutral class (or Negative, whichever is larger/smaller? 
    # Usually match majority to minority, or some ratio. 
    # Let's match Neutral size roughly, or just reduce Positive by half.
    # The prompt says "downsampling the positive class only". 
    # Let's aim to balance it with Neutral/Negative.
    # Neg: ~3400, Neu: ~7000, Pos: ~10000.
    # Let's downsample Pos to match Neu (~7000).
    
    target_n = len(train_neu)
    train_pos_downsampled = resample(train_pos, 
                                     replace=False, 
                                     n_samples=target_n, 
                                     random_state=42)
    
    train_df_downsampled = pd.concat([train_neg, train_neu, train_pos_downsampled])
    train_df_downsampled = train_df_downsampled.sample(frac=1, random_state=42).reset_index(drop=True) # Shuffle
    
    print("New Train Distribution:")
    print(train_df_downsampled['label'].value_counts())
    
    # Load vocab
    print("\nLoading vocab...")
    token_to_id, vocab_meta = load_vocab(Path("models/logistic/tokenizer/vocab.json"))
    
    # Vectorize
    print("Vectorizing...")
    lowercase = True
    max_ngram = 2
    ngram_separator = "__"
    
    x_train = texts_to_bow(train_df_downsampled['text'], token_to_id, lowercase, max_ngram, ngram_separator, feature_type="word")
    x_val = texts_to_bow(val_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, feature_type="word")
    x_test = texts_to_bow(test_df['text'], token_to_id, lowercase, max_ngram, ngram_separator, feature_type="word")
    
    # TF-IDF
    print("Applying TF-IDF...")
    tfidf = TfidfTransformer()
    x_train = tfidf.fit_transform(x_train)
    x_val = tfidf.transform(x_val)
    x_test = tfidf.transform(x_test)
    
    # Train
    print("Training Logistic Regression (Downsampled)...")
    clf = LogisticRegression(
        max_iter=2000,
        multi_class='multinomial',
        solver='lbfgs',
        class_weight='balanced', # Still keep balanced to handle remaining diffs
        C=1.0
    )
    clf.fit(x_train, train_df_downsampled['label'])
    
    # Evaluate
    print("\n=== TEST REPORT (Downsampled) ===")
    preds = clf.predict(x_test)
    print(classification_report(test_df['label'], preds))
    
    macro_f1 = f1_score(test_df['label'], preds, average='macro')
    print(f"Macro F1: {macro_f1}")
    
    # Save metrics
    metrics = {
        "test": {
            "macro_f1": macro_f1
        }
    }
    out_path = Path("models/logistic/experiments/metrics_downsampled.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {out_path}")

if __name__ == "__main__":
    train_downsample_experiment()
