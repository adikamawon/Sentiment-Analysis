from model import SentimentSVM
import os
import pandas as pd

dataset_path = r'c:\xampp\htdocs\nanda\uploads\scraper1000.csv'

if os.path.exists(dataset_path):
    df = pd.read_csv(dataset_path)
    # Take first 100 rows for quick test
    df_small = df.head(100)
    df_small.to_csv('temp_small.csv', index=False)
    
    print(f"Starting quick training with 100 rows...")
    svm = SentimentSVM()
    accuracy = svm.train('temp_small.csv')
    print(f"Quick training completed!")
    print(f"Model Accuracy (100 rows): {accuracy * 100:.2f}%")
    os.remove('temp_small.csv')
else:
    print(f"Dataset not found")
