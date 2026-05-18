from model import SentimentSVM
import pandas as pd

# Test predict_csv method
try:
    print("Initializing SVM...")
    svm = SentimentSVM()

    print("Testing predict_csv with test_data.csv...")
    results = svm.predict_csv('test_data.csv')

    print("✓ Prediction successful!")
    print(f"Results shape: {results.shape}")
    print(f"Columns: {list(results.columns)}")
    print("First 5 results:")
    print(results.head())

except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()