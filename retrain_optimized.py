from model import SentimentSVM
import os

# Dataset path
dataset_path = r'c:\xampp\htdocs\nanda\uploads\scraper1000.csv'

if os.path.exists(dataset_path):
    print(f"Starting training with dataset: {dataset_path}")
    svm = SentimentSVM()
    # Training will auto-detect 'Review Text' and 'Rating'
    accuracy = svm.train(dataset_path)
    print(f"Training completed!")
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
else:
    print(f"Dataset not found at {dataset_path}")
