"""
Script untuk mengecek akurasi sebenarnya dari model pada dataset dengan labels
"""
import os
from model import SentimentSVM

# Initialize model
svm = SentimentSVM()

# List dataset yang tersedia dengan labels
datasets = [
    ('uploads/scraper1000.csv', 'Review Text', 'Rating'),
    ('uploads/ScraperUlasan.csv', 'Review Text', 'Rating'),
    ('uploads/data_ulasan_efootball_2026.csv', 'Review Text', 'Rating'),
]

print("=" * 70)
print("EVALUASI AKURASI MODEL SVM PADA BERBAGAI DATASET")
print("=" * 70)

for data_path, text_col, label_col in datasets:
    full_path = os.path.join(os.path.dirname(__file__), data_path)
    
    if not os.path.exists(full_path):
        print(f"\n[SKIP] File tidak ditemukan: {data_path}")
        continue
    
    print(f"\n{'='*70}")
    print(f"Dataset: {data_path}")
    print(f"{'='*70}")
    
    try:
        accuracy, report = svm.evaluate_on_data(full_path, text_col=text_col, label_col=label_col)
        
        if accuracy is not None:
            print(f"\n✓ AKURASI: {accuracy * 100:.2f}%")
            print(f"\nDetailed Report:\n{report}")
        else:
            print(f"\n✗ Gagal menghitung akurasi untuk dataset ini")
            
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*70}")
print("SELESAI")
print(f"{'='*70}")
