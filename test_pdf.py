import pandas as pd
from model import SentimentSVM
import os

# Test PDF generation
def test_pdf_generation():
    # Create sample data
    sample_data = {
        'text': [
            'Aplikasi ini sangat bagus dan membantu sekali',
            'Sangat jelek aplikasi nya, sering error',
            'Lumayan lah bisa digunakan',
            'Mantap aplikasi nya, recommended',
            'Kecewa dengan performa aplikasi ini'
        ],
        'predicted_sentiment': ['positif', 'negatif', 'positif', 'positif', 'negatif']
    }

    df = pd.DataFrame(sample_data)

    # Initialize SVM
    svm = SentimentSVM()

    # Generate PDF
    output_path = 'test_report.pdf'
    success = svm.generate_pdf_report(df, output_path)

    if success and os.path.exists(output_path):
        print(f"✓ PDF berhasil dibuat: {output_path}")
        print(f"Ukuran file: {os.path.getsize(output_path)} bytes")
    else:
        print("✗ Gagal membuat PDF")

if __name__ == "__main__":
    test_pdf_generation()