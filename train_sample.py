import pandas as pd
from model import SentimentSVM
import os

# Sample Indonesian sentiment data
data = {
    'text': [
        "Saya sangat senang hari ini", "Produk ini sangat bagus dan berkualitas", "Pelayanannya sangat ramah",
        "Aplikasi ini memudahkan hidup saya", "Luar biasa, saya suka sekali", "Pengiriman cepat dan aman",
        "Saya kecewa dengan layanan ini", "Barangnya rusak saat sampai", "Sangat buruk, tidak rekomended",
        "Pelayanannya sangat lambat", "Aplikasi ini sering error", "Saya benci produk ini",
        "Hari yang sangat menyedihkan", "Tidak sesuai dengan deskripsi", "Jangan beli di sini",
        "Sangat puas dengan hasilnya", "Mantap banget pokoknya", "Bagus sekali barangnya",
        "Kurang memuaskan", "Jelek sekali kualitasnya"
    ],
    'sentiment': [
        'positif', 'positif', 'positif', 'positif', 'positif', 'positif',
        'negatif', 'negatif', 'negatif', 'negatif', 'negatif', 'negatif',
        'negatif', 'negatif', 'negatif', 'positif', 'positif', 'positif',
        'negatif', 'negatif'
    ]
}

df = pd.DataFrame(data)
df.to_csv('scraper1000.csv', index=False)

svm = SentimentSVM()
accuracy = svm.train('scraper1000.csv')
print(f"Model trained with accuracy: {accuracy}")
