import pandas as pd
import os

file_path = r'c:\xampp\htdocs\nanda\uploads\scraper1000.csv'
if os.path.exists(file_path):
    df = pd.read_csv(file_path)
    print("Columns:", df.columns.tolist())
    print("\nHead 5:")
    print(df.head())
    if 'Rating' in df.columns:
        print("\nRating Counts:")
        print(df['Rating'].value_counts())
    else:
        print("\nNo 'Rating' column found.")
else:
    print("File not found.")
