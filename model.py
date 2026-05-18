import pandas as pd
import re
import joblib
import os
import io
import base64
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Download NLTK stopwords
nltk.download('stopwords')

class SentimentSVM:
    def __init__(self, model_path=None, vectorizer_path=None, kamus_baku_path=None):
        # Set default paths to absolute paths to avoid issues with working directory
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = model_path if model_path else os.path.join(base_dir, 'svm_model.pkl')
        self.vectorizer_path = vectorizer_path if vectorizer_path else os.path.join(base_dir, 'tfidf_vectorizer.pkl')
        
        self.model = None
        self.vectorizer = None
        self.stemmer = StemmerFactory().create_stemmer()
        self.stop_words = set(stopwords.words('indonesian'))
        # Pertahankan kata negasi agar tidak dihapus saat stopword removal
        words_to_keep = {'tidak', 'bukan', 'belum'}
        self.stop_words = self.stop_words - words_to_keep
        # Add some common custom stopwords that might be noisy
        self.stop_words.update(['yg', 'dg', 'rt', 'nya', 'nih', 'sih', 'ke', 'di', 'dari', 'tersebut'])
        
        # Slang dictionary for better accuracy
        self.slang_dict = {
            'gak': 'tidak', 'nggak': 'tidak', 'tdk': 'tidak', 'tp': 'tapi',
            'bgt': 'banget', 'udh': 'sudah', 'udah': 'sudah', 'sdh': 'sudah',
            'jd': 'jadi', 'klo': 'kalau', 'kalo': 'kalau', 'krn': 'karena',
            'mantap': 'bagus', 'mantaff': 'bagus', 'oke': 'bagus', 'ok': 'bagus',
            'apk': 'aplikasi', 'moga': 'semoga', 'mks': 'terima kasih',
            'makasih': 'terima kasih', 'thanks': 'terima kasih', 'trims': 'terima kasih'
        }
        
        # Kamus kata baku dari Excel (multiple files)
        self.kamus_baku = {}
        self.load_multiple_kamus_baku()
        
        # Stemming cache to speed up processing
        self.stem_cache = {}
        
        # Load pre-trained model if exists
        if os.path.exists(self.model_path) and os.path.exists(self.vectorizer_path):
            try:
                print(f"[DEBUG] Loading model from {self.model_path}")
                print(f"[DEBUG] Model file size: {os.path.getsize(self.model_path)} bytes")
                self.model = joblib.load(self.model_path)
                print(f"[DEBUG] Model type: {type(self.model)}")
                print(f"[DEBUG] Model classes: {self.model.classes_ if hasattr(self.model, 'classes_') else 'N/A'}")
                
                print(f"[DEBUG] Loading vectorizer from {self.vectorizer_path}")
                print(f"[DEBUG] Vectorizer file size: {os.path.getsize(self.vectorizer_path)} bytes")
                self.vectorizer = joblib.load(self.vectorizer_path)
                print(f"[DEBUG] Vectorizer type: {type(self.vectorizer)}")
                print(f"[DEBUG] Vectorizer vocab size: {len(self.vectorizer.vocabulary_) if hasattr(self.vectorizer, 'vocabulary_') else 'N/A'}")
                
                print(f"✓ Model loaded successfully from {self.model_path}")
            except Exception as e:
                print(f"✗ Error loading model: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"Model files not found at {self.model_path} or {self.vectorizer_path}")

    def load_multiple_kamus_baku(self):
        """Load multiple kamus kata baku dari file Excel"""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        kamus_files = [
            os.path.join(base_dir, 'kamuskatabaku.xlsx'),
            os.path.join(base_dir, 'kamusjawa.xlsx')
        ]
        
        total_loaded = 0
        for file_path in kamus_files:
            if os.path.exists(file_path):
                try:
                    df = pd.read_excel(file_path)
                    
                    # Cek berbagai kemungkinan nama kolom
                    possible_cols = [
                        ('tidak_baku', 'kata_baku'),
                        ('tidakbaku', 'katabaku'),
                        ('kata_tidak_baku', 'kata_baku'),
                        ('informal', 'formal'),
                        ('slang', 'baku')
                    ]
                    
                    source_col, target_col = None, None
                    for src, tgt in possible_cols:
                        if src in df.columns and tgt in df.columns:
                            source_col, target_col = src, tgt
                            break
                    
                    if source_col and target_col:
                        # Gabungkan dengan kamus yang sudah ada
                        new_kamus = dict(zip(df[source_col].str.lower(), df[target_col].str.lower()))
                        self.kamus_baku.update(new_kamus)
                        total_loaded += len(new_kamus)
                        print(f"✓ Kamus dari {os.path.basename(file_path)}: {len(new_kamus)} kata")
                    else:
                        print(f"Warning: Kolom yang diperlukan tidak ditemukan di {file_path}. Kolom tersedia: {list(df.columns)}")
                        
                except Exception as e:
                    print(f"✗ Error loading kamus {file_path}: {e}")
            else:
                print(f"File kamus tidak ditemukan: {file_path}")
        
        if total_loaded > 0:
            print(f"✓ Total kamus kata baku berhasil dimuat: {total_loaded} kata dari {len([f for f in kamus_files if os.path.exists(f)])} file")
        else:
            print("Tidak ada kamus kata baku yang berhasil dimuat")

    def load_kamus_baku(self, file_path):
        """Load kamus kata baku dari file Excel tunggal (untuk kompatibilitas)"""
        try:
            df = pd.read_excel(file_path)
            
            # Cek berbagai kemungkinan nama kolom
            possible_cols = [
                ('tidak_baku', 'kata_baku'),
                ('tidakbaku', 'katabaku'),
                ('kata_tidak_baku', 'kata_baku'),
                ('informal', 'formal'),
                ('slang', 'baku')
            ]
            
            source_col, target_col = None, None
            for src, tgt in possible_cols:
                if src in df.columns and tgt in df.columns:
                    source_col, target_col = src, tgt
                    break
            
            if source_col and target_col:
                self.kamus_baku = dict(zip(df[source_col].str.lower(), df[target_col].str.lower()))
                print(f"✓ Kamus kata baku berhasil dimuat: {len(self.kamus_baku)} kata dari {file_path}")
            else:
                print(f"Warning: Kolom yang diperlukan tidak ditemukan. Kolom tersedia: {list(df.columns)}")
                self.kamus_baku = {}
                
        except Exception as e:
            print(f"✗ Error loading kamus kata baku: {e}")
            self.kamus_baku = {}

    def update_kamus_baku(self, file_path):
        """Update kamus kata baku dari file Excel baru"""
        self.load_kamus_baku(file_path)

    def normalize_sentiment_label(self, label):
        if not isinstance(label, str):
            label = str(label)
        label = label.strip().lower()
        mapping = {
            'positive': 'positif',
            'negative': 'negatif',
            'pos': 'positif',
            'neg': 'negatif',
            'positif': 'positif',
            'negatif': 'negatif'
        }
        if label in mapping:
            return mapping[label]
        if 'posit' in label:
            return 'positif'
        if 'negat' in label:
            return 'negatif'
        return label

    def preprocess_text(self, text, use_stemming=True):
        if not isinstance(text, str):
            return ""
        # Lowercase
        text = text.lower()
        # Remove URLs, mentions, and hashtags + numbers and punctuation in one regex
        text = re.sub(r'http\S+|www\S+|@\S+|#\S+|[^a-zA-Z\s]', '', text)
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Normalisasi kata baku (sebelum tokenizing)
        if self.kamus_baku:
            # Ganti kata tidak baku dengan kata baku dalam text utuh
            words = text.split()
            normalized_words = [self.kamus_baku.get(word, word) for word in words]
            text = " ".join(normalized_words)
        
        # Tokenization
        tokens = text.split()
        
        # Slang replacement
        tokens = [self.slang_dict.get(word, word) for word in tokens]
        
        # Stopword removal
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        
        # Stemming with cache (Crucial for speed)
        if use_stemming:
            stemmed_tokens = []
            for word in tokens:
                if word not in self.stem_cache:
                    self.stem_cache[word] = self.stemmer.stem(word)
                stemmed_tokens.append(self.stem_cache[word])
            tokens = stemmed_tokens
            
        return " ".join(tokens)

    def train(self, data_path, text_col=None, label_col=None):
        # Read CSV
        df = pd.read_csv(data_path)
        
        # Auto-detect text column
        if text_col is None or text_col not in df.columns:
            possible_text_cols = ['Review Text', 'text', 'review', 'content', 'tweet', 'comment', 'teks', 'ulasan']
            for col in possible_text_cols:
                if col in df.columns:
                    text_col = col
                    break
            if text_col is None:
                for col in df.columns:
                    if df[col].dtype == 'object':
                        text_col = col
                        break

        # Auto-detect label column
        if label_col is None or label_col not in df.columns:
            possible_label_cols = ['Rating', 'sentiment', 'label', 'target', 'category', 'sentimen', 'rating']
            for col in possible_label_cols:
                if col in df.columns:
                    label_col = col
                    break

        if not text_col or not label_col:
            raise ValueError(f"Could not find required columns (text/label). Available: {', '.join(df.columns)}")

        # Map Rating to Sentiment if necessary
        if label_col == 'Rating' or df[label_col].dtype in ['int64', 'float64']:
            # Assume 4-5 is positif, 1-2 is negatif, 3 is netral
            df['target_sentiment'] = df[label_col].apply(lambda x: 'positif' if x >= 4 else ('negatif' if x <= 2 else 'netral'))
            df = df[df['target_sentiment'] != 'netral']
            label_col = 'target_sentiment'

        # Remove duplicate reviews before training
        if text_col in df.columns:
            before = len(df)
            df = df.drop_duplicates(subset=[text_col], keep='first').reset_index(drop=True)
            after = len(df)
            print(f"Removed duplicates: {before - after} rows, remaining {after} rows")

        # Preprocessing (Optimized Stemming)
        print("Cleaning and Stemming text (Optimizing for maximum accuracy)...")
        
        # 1. Basic cleaning first
        df['temp_clean'] = df[text_col].apply(lambda x: self.preprocess_text(x, use_stemming=False))
        
        # 2. Extract all unique words from the cleaned text
        all_words = set()
        for text in df['temp_clean']:
            all_words.update(text.split())
        
        # 3. Stem only unique words
        print(f"Stemming {len(all_words)} unique words...")
        for word in all_words:
            if word not in self.stem_cache:
                self.stem_cache[word] = self.stemmer.stem(word)
        
        # 4. Map back to the dataframe
        def apply_stem_cache(text):
            tokens = text.split()
            return " ".join([self.stem_cache.get(word, word) for word in tokens])
            
        df['cleaned_text'] = df['temp_clean'].apply(apply_stem_cache)
        df.drop(columns=['temp_clean'], inplace=True)
        
        # Prepare features and labels
        X_text = df['cleaned_text']
        y = df[label_col]

        # Split data 80/20, preserving label distribution
        X_train, X_test, y_train, y_test = train_test_split(X_text, y, test_size=0.2, random_state=42, stratify=y)
        print(f"Training size: {len(X_train)}, Testing size: {len(X_test)}")

        # Vectorization with TF-IDF on training text only
        self.vectorizer = TfidfVectorizer(max_features=5000)
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)

        # Train SVM with linear kernel
        self.model = SVC(kernel='linear', C=1.0, probability=True)
        self.model.fit(X_train_tfidf, y_train)

        # Predict on test data
        print('Model SVM berhasil dilatih!')
        y_pred = self.model.predict(X_test_tfidf)

        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        print(f'Akurasi Model SVM: {accuracy * 100:.2f}%')

        # Classification report
        report = classification_report(y_test, y_pred, digits=4)
        print('Classification Report:')
        print(report)

        # Confusion matrix image
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.model.classes_, yticklabels=self.model.classes_)
        plt.title('Confusion Matrix SVM')
        plt.xlabel('Prediksi')
        plt.ylabel('Aktual')

        img = io.BytesIO()
        plt.savefig(img, format='PNG', bbox_inches='tight')
        plt.close()
        img.seek(0)
        cm_plot_url = base64.b64encode(img.getvalue()).decode()

        # Save model and vectorizer
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.vectorizer, self.vectorizer_path)

        return {
            'accuracy': accuracy,
            'confusion_matrix': cm_plot_url,
            'classification_report': report
        }

    def retrain_model(self, data_path, text_col=None, label_col=None):
        # Alias for train to match Colab pipeline naming
        return self.train(data_path, text_col=text_col, label_col=label_col)

    def predict_csv(self, data_path, text_col=None):
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model has not been trained yet.")
        
        print(f"\n[DEBUG] ============ PREDICT CSV START ============")
        print(f"[DEBUG] CSV file: {data_path}")

        df = pd.read_csv(data_path)
        print(f"[DEBUG] CSV loaded. Shape: {df.shape}")
        print(f"[DEBUG] Columns: {list(df.columns)}")
        print(f"[DEBUG] First row:\n{df.iloc[0] if len(df) > 0 else 'Empty'}")
        
        # Auto-detect text column if not provided or not found
        if text_col is None or text_col not in df.columns:
            possible_cols = ['Review Text', 'text', 'review', 'content', 'tweet', 'comment', 'teks', 'ulasan']
            found_col = None
            for col in possible_cols:
                if col in df.columns:
                    found_col = col
                    print(f"[DEBUG] Found text column: {found_col}")
                    break
            
            if found_col:
                text_col = found_col
            else:
                # Fallback to the first column that contains strings
                for col in df.columns:
                    if df[col].dtype == 'object':
                        text_col = col
                        print(f"[DEBUG] Fallback to object column: {text_col}")
                        break
                
                if not text_col:
                    raise ValueError(f"Could not find a text column in CSV. Available columns: {', '.join(df.columns)}")
        
        print(f"[DEBUG] Using text column: {text_col}")

        # Preprocessing (Optimized Stemming) - Batch processing
        # 1. Basic cleaning first
        print(f"Cleaning {len(df)} texts...")
        df['temp_clean'] = df[text_col].apply(lambda x: self.preprocess_text(x, use_stemming=False))
        
        # 2. Extract all unique words from the cleaned text
        print("Extracting unique words...")
        all_words = set()
        for text in df['temp_clean']:
            all_words.update(text.split())
        
        # 3. Stem only unique words that aren't in cache
        print(f"Stemming {len(all_words)} unique words (using cache)...")
        for word in all_words:
            if word not in self.stem_cache:
                self.stem_cache[word] = self.stemmer.stem(word)
        
        # 4. Map back to the dataframe
        print("Applying stemmed words...")
        def apply_stem_cache(text):
            tokens = text.split()
            return " ".join([self.stem_cache.get(word, word) for word in tokens])
            
        df['cleaned_text'] = df['temp_clean'].apply(apply_stem_cache)
        df.drop(columns=['temp_clean'], inplace=True)
        
        # Vectorization
        print("Vectorizing text...")
        X = self.vectorizer.transform(df['cleaned_text'])
        
        # Prediction
        print("Making predictions...")
        df['prediction'] = self.model.predict(X)
        df['prediction'] = df['prediction'].astype(str).apply(self.normalize_sentiment_label)
        
        print("Done!")
        return df

    def predict_single(self, text):
        if self.model is None or self.vectorizer is None:
            return "Model not ready"
        cleaned = self.preprocess_text(text)
        X = self.vectorizer.transform([cleaned])
        return self.model.predict(X)[0]

    def evaluate_on_data(self, data_path, text_col=None, label_col=None):
        """
        Evaluate model on data with ground truth labels.
        Returns: accuracy, classification_report
        """
        if self.model is None or self.vectorizer is None:
            return None, None
        
        df = pd.read_csv(data_path)
        
        # Auto-detect columns if not provided
        if text_col is None or text_col not in df.columns:
            possible_text_cols = ['Review Text', 'text', 'review', 'content', 'tweet', 'comment', 'teks', 'ulasan']
            for col in possible_text_cols:
                if col in df.columns:
                    text_col = col
                    break
        
        if label_col is None or label_col not in df.columns:
            possible_label_cols = ['sentiment', 'Rating', 'label', 'target', 'sentimen', 'rating']
            for col in possible_label_cols:
                if col in df.columns:
                    label_col = col
                    break
        
        if text_col is None or label_col is None:
            print(f"[ERROR] Could not find text or label column")
            return None, None
        
        # Preprocess text
        df['cleaned_text'] = df[text_col].apply(lambda x: self.preprocess_text(x))
        
        # Normalize labels
        def convert_label(x):
            # Try to parse as numeric rating first
            try:
                score = float(x)
                if score >= 4:
                    return 'positif'
                if score <= 2:
                    return 'negatif'
                return 'netral'
            except:
                return self.normalize_sentiment_label(x)
        
        df['actual'] = df[label_col].apply(convert_label)
        
        # Filter to binary sentiment only
        df = df[df['actual'].isin(['positif', 'negatif'])].reset_index(drop=True)
        
        if len(df) == 0:
            print(f"[ERROR] No valid binary labels found in {label_col}")
            return None, None
        
        # Vectorize
        X = self.vectorizer.transform(df['cleaned_text'])
        
        # Predict
        df['predicted'] = self.model.predict(X)
        
        # Calculate accuracy
        accuracy = accuracy_score(df['actual'], df['predicted'])
        report = classification_report(df['actual'], df['predicted'], digits=4)
        
        print(f"Accuracy on {len(df)} samples: {accuracy * 100:.2f}%")
        print(report)
        
        return accuracy, report

    def get_top_features(self, n=20):
        if self.model is None or self.vectorizer is None:
            return None, None
        
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Check if model is linear SVM (has coef_ attribute)
        if not hasattr(self.model, 'coef_') or self.model.kernel != 'linear':
            print(f"[WARNING] Model kernel is '{self.model.kernel}' - coef_ not available. Returning empty features.")
            return [], [], [], []
        
        # For linear SVM, coefficients represent feature importance
        coefs = self.model.coef_.toarray()[0]
        
        # Zip feature names with their coefficients
        top_features = sorted(zip(coefs, feature_names))
        
        # Negative features have the smallest coefficients (most negative)
        # Positive features have the largest coefficients (most positive)
        top_negative = top_features[:n]
        top_positive = top_features[-n:][::-1]
        
        # Extract words and importance scores
        neg_words = [word for coef, word in top_negative]
        neg_scores = [round(abs(coef), 4) for coef, word in top_negative]
        pos_words = [word for coef, word in top_positive]
        pos_scores = [round(coef, 4) for coef, word in top_positive]
        
        return pos_words, neg_words, pos_scores, neg_scores

    def get_word_frequency_chart(self, df, stopwords_list=None, top_n=10):
        """Generate word frequency chart as base64 encoded image"""
        if stopwords_list is None:
            stopwords_list = {'ya', 'kendara', 'aplikasi', 'pajak', 'sakpole', 'banget', 'bisa', 'aja'}
        
        try:
            # Combine all words from cleaned text
            if 'cleaned_text' not in df.columns:
                return None
            
            all_words = " ".join(df['cleaned_text'].astype(str)).lower().split()
            all_words_filtered = [word for word in all_words if word not in stopwords_list and word.strip()]
            
            # Count word frequency
            word_freq = Counter(all_words_filtered)
            common_words = word_freq.most_common(top_n)
            
            if not common_words:
                return None
            
            # Convert to DataFrame
            df_freq = pd.DataFrame(common_words, columns=['Kata', 'Frekuensi'])
            
            # Create figure with retro styling
            fig, ax = plt.subplots(figsize=(12, 6), facecolor='#f2e8cf')
            ax.set_facecolor('#fff3de')
            
            # Create bar chart
            bars = ax.bar(range(len(df_freq)), df_freq['Frekuensi'], 
                         color='#f59e0b', edgecolor='#5c3a21', linewidth=2)
            
            # Set labels
            ax.set_xticks(range(len(df_freq)))
            ax.set_xticklabels(df_freq['Kata'], rotation=45, ha='right', fontsize=11, fontweight='bold')
            ax.set_ylabel('Jumlah Kata', fontsize=12, fontweight='bold')
            ax.set_xlabel('Kata-kata Sering Muncul', fontsize=12, fontweight='bold')
            ax.set_title('Frekuensi Kata', fontsize=16, fontweight='bold', color='#2b1c12')
            
            # Add value labels on top of bars
            for i, bar in enumerate(bars):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                       f'{int(height)}',
                       ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2b1c12')
            
            # Style grid and spines
            ax.grid(axis='y', alpha=0.3, linestyle='--', color='#5c3a21')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#5c3a21')
            ax.spines['bottom'].set_color('#5c3a21')
            
            plt.tight_layout()
            
            # Convert to base64
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='PNG', bbox_inches='tight', facecolor='#f2e8cf')
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
            plt.close(fig)
            
            return img_base64
        except Exception as e:
            print(f"Error generating word frequency chart: {e}")
            return None
