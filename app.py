import os
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
from model import SentimentSVM
import io
import base64
from wordcloud import WordCloud

app = Flask(__name__)
base_dir = os.path.dirname(os.path.abspath(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(base_dir, 'uploads')
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0  # Disable caching untuk development
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

svm = SentimentSVM()

def normalize_sentiment_label(label):
    if pd.isna(label):
        return None
    label = str(label).strip().lower()
    if label in ['positive', 'positif', 'pos']:
        return 'positif'
    if label in ['negative', 'negatif', 'neg']:
        return 'negatif'
    if label in ['netral', 'neutral', 'neutral']:
        return 'netral'
    if 'posit' in label:
        return 'positif'
    if 'negat' in label:
        return 'negatif'
    return label


def map_rating_to_sentiment(value):
    try:
        score = float(value)
    except Exception:
        return None
    if score >= 4:
        return 'positif'
    if score <= 2:
        return 'negatif'
    return 'netral'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and file.filename.endswith('.csv'):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        try:
            # Predict
            print(f"\n[ANALYZE] Processing file: {file.filename}")
            results_df = svm.predict_csv(filepath)
            print(f"[ANALYZE] Prediction completed. Shape: {results_df.shape}")
            print(f"[ANALYZE] Prediction column unique values: {results_df['prediction'].unique()}")
            
            # Normalize prediction values so labels are consistent
            results_df['prediction'] = results_df['prediction'].apply(normalize_sentiment_label)
            counts = results_df['prediction'].value_counts().to_dict()
            print(f"[ANALYZE] Normalized prediction counts: {counts}")
            
            pos_count = counts.get('positif', 0)
            neg_count = counts.get('negatif', 0)
            total = pos_count + neg_count
            print(f"[ANALYZE] Stats - Positive: {pos_count}, Negative: {neg_count}, Total: {total}")
            
            # If accuracy is available (if the uploaded file has labels)
            accuracy = None
            label_col = None
            possible_labels = ['sentiment', 'Rating', 'label', 'target', 'sentimen', 'rating']
            for col in possible_labels:
                if col in results_df.columns:
                    label_col = col
                    print(f"[ANALYZE] Found label column: {label_col}")
                    break
            
            if label_col:
                try:
                    from sklearn.metrics import accuracy_score
                    y_true = results_df[label_col].apply(
                        lambda x: map_rating_to_sentiment(x) if label_col == 'Rating' or pd.api.types.is_numeric_dtype(results_df[label_col]) else normalize_sentiment_label(x)
                    )
                    mask = y_true.isin(['positif', 'negatif'])
                    if mask.any():
                        accuracy = accuracy_score(y_true[mask], results_df.loc[mask, 'prediction'])
                        print(f"[ANALYZE] Accuracy calculated: {accuracy * 100:.2f}%")
                    else:
                        print("[ANALYZE] No binary sentiment labels available for accuracy calculation")
                except Exception as e:
                    print(f"[ANALYZE] Error calculating accuracy: {e}")
                    accuracy = None
            else:
                print(f"[ANALYZE] No label column found in: {list(results_df.columns)}")
            
            # Fallback: If no labels in CSV, cannot calculate accuracy
            if accuracy is None:
                print(f"[ANALYZE] No label column found. Cannot calculate accuracy.")
            
            print(f"[ANALYZE] Final accuracy: {accuracy * 100 if accuracy else 'N/A'}%")
            
            # Word Cloud generation - Positive and Negative Separate
            from wordcloud import STOPWORDS
            
            # Custom stopwords from Colab
            additional_stopwords = set(STOPWORDS)
            additional_stopwords.update(['ya', 'kendara', 'aplikasi', 'pajak', 'sakpole', 'banget', 'bisa', 'aja'])
            
            # Positive reviews text
            pos_df = results_df[results_df['prediction'] == 'positif']
            pos_text = " ".join(pos_df['cleaned_text'].astype(str)) if len(pos_df) > 0 else ""
            
            # Negative reviews text
            neg_df = results_df[results_df['prediction'] == 'negatif']
            neg_text = " ".join(neg_df['cleaned_text'].astype(str)) if len(neg_df) > 0 else ""
            
            wordcloud_pos_url = None
            wordcloud_neg_url = None
            
            # Generate positive wordcloud
            if pos_text.strip():
                wordcloud_pos = WordCloud(width=800, height=500, background_color='black',
                                         stopwords=additional_stopwords, colormap='Blues').generate(pos_text)
                img_pos = io.BytesIO()
                wordcloud_pos.to_image().save(img_pos, format='PNG')
                img_pos.seek(0)
                wordcloud_pos_url = base64.b64encode(img_pos.getvalue()).decode()
            
            # Generate negative wordcloud
            if neg_text.strip():
                wordcloud_neg = WordCloud(width=800, height=500, background_color='black',
                                         stopwords=additional_stopwords, colormap='Reds').generate(neg_text)
                img_neg = io.BytesIO()
                wordcloud_neg.to_image().save(img_neg, format='PNG')
                img_neg.seek(0)
                wordcloud_neg_url = base64.b64encode(img_neg.getvalue()).decode()

            # Get top features (keywords)
            pos_words, neg_words, pos_scores, neg_scores = svm.get_top_features(n=15)

            # Generate word frequency chart
            word_freq_chart_url = svm.get_word_frequency_chart(results_df, top_n=10)

            # Generate confusion matrix if we have labels
            cm_plot_url = None
            if label_col:
                try:
                    from sklearn.metrics import confusion_matrix
                    import matplotlib.pyplot as plt
                    import seaborn as sns

                    if label_col == 'Rating' or pd.api.types.is_numeric_dtype(results_df[label_col]):
                        y_true = results_df[label_col].apply(map_rating_to_sentiment)
                    else:
                        y_true = results_df[label_col].apply(normalize_sentiment_label)

                    y_true_filtered = y_true[y_true.isin(['positif', 'negatif'])]
                    y_pred_filtered = results_df.loc[y_true_filtered.index, 'prediction']
                    cm = confusion_matrix(y_true_filtered, y_pred_filtered, labels=['negatif', 'positif'])

                    if cm.shape == (2, 2):
                        plt.figure(figsize=(6, 4))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                                   xticklabels=['Negatif', 'Positif'],
                                   yticklabels=['Negatif', 'Positif'])
                        plt.title('Confusion Matrix')
                        plt.ylabel('True Label')
                        plt.xlabel('Predicted Label')

                        img = io.BytesIO()
                        plt.savefig(img, format='PNG', bbox_inches='tight')
                        img.seek(0)
                        cm_plot_url = base64.b64encode(img.getvalue()).decode()
                        plt.close()
                    else:
                        print(f"[ANALYZE] Skipping confusion matrix because labels are not binary: {cm.shape}")
                except Exception as e:
                    print(f"[ANALYZE] Error generating confusion matrix: {e}")

            # Prepare data for frontend
            preferred_text_cols = ['text', 'Review Text', 'review', 'content', 'tweet', 'comment', 'teks', 'ulasan']
            text_preview_col = None
            for col in preferred_text_cols:
                if col in results_df.columns:
                    text_preview_col = col
                    break
            if text_preview_col is None:
                for col in results_df.columns:
                    if results_df[col].dtype == object:
                        text_preview_col = col
                        break
            if text_preview_col is None:
                text_preview_col = results_df.columns[0]

            response = {
                'positive': int(pos_count),
                'negative': int(neg_count),
                'total': int(total),
                'accuracy': round(accuracy * 100, 2) if accuracy else "N/A",
                'wordcloud_positive': wordcloud_pos_url,
                'wordcloud_negative': wordcloud_neg_url,
                'confusion_matrix': cm_plot_url,
                'word_frequency_chart': word_freq_chart_url,
                'results': results_df[[text_preview_col, 'prediction']].head(5).rename(columns={text_preview_col: 'text'}).to_dict(orient='records'),
                'top_positive': pos_words,
                'top_negative': neg_words,
                'top_positive_scores': pos_scores,
                'top_negative_scores': neg_scores
            }
            
            print(f"[ANALYZE] ============ SENDING RESPONSE ============")
            print(f"[ANALYZE] Response data: positive={response['positive']}, negative={response['negative']}, accuracy={response['accuracy']}")
            
            return jsonify(response)
        
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file format. Please upload a CSV file.'}), 400

@app.route('/train', methods=['POST'])
def train_model():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file and file.filename.endswith('.csv'):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'train_' + file.filename)
        file.save(filepath)
        
        try:
            train_results = svm.retrain_model(filepath)
            pos_words, neg_words = svm.get_top_features(n=15)
            return jsonify({
                'message': 'Model retrained successfully',
                'accuracy': round(train_results['accuracy'] * 100, 2),
                'confusion_matrix': train_results.get('confusion_matrix'),
                'classification_report': train_results.get('classification_report'),
                'top_positive': pos_words,
                'top_negative': neg_words
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500
            
    return jsonify({'error': 'Invalid file format'}), 400

# Handle favicon request (prevent 404 errors)
@app.route('/favicon.ico')
def favicon():
    return '', 204  # No content, avoid 404

# Handle 404 errors gracefully
@app.errorhandler(404)
def not_found(error):
    if request.path.startswith('/static/') or request.path.endswith('.js') or request.path.endswith('.css'):
        return '', 204  # Silently ignore missing static files
    return jsonify({'error': 'Not found'}), 404

if __name__ == '__main__':
    # Increase timeout for Gunicorn or use a different approach for long tasks
    # For dev server, we just run it
    import werkzeug.serving
    werkzeug.serving.WSGIRequestHandler.protocol_version = "HTTP/1.1"
    
    app.run(
        debug=True, 
        threaded=True, 
        host='0.0.0.0', 
        port=5500
    )
