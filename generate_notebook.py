import nbformat as nbf

nb = nbf.v4.new_notebook()

text_cells = [
    "# Sentiment Analysis on LGBT Tweets in Indonesia",
    "This notebook performs sentiment analysis on simulated tweets regarding LGBT in Indonesia using IndoBERT.",
    
    "## 1. Setup & Data Loading",
    
    "## 2. Text Preprocessing\nCleaning the tweets (removing punctuation, lowercasing, etc.) and preparing them for the model.",
    
    "## 3. Sentiment Prediction with IndoBERT\nWe use `indobenchmark/indobert-base-p1` from Hugging Face.",
    
    "## 4. Visualization\nWe visualize the results with a pie chart and word clouds."
]

code_cells = [
    """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import warnings
warnings.filterwarnings('ignore')

# Load the data
df = pd.read_csv('../data/sample_tweets.csv')
display(df.head())""",
    
    """def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = df['text'].apply(clean_text)
display(df[['text', 'clean_text']].head())""",

    """from transformers import pipeline

# Load sentiment analysis pipeline using IndoBERT
# We'll use a model fine-tuned for sentiment analysis in Indonesian
model_name = "w11wo/indonesian-roberta-base-sentiment-classifier"
try:
    sentiment_pipeline = pipeline("sentiment-analysis", model=model_name)
    print("Model loaded successfully.")
except Exception as e:
    print("Error loading model:", e)

def predict_sentiment(text):
    try:
        result = sentiment_pipeline(text)[0]
        # map output labels if necessary (e.g. positive, negative, neutral)
        return result['label'].lower()
    except:
        return 'neutral'

df['sentiment'] = df['clean_text'].apply(predict_sentiment)
display(df.head())
""",

    """# Visualization 1: Sentiment Distribution
plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='sentiment', palette='viridis')
plt.title('Sentiment Distribution on LGBT Tweets')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.savefig('../output/sentiment_distribution.png')
plt.show()

# Visualization 2: WordCloud
positive_text = " ".join(df[df['sentiment'] == 'positive']['clean_text'].values)
negative_text = " ".join(df[df['sentiment'] == 'negative']['clean_text'].values)

if positive_text.strip():
    wordcloud_pos = WordCloud(width=800, height=400, background_color='white').generate(positive_text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud_pos, interpolation='bilinear')
    plt.title('Positive Sentiment WordCloud')
    plt.axis('off')
    plt.savefig('../output/positive_wordcloud.png')
    plt.show()

if negative_text.strip():
    wordcloud_neg = WordCloud(width=800, height=400, background_color='black', colormap='Reds').generate(negative_text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud_neg, interpolation='bilinear')
    plt.title('Negative Sentiment WordCloud')
    plt.axis('off')
    plt.savefig('../output/negative_wordcloud.png')
    plt.show()
"""
]

# Create cells
nb['cells'] = [
    nbf.v4.new_markdown_cell(text_cells[0]),
    nbf.v4.new_markdown_cell(text_cells[1]),
    nbf.v4.new_markdown_cell(text_cells[2]),
    nbf.v4.new_code_cell(code_cells[0]),
    nbf.v4.new_markdown_cell(text_cells[3]),
    nbf.v4.new_code_cell(code_cells[1]),
    nbf.v4.new_markdown_cell(text_cells[4]),
    nbf.v4.new_code_cell(code_cells[2]),
    nbf.v4.new_markdown_cell(text_cells[5]),
    nbf.v4.new_code_cell(code_cells[3]),
]

# Save notebook
import os
os.makedirs('notebook', exist_ok=True)
os.makedirs('output', exist_ok=True)
with open('notebook/01_Sentiment_Analysis_IndoBERT.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("Notebook created at notebook/01_Sentiment_Analysis_IndoBERT.ipynb")
