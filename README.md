# Indonesian Tweet Sentiment Analysis using IndoBERT

This repository contains a complete pipeline for performing sentiment analysis on Indonesian tweets, specifically focusing on LGBT-related topics, using the pre-trained `IndoBERT` model from Hugging Face (`w11wo/indonesian-roberta-base-sentiment-classifier`).

## 📊 Visualizations

The pipeline automatically processes the text and generates various visualizations to help understand the sentiment distribution and the most frequently discussed keywords.

### Sentiment Distribution
![Sentiment Distribution](output/sentiment_distribution.png)

### Word Clouds
| Positive Sentiment | Negative Sentiment |
| :---: | :---: |
| ![Positive WordCloud](output/positive_wordcloud.png) | ![Negative WordCloud](output/negative_wordcloud.png) |

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed. You also need `pip` to install the required dependencies.

### Installation

1. **Clone the repository** (if you haven't already):
   ```bash
   git clone https://github.com/yourusername/random-sentiment-analysis.git
   cd random-sentiment-analysis
   ```

2. **Create a virtual environment (optional but recommended)**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🛠️ Usage

This project uses a python script to generate a Jupyter Notebook with all the analysis steps already set up.

1. **Generate the Notebook**:
   ```bash
   python generate_notebook.py
   ```
   This will create a new notebook at `notebook/01_Sentiment_Analysis_IndoBERT.ipynb`.

2. **Run the Notebook Manually**:
   You can open the generated notebook using Jupyter:
   ```bash
   jupyter notebook notebook/01_Sentiment_Analysis_IndoBERT.ipynb
   ```

3. **Run the Notebook Automatically (via CLI)**:
   If you have `nbconvert` installed, you can execute the notebook and generate all the outputs without opening the browser:
   ```bash
   jupyter nbconvert --execute --to notebook --inplace notebook/01_Sentiment_Analysis_IndoBERT.ipynb
   ```

## 📂 Project Structure

- `data/`: Contains the sample dataset (`sample_tweets.csv`).
- `output/`: Directory where the generated visualizations (PNG files) are saved.
- `notebook/`: Contains the generated Jupyter notebook.
- `generate_notebook.py`: Python script that programmatically builds the Jupyter Notebook.
- `requirements.txt`: Python package dependencies.
