# NLP-Fake-News-Classifier---A-comparative-study-between-different-embedding-techniques-and-models
# Fake News Detection Project

## Project Description
This project focuses on building models to classify news articles as **Fake** or **True** using both **Machine Learning (ML)** and **Deep Learning (DL)** approaches.

- **ML Approach**: Naive Bayes with One-Hot Encoding and Bag-of-Words features.
- **DL Approach**: LSTM-based neural network with word embeddings.

The project includes **text preprocessing, feature engineering, model training, evaluation**, and visualization of performance metrics.

---

## Dataset
The dataset has 2 csv file concatenated and feature selected columns consists of news articles with the following columns:

| Column Name | Description |
|-------------|-------------|
| `title` | Title of the news article |
| `text` | Full text content of the article |
| `Target` | Label indicating whether the news is `fake` or `true` |

**Note**: `Target` is mapped as `fake=0` and `true=1` for modeling purposes.

---

## Data Preprocessing

1. **Text Cleaning**
   - Convert text to lowercase
   - Remove special characters and extra spaces
   - Optional: lemmatization
   - Optional: stopword removal

2. **ML Feature Engineering**
   - **One-Hot Encoding** using `CountVectorizer(binary=True)`
   - **Bag-of-Words** using `CountVectorizer(binary=False)`

3. **DL Feature Engineering**
   - Tokenize using `Tokenizer` from Keras
   - Convert texts to sequences
   - Pad sequences to a fixed length (`max_len`)

4. **Train/Test Split**
   - Split data into training and test sets (`80%/20%`)

---

