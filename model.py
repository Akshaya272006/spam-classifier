
# ==========================================
# IMPORT LIBRARIES
# ==========================================

import pandas as pd
import nltk
import string
import joblib

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("spam.csv", encoding='latin-1')

# ==========================================
# CLEAN DATASET
# ==========================================

df = df[['v1', 'v2']]

df.columns = ['label', 'message']

df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

# ==========================================
# NLP PREPROCESSING
# ==========================================

ps = PorterStemmer()

stop_words = set(stopwords.words('english'))

def transform_text(text):

    text = text.lower()

    text = nltk.word_tokenize(text)

    y = []

    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# ==========================================
# APPLY TRANSFORMATION
# ==========================================

df['transformed_message'] = df['message'].apply(transform_text)

# ==========================================
# TF-IDF VECTORIZATION
# ==========================================

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1,2)
)



X = tfidf.fit_transform(df['transformed_message']).toarray()

y = df['label'].values

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)

# ==========================================
# TRAIN MODEL
# ==========================================
model = MultinomialNB(alpha=0.1)

model.fit(X_train, y_train)

# ==========================================
# PREDICTION
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:\n")

print("Accuracy:", accuracy * 100)

# ==========================================
# SAVE MODEL & TFIDF
# ==========================================

joblib.dump(tfidf, 'vectorizer.pkl')

joblib.dump(model, 'model.pkl')

print("\nModel and Vectorizer Saved Successfully!")
