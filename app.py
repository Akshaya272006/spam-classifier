
# ==========================================
# IMPORT LIBRARIES
# ==========================================

import streamlit as st
import nltk
import string
import joblib

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ==========================================
# LOAD SAVED MODEL & VECTORIZER
# ==========================================

tfidf = joblib.load('vectorizer.pkl')

model = joblib.load('model.pkl')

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
# STREAMLIT UI
# ==========================================

st.title("📧 Smart Email Spam Classifier")

st.write("Enter a message below to check whether it is Spam or Not Spam.")

input_sms = st.text_area("Enter Message")

if st.button('Predict'):

    # preprocess
    transformed_sms = transform_text(input_sms)

    # vectorize
    vector_input = tfidf.transform([transformed_sms])

    # predict
    result = model.predict(vector_input)[0]

    # display
    if result == 1:
        st.error("🚨 Spam Message")
    else:
        st.success("✅ Not Spam")
