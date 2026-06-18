import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load FAQ data
data = pd.read_csv("faq.csv")

questions = data["Question"]
answers = data["Answer"]

# Convert text into vectors
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

# UI
st.title("FAQ Chatbot")

query = st.text_input("Ask a question")

if query:
    user_vector = vectorizer.transform([query])
    similarity = cosine_similarity(user_vector, X)

    best_match = similarity.argmax()

    if similarity[0][best_match] > 0.2:
        st.write("Answer:")
        st.success(answers[best_match])
    else:
        st.error("Sorry, I don't know the answer.")