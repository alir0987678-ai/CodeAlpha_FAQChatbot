import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="FAQ CHATBOT", page_icon="💬")
st.title("💬 FAQ CHATBOT")
st.write("Ask a question and i will try to find a best answer for you")

# Load the FAQ Data
@st.cache_resource
def load_data():
    return pd.read_csv("faq.csv")

df = load_data()

# Build TF-IDF vectors for all questions
@st.cache_resource
def build_vectorizer(questions):
    vectorizer = TfidfVectorizer()
    question_vectors = vectorizer.fit_transform(questions)
    return vectorizer, question_vectors

vectorizer, question_vectors = build_vectorizer(df['question'])

# Chat History
if "history" not in st.session_state:
    st.session_state.history = []

# User input
user_question = st.text_input("Ask a question")

if st.button("ASK") and user_question.strip() != "":
    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, question_vectors)
    best_match_index = similarities.argmax()
    best_score = similarities[0][best_match_index]

    if best_score > 0.2:  # Threshold
        answer = df.iloc[best_match_index]["answer"]
    else:
        answer = "Sorry, I could not find a good answer to your question."

    st.session_state.history.append((user_question, answer))

# Display chat history
for question, answer in reversed(st.session_state.history):
    st.write(f"**You:** {question}")
    st.write(f"**Bot:** {answer}")
    st.divider()