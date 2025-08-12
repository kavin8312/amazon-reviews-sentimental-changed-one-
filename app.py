import streamlit as st
import joblib

# Load trained model & vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# App title
st.title("Amazon Reviews Sentiment Analysis")

# Input text box
review = st.text_area("Enter your review here:")

if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter some text")
    else:
        # Transform review
        review_vec = vectorizer.transform([review])
        prediction = model.predict(review_vec)[0]

        # Show result
        if prediction == 1:
            st.success("This review is Positive 😊")
        else:
            st.error("This review is Negative 😠")
