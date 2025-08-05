import streamlit as st
from sentence_transformers import SentenceTransformer, util

# Load the model (cached)
@st.cache_resource
def load_model():
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

model = load_model()

# Reference sentence
reference = "The boy kicked the ball."

st.title("🎯 AI Translation Scoring Game")

user_input = st.text_input("Enter your translation of:『少年はボールを蹴った』")

if user_input:
    # Encode both input and reference
    embeddings = model.encode([user_input, reference], convert_to_tensor=True)
    similarity = util.pytorch_cos_sim(embeddings[0], embeddings[1]).item()
    
    # Show result
    st.metric(label="Similarity Score", value=f"{similarity * 100:.2f}%")
    
    if similarity > 0.9:
        st.success("Excellent! Your translation is very close.")
    elif similarity > 0.7:
        st.info("Pretty good! Try refining it a little.")
    else:
        st.warning("Hmm... seems off. Want to try again?")

