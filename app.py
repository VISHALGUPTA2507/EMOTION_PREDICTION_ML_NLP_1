import pickle
import numpy as np
import streamlit as st

st.set_page_config(page_title="Emotion Detector", page_icon="🎭", layout="centered")

EMOJI = {"anger": "😠", "fear": "😨", "joy": "😄", "love": "❤️", "sadness": "😢", "surprise": "😲"}

# ---------- LOAD (cached so files are read only once) ----------
@st.cache_resource
def load_files():
    with open("emotion_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_map.pkl", "rb") as f:
        label_map = pickle.load(f)
    return model, label_map

model, label_map = load_files()

def predict(text):
    text = text.lower().strip()
    pred = int(model.predict([text])[0])
    # LinearSVC has no predict_proba, so convert decision scores to approx. confidence
    scores = model.decision_function([text])[0]
    exp = np.exp(scores - scores.max())
    probs = exp / exp.sum()
    return label_map[pred], {label_map[i]: float(p) for i, p in enumerate(probs)}

st.title("🎭 Emotion Detector")
st.write("Type a sentence and the model will predict the emotion behind it.")

text = st.text_area("Your text", placeholder="e.g. i feel so happy and grateful today", height=120)

if st.button("Predict emotion", type="primary"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        emotion, probs = predict(text)
        st.success(f"Predicted emotion: {EMOJI.get(emotion, '')} **{emotion.upper()}**")
        st.subheader("Confidence (approximate)")
        for emo, p in sorted(probs.items(), key=lambda x: -x[1]):
            st.write(f"{EMOJI.get(emo, '')} {emo}")
            st.progress(p)

with st.expander("Try an example"):
    st.code("i am furious that he lied to me\ni feel terrified of what might happen\ni feel so loved and cared for by my family")