
import streamlit as st
from prediction_api import predict_news

st.set_page_config(
    page_title="NewsVerify AI",
    page_icon="📰",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #4da6ff;
}
.subtitle {
    text-align: center;
    color: #aaaaaa;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">📰 NewsVerify AI</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">AI-Powered Fake vs Real News Verifier</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("🔍 Verify Your News")

news = st.text_area(
    "Paste your news article below:",
    height=250,
    placeholder="Enter a news headline or complete article..."
)

if st.button("🚀 Analyze News", use_container_width=True):

    if not news.strip():
        st.warning("Please enter some news text.")

    elif len(news) > 20000:
        st.warning("Please keep your article under 20,000 characters.")

    else:
        try:
            with st.spinner("Analyzing news with AI..."):
                result = predict_news(news)

            st.divider()
            st.subheader("📊 Verification Results")

            prediction = result["prediction"]

            if prediction == "FAKE":
                st.error("🚨 FAKE NEWS DETECTED")
            else:
                st.success("✅ TRUE NEWS PREDICTED")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Fake Probability",
                f'{result["fake_probability"]:.2f}%'
            )

            col2.metric(
                "True Probability",
                f'{result["true_probability"]:.2f}%'
            )

            col3.metric(
                "Model Confidence",
                f'{result["confidence"]:.2f}%'
            )

            st.subheader("📈 Probability Analysis")

            st.write("Fake News")
            st.progress(
                int(result["fake_probability"])
            )

            st.write("True News")
            st.progress(
                int(result["true_probability"])
            )

            st.subheader("🔎 Important Keywords")

            keywords = result.get("important_ngrams", [])

            if keywords:
                st.write(", ".join(keywords))
            else:
                st.info("No influential keywords identified.")

            st.caption(
                "Note: Predictions reflect patterns learned "
                "by the ML model. They are not independent "
                "fact-checking or proof of truth."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

st.divider()

st.caption("NewsVerify AI | Machine Learning | NLP | Streamlit")
