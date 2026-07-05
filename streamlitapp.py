import streamlit as st

from src.pipeline import ResearchPipeline

st.set_page_config(
    page_title="AI Research Copilot",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 AI Research Copilot")
st.markdown("### Hybrid RAG Research Assistant")

@st.cache_resource
def load_pipeline():
    return ResearchPipeline()

pipeline = load_pipeline()

question = st.text_input(
    "Ask a question",
    placeholder="Example: Explain self-attention in Transformers",
)

if st.button("Ask"):

    if question.strip() == "":
        st.warning("Please enter a question.")
    else:

        with st.spinner("Generating answer..."):

            result = pipeline.ask(question)

        st.success("Answer Generated")

        st.markdown("## Answer")

        st.write(result["answer"])