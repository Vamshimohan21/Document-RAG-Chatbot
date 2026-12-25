import streamlit as st
from dotenv import load_dotenv

from rag import answer_question, load_and_index

load_dotenv()  # loads OPENAI_API_KEY from .env

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("1. Upload a PDF")
    pdf = st.file_uploader("Choose a PDF file", type="pdf")
    if pdf and st.button("Index document"):
        with st.spinner("Reading and indexing..."):
            st.session_state.vectorstore = load_and_index(pdf)
            st.session_state.messages = []
        st.success("Document indexed. Ask your question below.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask something about your document"):
    if st.session_state.vectorstore is None:
        st.warning("Please upload and index a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, pages = answer_question(st.session_state.vectorstore, question)
            reply = f"{answer}\n\n*Sources: pages {', '.join(map(str, pages))}*"
            st.markdown(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})
