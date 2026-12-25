import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You answer questions using only the provided context. "
        "If the answer is not in the context, say you don't know. "
        "Mention page numbers in your answer when relevant, e.g. (page 3).",
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def load_and_index(uploaded_file) -> FAISS:
    """Read an uploaded PDF, split it into chunks, and build a vector index."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        path = tmp.name

    try:
        pages = PyPDFLoader(path).load()
    finally:
        os.remove(path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.from_documents(chunks, embeddings)


def answer_question(vectorstore: FAISS, question: str, k: int = 4):
    """Retrieve the most relevant chunks and ask the LLM to answer from them."""
    docs = vectorstore.similarity_search(question, k=k)

    context = "\n\n".join(
        f"[page {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in docs
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    response = (PROMPT | llm).invoke({"context": context, "question": question})

    pages = sorted({d.metadata.get("page", 0) + 1 for d in docs})
    return response.content, pages
