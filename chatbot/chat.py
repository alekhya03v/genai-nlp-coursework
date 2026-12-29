import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import JinaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.chat_models import ChatOpenAI
import os
#1. Upload PDF files
st.header("Myy First ChatBot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader(
        "Upload a PDF file and start asking questions",
        type="pdf"
    )

#2. Extract all text and break into chunks
if file is not None:
    pdf_reader = PdfReader(file)
    text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=500,
        chunk_overlap=150,
        length_function=len
    )

    chunks = text_splitter.split_text(text)[:100]
#3. Generate embeddings
    embeddings = JinaEmbeddings(
        model="jina-embeddings-v2-base-en"
    )
    #   st.write(embeddings)

#4. Creating vector store - FAISS
    vector_store = FAISS.from_texts(chunks, embeddings)
    #st.success(f"FAISS vector store created with {len(chunks)} chunks!")

    #define LLM
    llm = ChatOpenAI(
        api_key=os.getenv("JINA_API_KEY"),
        base_url="https://api.jina.ai/v1/chat/completions",
        model="jina-reranker-v2-base-multilingual",
        temperature=0
    )

    # define a basic prompt
    # Assume you have `retriever` and `llm` (e.g., ChatOpenAI)
    prompt = PromptTemplate.from_template("""
        Use the following context to answer the question. If you don't know, say so.
        Context: {context}
        Question: {question}
        Answer:"""
    )
    # Helper function to format documents
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    retriever = vector_store.as_retriever()

    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
)
   
    #6. Do similarity search
     
    #5. Get user questions
    user_question = st.text_input("Type your question here")
    if user_question:
        # Get response using the modern LCEL chain
        response = qa_chain.invoke(user_question)

        #7. Output the results
        st.write(response)

  
