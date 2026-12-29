import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_cloudflare import CloudflareWorkersAIEmbeddings, ChatCloudflareWorkersAI 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

st.header("My First ChatBot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader(
        "Upload a PDF file and start asking questions",
        type="pdf"
    )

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
    chunks = text_splitter.split_text(text)
    
    embeddings = CloudflareWorkersAIEmbeddings(
        account_id=os.getenv("CF_ACCOUNT_ID")
    )

    vector_store = FAISS.from_texts(chunks, embeddings)
    
    llm = ChatCloudflareWorkersAI(
        model="@cf/meta/llama-3.1-8b-instruct",
        account_id=os.getenv("CF_ACCOUNT_ID"),
        api_token=os.getenv("CF_AI_API_TOKEN"),
        temperature=0,
        max_tokens=1024
    )
  
    
    prompt = PromptTemplate.from_template("""
        Use the following context to answer the question. If you don't know, say so.
        Context: {context}
        Question: {question}
        Answer:"""
    )
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    retriever = vector_store.as_retriever()
    
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    user_question = st.text_input("Type your question here")
    if user_question:
        with st.chat_message("user"):
            st.write(user_question)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = qa_chain.invoke(user_question)
            st.write(response)