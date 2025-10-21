import os
from langchain_community.document_loaders import PyPDFLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_postgres import PGVector
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from sqlalchemy import create_engine
from app.core.config import settings
from app.core.logger import logger

class DocumentQAService:
    def __init__(self):
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=settings.GROQ_API_KEY,
            temperature=0
        )
        self.collection_name = "document_embeddings"
        self.embeddings = CohereEmbeddings(
            model="embed-english-v2.0",
        )
        self.vectorstore = None
        self.connection_string = settings.PGVECTOR_CONNECTION_STRING
    
    def load_document(self,file_path:str):
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path=file_path)
        else:
            loader = TextLoader(file_path=file_path,encoding="utf-8")
        
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} documents from {file_path}")
        return documents
    
    def _get_vectorstore(self):
        """Lazily initialize the vector store."""
        if not self.vectorstore:
            # Create SQLAlchemy engine
            engine = create_engine("postgresql+psycopg2://postgres:root@localhost:5432/ragdb")
            # Initialize PGVector with collection name and embeddings only
            self.vectorstore = PGVector(
                embeddings=self.embeddings,
                collection_name="document_embeddings",
                connection="postgresql+psycopg2://postgres:root@localhost:5432/ragdb",
            )
        return self.vectorstore

    def store_in_pgvector(self, docs):
        """Split, embed, and store documents in PGVector"""
        logger.info("Creating text chunks and storing embeddings in PostgreSQL...")

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        # Initialize PGVector with the environment variable
        self.vectorstore = PGVector.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            connection="postgresql+psycopg2://postgres:root@localhost:5432/ragdb",
            collection_name=self.collection_name
        )

        logger.info(f"Stored {len(chunks)} chunks in PostgreSQL vector DB.")

    
    def answer_query(self,query:str)->str:
        """Retrieve answers using PGVector retriever"""

        vectorstore = self._get_vectorstore()
        retriever = vectorstore.as_retriever(search_type="similarity",search_kwargs={"k":3})

        system_prompt = (
            "You are an expert assistant. Use the provided context to answer the user's question.\n"
            "If the answer is not found in the context, reply with 'I don’t know.'\n\n"
            "Context:\n{context}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{question}")
        ])

        retrieval_chain = (
            {"context": retriever | (lambda docs: "\n\n".join([d.page_content for d in docs])),
             "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        answer = retrieval_chain.invoke(query)
        return answer