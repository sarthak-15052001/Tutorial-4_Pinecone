'''
In this Tuturial 4 I have done Vector Databses PineCone with Langchain.
'''


#<---------------------------------------Done Using OpenAI-------------------------------------------------------->


# from langchain.document_loaders import PyPDFDirectoryLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.embeddings import OpenAIEmbeddings
# from langchain.llms import OpenAI
# from langchain.vectorstores import Pinecone
# from langchain.chains import retrieval_qa
# from langchain.prompts import PromptTemplate
# import os
# import pinecone


# os.environ["GROQ_OPENAI_KEY"]=""
# PINECONE_API_KEY=os.environ.get('PINECONE_API_KEY', 'pcsk_VXNVW_R7BjDJQNHvJ8H886NLKa2RqafBzDc253VpK1QJv5ru6Gs1Tt2hLdW3K3YrFkRuR')
# PINECONE_API_ENV = os.environ.get('PINECONE_API_ENV', '')

# mkdir pdfs

# loader=PyPDFDirectoryLoader("pdfs")
# data=loader.load()
# print(data[0])

# text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
# text_chunks = text_splitter.split_documents(data)
# print(len(text_chunks))
# print()

# print(text_chunks[0].page_content)
# print(text_chunks[1].page_content)
# print(text_chunks[2].page_content)
# print(text_chunks[151].page_content)

# embedding=OpenAIEmbeddings()
# embedding=embedding.embed_query("How are you")
# print(len(embedding))
# print()
# print('embedding: ', embedding)

# pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_API_ENV)

# index_name = "test"                  # Put in the name of your pinecone index here

# index = pinecone.Index('testing')

# # Create Embeddings for each of the Text Chunk
# docsearch = Pinecone.from_texts([t.page_content for t in text_chunks], embedding, index_name=index_name)

# query = "YOLOv7 outperforms which models"

# docs = docsearch.similarity_search(query)   # Find the similarity search

# llm = OpenAI()

# qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=docsearch.as_retriever())

# query = "YOLOv7 outperforms which models"

# qa.run(query)

# import sys
# while True:
#     user_input = input(f"Input Prompt:")
#     if user_input == 'exit':
#         print('Exiting')
#         sys.exit()
#     if user_input == '':
#         continue
#     result = qa({'query':user_input})
#     print(f"Answer: {result['result']}")



#<----------------------------------------------Done Using Groq--------------------------------------------------->

import os
import sys
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain.vectorstores import Pinecone as PineconeVectorStore
from langchain.chains import RetrievalQA
from langchain_community.embeddings import HuggingFaceEmbeddings

# -----------------------------
# 1. Load Environment Variables
# -----------------------------
load_dotenv()  # Load keys from .env file
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# -----------------------------
# 2. Load PDF documents
# -----------------------------
loader = PyPDFDirectoryLoader("pdfs")  # Folder containing PDFs
data = loader.load()
print(f"✅ Loaded {len(data)} documents")

# -----------------------------
# 3. Split text into chunks
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
text_chunks = text_splitter.split_documents(data)
print(f"✅ Split into {len(text_chunks)} text chunks")

# -----------------------------
# 4. Create Embeddings (Hugging Face - Free)
# -----------------------------
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("✅ Hugging Face embeddings initialized")

# -----------------------------
# 5. Initialize Pinecone (new SDK syntax)
# -----------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "test"

# Create index if it doesn’t exist
existing_indexes = [i.name for i in pc.list_indexes()]
if index_name not in existing_indexes:
    print("🧠 Creating new Pinecone index...")
    pc.create_index(
        name=index_name,
        dimension=len(embedding_model.embed_query("sample text")),
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

print("✅ Pinecone index ready (LangChain will handle connections)")

# -----------------------------
# 6. Create vector store from text chunks
# -----------------------------
docsearch = PineconeVectorStore.from_texts(
    [t.page_content for t in text_chunks],
    embedding_model,
    index_name=index_name,
    namespace="pdf-embeddings"
)
print("✅ Documents embedded and stored in Pinecone")

# -----------------------------
# 7. Initialize LLM (Groq)
# -----------------------------
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant"  # Free-tier Groq model
)
print("✅ Groq LLM initialized")

# -----------------------------
# 8. Create RetrievalQA chain
# -----------------------------
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=docsearch.as_retriever()
)
print("✅ RetrievalQA chain ready")

# -----------------------------
# 9. Interactive Loop
# -----------------------------
while True:
    user_input = input("Input Prompt (type 'exit' to quit): ")
    if user_input.lower() == "exit":
        print("👋 Exiting...")
        sys.exit()
    if user_input.strip() == "":
        continue
    result = qa({"query": user_input})
    print(f"\nAnswer: {result['result']}\n")






    # What is yolo?
    # Who is invented the yolo?
    # what was the accuracy of the yolov7?