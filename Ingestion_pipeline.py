import os

# Load environment variables
from dotenv import load_dotenv

# Read text files
from langchain_community.document_loaders import TextLoader, DirectoryLoader

# Chunking
from langchain_text_splitters import CharacterTextSplitter

# Vector store
from langchain_chroma import Chroma

# Chatbot
from langchain_groq import ChatGroq

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()


# 1. Load the text files
def load_documents(doc_path):
    print(f"Loading the documents from {doc_path}")

    # Check if the document path exists
    if not os.path.exists(doc_path):
        raise FileExistsError(
            f"The document path {doc_path} does not exist. "
            "Please create it and add your document files."
        )

    # Load the documents
    loader = DirectoryLoader(
    path=doc_path,
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(
            f"No documents found in {doc_path}. Please add your document files."
        )

    # Show the first two documents
    for i, document in enumerate(documents[:5]):
        print(f"\nDocument {i+1}")
        print(f"Metadata: {document.metadata}")
        print(f"Source: {document.metadata['source']}")
        print(f"content_length: {len(document.page_content)}")

    return documents

def split_documents(documents, chunk_size = 800, chunk_overlap = 200):

    print("splitting documents into chunks............")
    text_splitter = CharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
    )
    chunks = text_splitter.split_documents(documents)

    if chunks:
        for i,chunk in enumerate(chunks):
            print(f"\nChunk {i+1}")
            print(f"Metadata: {chunk.metadata['source']}")
            print(f"content_length: {len(chunk.page_content)} characters")
            print(f"content : ")
            print(chunk.page_content)
            print("-"*50)

        if len(chunks) > 5:
            print(f"\n........ and {len(chunks) - 5} more chunks")

    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    print("Creating vector store & storing in chromadb........")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Create a Chroma instance using from_documents()
    print("----creating a vector store--------")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=persist_directory
    )
    print(f"vector store created successfully at {persist_directory}")
    return vector_store
    
def main():
    print("Starting ingestion pipeline...")

    # 1. Load documents
    documents = load_documents(doc_path="docs")

    # 2. Chunking the files

    chunks = split_documents(documents)
    # 3. Create embeddings
    vector_store = create_vector_store(chunks)
    # 4. Store in vector store
    # 5. Create chatbot
    # 6. Create API


if __name__ == "__main__":
    main()
