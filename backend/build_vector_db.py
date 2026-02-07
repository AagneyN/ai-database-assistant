import json
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

with open("../data/kb_articles.json", "r", encoding="utf-8") as f:
    articles = json.load(f)

documents = []
for article in articles:
    documents.append(
        Document(
            page_content=article["content"],
            metadata={
                "title": article["title"],
                "category": article["category"],
                "author": article["author"]
            }
        )
    )

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(documents, embeddings)
vectorstore.save_local("../faiss_index")

print("FAISS vector database created successfully (LOCAL EMBEDDINGS)")
