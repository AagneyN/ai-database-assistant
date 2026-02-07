from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

# --------------------------------------------------
# Embeddings (LOCAL – NO API / NO QUOTA)
# --------------------------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------------------------------------
# Load FAISS Vector Store
# --------------------------------------------------
VECTOR_DB_PATH = "../faiss_index"

vectorstore = FAISS.load_local(
    VECTOR_DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

# --------------------------------------------------
# LLM (Only for answer generation)
# If quota fails, see fallback below
# --------------------------------------------------
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0
)

# --------------------------------------------------
# RAG Question Answer Function
# --------------------------------------------------
def ask_question(query: str) -> str:
    """
    RAG Pipeline:
    1. Retrieve relevant documents from FAISS
    2. Inject them as context
    3. Generate a grounded answer
    """

    docs = vectorstore.similarity_search(query, k=3)

    if not docs:
        return "No relevant information found in the knowledge base."

    context = "\n".join(
        f"- {doc.page_content}" for doc in docs
    )

    prompt = f"""
You are an AI Database Assistant.

Use ONLY the information provided in the context.
If the answer is not present, say you do not know.

Context:
{context}

User Question:
{query}

Provide a clear, concise, and well-structured answer.
"""

    try:
        return llm.predict(prompt)
    except Exception:
        # Fallback if OpenAI quota fails
        return f"""
Relevant information found in knowledge base:

{context}

(Note: AI generation unavailable due to API limits.)
"""
