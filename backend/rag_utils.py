
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    # Same rules as the notebook's generate() so the deployed app behaves like the evaluated pipeline
    rules = """
    1. Use only information explicitly stated in the retrieved policy information. Do not use outside knowledge or assumptions.
    2. Answer the question that was asked directly, in the first sentence, then add only the supporting details that matter.
    3. Include every relevant condition, exception, deadline, fee amount, limit and approval requirement that applies, because staff will act on this answer.
    4. If the answer depends on the property, rate plan or reservation type, state which one applies. Do not apply one property's rule to another.
    5. If the policy says the reservation confirmation or an approval controls the outcome, say so.
    6. Do not include unrelated information from the retrieved text, and do not promise anything the policy does not promise (for example guaranteed refunds or guaranteed early check-in).
    7. If the retrieved information is only partly sufficient, answer the supported part and clearly state what is missing.
    8. If it is insufficient, reply exactly: "The available policy documents do not contain enough information to answer this question."
    9. If retrieved passages conflict, point out the conflict instead of choosing one silently.
    10. Be concise and plain, using short sentences or a short bullet list.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
