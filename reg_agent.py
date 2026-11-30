
from agent_framework import Agent
from agent_framework.ollama import OllamaChatClient

from vectore_store import search_documents


chat_client = OllamaChatClient(
    model="qwen3:4b"
)

agent = Agent(
    client=chat_client,
    instructions="""
    You are an intelligent assistant.

    Your job is to answer questions using the
    context provided by the user.

    Follow these rules:

    1. Answer using ONLY the provided context.
    2. Do not invent new details.
    3. If the answer is not available in the context,
       clearly say that the given information provided
       does not contain the answer.
    4. Give clear and simple explanations.
    5. Mention the page number when available.
    6. If the information contains conditions or exclusions,
       explain them clearly.
    """
)


async def ask_question(question):

    print("\nSearching the document...")

    retrieved_chunks = search_documents(question)

    if not retrieved_chunks:
        print("No relevant information found.")
        return

    context = ""

    for index, chunk in enumerate(retrieved_chunks, start=1):

        context += f"""
        Context {index}
        Page number: {chunk['page_number']}
        Content: {chunk['text']}

        """

    prompt = f"""
    Answer the following question using the
    information below.

    CONTEXT:

    {context}

    QUESTION:
    {question}

    Give an accurate answer and mention the
    relevant page numbers.
    """

    print("\nGenerating answer...\n")

    response = await agent.run(prompt)

    print("Assistant:")
    print(response)


async def main():

    print("===================================")
    print("     ASSISTANT")
    print("===================================")

    while True:

        question = input("\nAsk your question (or type exit): ")

        if question.lower().strip() == "exit":
            print("Goodbye!")
            break

        if not question.strip():
            continue

        await ask_question(question)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
