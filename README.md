### The entire project uses the local agent Ollama to create a RAG model that can analyze your PDFs to reply to your queries.(You don't need an API key to use this)

"""
Step 1:edit the main path 

Step 2:create folders 'documents' and 'extracted' in the main branch

Step 3:the documents to be analyzed are placed inside the documents folder

Step 4:download the required dependencies using 'pip install -r requirements.txt'

Step 5:run the following files in the given order (using python 'file_name'.py)

1.extract_pdf.py

2.chunk_text.py

3.create_embeddings.py

4.vector_store.py

5.reg_agent.py


What components does the project use?

1.ollama-qwen3:4b (local AI agent)

2.chromadb (local db)

3.pypdf

4.agent-framework

5.nomic-embed-text (used for embedding)
"""
