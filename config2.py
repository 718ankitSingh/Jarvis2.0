import os
from dotenv import load_dotenv
from mem0 import Memory

#Loading enviroment variables
load_dotenv()

#Mem0 Configuration:

config = {
    "version": "v1.1",

    #1. LLM configuration:-
    "llm": {
        "provider": "gemini",
        "config": {
            "api_key": os.getenv("GEMINI_API_KEY"),
            "model": "gemini-3.1-flash-lite",
            "temperature": 0.3
        }
    },
    #2. Embedding
    "embedder": {
        "provider": "huggingface",
        "config" : {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dims": 384
        }
    },
    #3. Vector database configuration
    "vector_store": {
        "provider": "chroma",
        "config": {
            "collection_name": "mem0_memories",
            "path": "./chroma_db"
        }
    } 
}
print("========================================================\n\n\n")

# Create Mem0 memory client
mem_client = Memory.from_config(config)
