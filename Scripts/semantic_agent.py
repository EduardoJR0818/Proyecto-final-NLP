# semantic_agent (Script principal de consulta)

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
# ELIMINAR: from langchain_google_genai import ChatGoogleGenerativeAI 
# ELIMINAR: import os
# ELIMINAR: from dotenv import load_dotenv

# AÑADIR: Importación para el LLM de Ollama
from langchain_community.chat_models import ChatOllama 

from Agente_psicologico import AgentePsicologico

# ELIMINAR: load_dotenv('.env') # Ya no es necesario

# --- 1. Configuración de Modelos ---
print("Configurando modelos RAG (Llama 3.1)...")

# LLM de GENERACIÓN: Usar Llama 3.1 via Ollama
llama_llm = ChatOllama(
    model='llama3.1', # Asegúrate de que este modelo esté descargado
    temperature=0.6,
)

# LLM de EMBEDDINGS: (Se mantiene)
embeddings_generator = OllamaEmbeddings(
    model='mxbai-embed-large'
)

# --- 2. Consulta y Base de Datos ---
question = 'Depresion en menores de 7 años'

vector_store = Chroma(
    collection_name='Terapia', # Colección de terapia
    embedding_function=embeddings_generator,
    persist_directory='./database/chromadb'
)

# 3. Inicialización del Agente: Usar la instancia de Llama
agent = AgentePsicologico(
    vector_store,
    llama_llm # Usar Llama 3.1
)

# --- 4. Ejecución ---
print(f"\nPregunta: {question}")
print("--- Respuesta del Agente (Llama 3.1) ---")
response = agent.generate_stream(question, 5)

for token in response:
    print(token.content, end='')
print("\n")