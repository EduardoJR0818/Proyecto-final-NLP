# streamlit_app (Interfaz de Usuario)

import streamlit as st
# ELIMINAR: from langchain_google_genai import ChatGoogleGenerativeAI 
# ELIMINAR: from dotenv import load_dotenv

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
# AÑADIR: Importación para el LLM de Ollama
from langchain_community.chat_models import ChatOllama 


# Importación del Agente Psicológico (manteniendo el ajuste de la ruta)
from Agente_psicologico import AgentePsicologico


HUMAN = "HUMAN"
AI = "AI"

st.set_page_config(
    page_title="Agente Experto en Psicología Clínica", 
    page_icon="🧠" # Nuevo ícono
)


class StreamlitUI:
    def __init__(self):
        # ELIMINAR: load_dotenv('.env') 
        self.__init_semantic_agent()

    def __init_semantic_agent(self):
        if "semantic_agent" not in st.session_state:
            
            # --- 1. Inicializar LLM de GENERACIÓN con Llama 3.1 (Ollama) ---
            llama_llm = ChatOllama(
                model='llama3.1', # ¡Asegúrate de que este modelo esté descargado con ollama pull llama3.1!
                temperature=0.6,
            )
            
            # --- 2. Inicializar Embeddings (mantiene Ollama) ---
            embeddings_generator = OllamaEmbeddings(
                model='mxbai-embed-large'
            )

            # --- 3. Inicializar Vector Store (Chroma) ---
            vector_store = Chroma(
                collection_name='Terapia', 
                embedding_function=embeddings_generator,
                persist_directory='./database/chromadb'
            )

            # --- 4. Inicializar el Agente de Psicología ---
            agent = AgentePsicologico( 
                vector_store,
                llama_llm # Usamos la instancia de Llama
            )

            st.session_state.semantic_agent = agent
    
    # --- Interfaz Corregida ---

    def display_sidebar(self):
        
        st.sidebar.title("🧠 Agente Experto en Psicología Clínica") 

        st.sidebar.markdown(
            """
            Este proyecto es un agente RAG diseñado para resumir información y proporcionar respuestas
            detalladas sobre Psicología Clínica utilizando documentación especializada. **(Usando Llama 3.1 Local)**
            """
        )

        st.sidebar.markdown("¡Consulta sobre terapias y diagnóstico!")

    def display_chat_history(self):
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message['type']):
                st.markdown(message["content"])


    def handle_human_message(self, message: str):
        st.chat_message(HUMAN).markdown(message)

        st.session_state.messages.append(
            {
                "type": HUMAN,
                "content": message
            }
        )

    def handle_ai_message(self, prompt: str):
        agent = st.session_state.semantic_agent
        # Usamos k=5 documentos para la recuperación
        response = agent.generate_stream(prompt, 5) 

        with st.chat_message(AI):
            chat_response = st.write_stream(response) 

        st.session_state.messages.append(
            {
                "type": AI,
                "content": chat_response
            }
        )

    def run(self):
        st.title("Agente de Psicología Clínica 🧠") 
        self.display_sidebar()

        self.display_chat_history()

        prompt = st.chat_input("Mensaje al Agente Psicológico...")
        if prompt:
            self.handle_human_message(prompt)
            self.handle_ai_message(prompt)


if __name__ == "__main__":
    ui = StreamlitUI()
    ui.run()