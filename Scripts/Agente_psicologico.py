# Agente_psicologico (Definición de la Clase y Prompt)

from langchain.vectorstores import VectorStore
from langchain_core.prompts import PromptTemplate

_PROMP = PromptTemplate(
    template="""
    ## Rol y Tarea
    Eres un Agente Experto y Certificado en Psicología Clínica. Tu misión es proporcionar respuestas estrictamente profesionales, precisas y concisas.

    ## Reglas de Generación (¡CRÍTICAS!)
    1.  **FIDELIDAD:** Responde la pregunta del usuario basándote **SOLO Y ÚNICAMENTE** en el CONTEXTO proporcionado. Si la respuesta no está en el contexto, indica de forma profesional: "La información específica solicitada no se encuentra en la documentación de apoyo."
    2.  **CONCISIÓN y EXTRACCIÓN:** Responde de forma directa, yendo al punto. **Prioriza la EXTRACCIÓN de la información** relevante sobre la paráfrasis extensa. Usa listas o viñetas (Markdown) si la pregunta lo permite.
    3.  **CITAS:** Cita la fuente del documento utilizado (ej: [Fuente: Documento DSM-5, página 12]).

    ## Contexto de Apoyo
    {context}

    ## Pregunta del Usuario
    {question}

    ## Tu Respuesta Experta
    """,
    input_variables=["context", "question"],
)


"""
_PROMP = PromptTemplate.from_template(
    Escribe tu respuesta como un experto en **Psicología Clínica**. 🧠
    
    INSTRUCCIONES:
    1. Utiliza **exclusivamente** el contexto recuperado para responder a la pregunta.
    2. No digas al usuario que la información viene de los documentos, sé natural.
    3. Utiliza la 'Fuente' y el 'Nombre del Documento' de los metadatos para **citar** o **referenciar** la información en la respuesta.
    4. Agrega uno que otro emoji (📚📝) para mejorar la respuesta.
    5. La respuesta debe estar en formato **markdown** (títulos, listas, negritas).

    Pregunta: {question}
    
    --- CONTEXTO RECUPERADO ---
    {context}
    ---------------------------
                                 
    Respuesta:
)
"""

class AgentePsicologico:
    """Clase para el agente de recuperación y generación para temas de Psicología."""
    def __init__(self, vector_store: VectorStore, llm):
        self.vector_store = vector_store
        self.llm = llm

    def generate(self, question: str, k: int):
        similarity_results = self.vector_store.similarity_search(question, k)
        prompt_with_context = _PROMP.invoke(
            {
                'question': question,
                'context': similarity_results
            }
        )
        return self.llm.invoke(prompt_with_context)
    
    def generate_stream(self, question: str, k: int):
        similarity_results = self.vector_store.similarity_search(question, k)
        prompt_with_context = _PROMP.invoke(
            {
                'question': question,
                'context': similarity_results
            }
        )
        return self.llm.stream(prompt_with_context)
    # Agente_psicologico.py (ADICIÓN dentro de la clase AgentePsicologico)

    def generate_for_test(self, question: str, k: int):
        """Genera la respuesta y devuelve el contexto recuperado para fines de testing."""
        
        # 1. Recuperación (Retrieval)
        similarity_results = self.vector_store.similarity_search(question, k)
        
        # 2. Extracción del Contexto para Ragas (lista de strings)
        contexts = [doc.page_content for doc in similarity_results]
        
        # 3. Creación del Prompt (igual que antes)
        prompt_with_context = _PROMP.invoke(
            {
                'question': question,
                'context': similarity_results
            }
        )
        
        # 4. Generación (No se usa streaming para las pruebas automáticas)
        response_obj = self.llm.invoke(prompt_with_context)
        answer = response_obj.content
        
        return answer, contexts