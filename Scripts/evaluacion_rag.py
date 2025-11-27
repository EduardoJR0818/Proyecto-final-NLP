import os
import pandas as pd
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    # Se eliminaron context_precision y context_recall por requerir datos de referencia
)
from datasets import Dataset

# --- Componentes de LangChain ---
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama 

from Agente_psicologico import AgentePsicologico
 


# --- 1. CONFIGURACIÓN DE PARÁMETROS ---
MAX_CONTEXT_K = 7 
LLM_MODEL_NAME = 'llama3.1' 
RAGAS_JUDGE_MODEL = 'llama3.1' 


# --- 2. PREPARACIÓN DEL TEST SET (CORRECTO) ---
test_set_data = [
    {
        "question": "¿Cómo se distingue un trastorno de ansiedad del miedo normal propio del desarrollo?",
        "ground_truth": "Los trastornos de ansiedad se distinguen del miedo o la ansiedad normal propios del desarrollo por ser excesivos o persistir más allá de los períodos de desarrollo apropiados. También se distinguen del miedo transitorio, inducido por el estrés, por ser persistentes, con una duración de 6 meses o más (aunque en niños la duración puede ser menor)."
    },
    {
        "question": "Menciona las características de comportamiento que pueden manifestar los niños con trastorno de ansiedad por separación al alejarse de figuras de apego.",
        "ground_truth": "Al alejarse del hogar o de las personas de gran apego, los niños con trastorno de ansiedad por separación pueden manifestar de modo recurrente retraimiento social, apatía, tristeza o dificultad para concentrarse en el trabajo o en el juego."
    },
    {
        "question": "¿Cuál es el criterio temporal general para diagnosticar la persistencia de un trastorno de ansiedad?",
        "ground_truth": "El criterio temporal general es que los síntomas sean persistentes (suelen tener una duración de 6 meses o más). Sin embargo, en niños, esta duración puede ser más corta (como en el trastorno de ansiedad por separación y en el mutismo selectivo)."
    },
    {
        "question": "¿Cuál es la principal diferencia entre los trastornos de ansiedad y el miedo transitorio inducido por el estrés?",
        "ground_truth": "Los trastornos de ansiedad se distinguen del miedo transitorio, a menudo inducido por el estrés, por ser persistentes (suelen tener una duración de 6 meses o más)."
    },
    {
        "question": "Enumera tres miedos que pueden experimentar los individuos con trastorno de ansiedad por separación.",
        "ground_truth": "Los individuos pueden experimentar miedo hacia los animales, los monstruos, la oscuridad, los fantasmas, los ladrones, los secuestradores, los accidentes de automóvil, los viajes en avión y otras situaciones que se perciban como peligrosas para la integridad de la familia o de sí mismos."
    },
    {
        "question": "¿Cuáles son algunas de las características asociadas al mutismo selectivo aparte de la dificultad para hablar?",
        "ground_truth": "Las características asociadas son: timidez excesiva, miedo a la humillación social, aislamiento y retraimiento social, pegarse a otros, rasgos compulsivos, negativismo y pataletas o comportamiento controlador o negativista, en especial en casa"
    },
    {
        "question": "Si un niño manifiesta dificultad para concentrarse en la escuela al alejarse de sus padres y también muestra timidez excesiva, ¿a qué posibles trastornos de ansiedad podría estar asociado esto según los textos?",
        "ground_truth": "La dificultad para concentrarse al alejarse de los padres está asociada al trastorno de ansiedad por separación. La timidez excesiva es una característica asociada al mutismo selectivo."
    }
]


def run_rag_evaluation():
    """Ejecuta el pipeline RAG en el test set y mide el desempeño."""
    print("🚀 Inicializando el Agente RAG...")

    # --- Inicializar Componentes ---
    # LLM (Agente Principal - Generación)

    rag_llm = ChatOllama(model=LLM_MODEL_NAME, temperature=0.6)
    
    # LLM para Ragas (Juicio)
    #ragas_llm = ChatOllama(model=RAGAS_JUDGE_MODEL)
    ragas_llm = ChatOllama(model=RAGAS_JUDGE_MODEL, temperature=0.3)
    
    # Embeddings y Vector Store
    embeddings_generator = OllamaEmbeddings(model='mxbai-embed-large')
    vector_store = Chroma(
        collection_name='Terapia', 
        embedding_function=embeddings_generator,
        persist_directory='./database/chromadb'
    )

    # Inicializar el Agente
    agente_psicologico = AgentePsicologico(vector_store, rag_llm)

    # --- 3. Ejecución del RAG en el Test Set ---
    data_for_ragas = []
    
    print(f"🔬 Ejecutando {len(test_set_data)} preguntas en el agente...")
    
    for item in test_set_data:
        # Usamos el método de testing que devuelve (answer, contexts)
        answer, contexts = agente_psicologico.generate_for_test(item["question"], MAX_CONTEXT_K)
        
        data_for_ragas.append({
            "question": item["question"],
            "answer": answer,
            "contexts": contexts,
            "ground_truths": [item["ground_truth"]] # Ragas requiere una lista
        })
        
        print(f"   -> Pregunta: '{item['question'][:50]}...' Procesada.")

    # --- 4. Formato para Ragas ---
    #ragas_dataset = Dataset.from_list(data_for_ragas)
    
    # --- 4. Formato para Ragas ---
    
    # 1. Convertir la lista a un DataFrame de Pandas
    df_temp = pd.DataFrame(data_for_ragas)
    
    # 2. Convertir el DataFrame de Pandas al formato Dataset de Ragas
    ragas_dataset = Dataset.from_pandas(df_temp)
    
    # ----------------------------------------------------------------
    # (¡IMPORTANTE!) Asegúrate de que las columnas clave estén presentes
    # Imprime las columnas del Dataset ANTES de la evaluación para confirmar.
    print(f"Columnas en el Dataset ANTES de evaluar: {ragas_dataset.column_names}")
    # ----------------------------------------------------------------


    # --- 5. Evaluación con Ragas ---
    print("\n📊 Iniciando evaluación de métricas RAG (Faithfulness, Answer Relevancy)...")
    
    # Configurar los modelos de juicio para ragas
    # Solo configuramos las métricas que vamos a usar
    for m in [faithfulness, answer_relevancy]:
        m.__setattr__("llm", ragas_llm)
        m.__setattr__("embeddings", embeddings_generator)

    result = evaluate(
        ragas_dataset,
        metrics=[
            faithfulness,
            answer_relevancy, 
        ],
    )
    
    # ... (Después de que finaliza la evaluación)
    
    # --------------------------------------------------------------------
    # --- 6. Mostrar Resultados (Bloque con el error) ---
    # --------------------------------------------------------------------
    
    print("\n=======================================================")
    print("         ✅ RESULTADOS FINALES DE LA EVALUACIÓN RAG       ")
    print("=======================================================")
    print(result) # Muestra el resultado promedio

    # 1. Obtener el DataFrame de resultados de las métricas
    df_metrics = result.to_pandas()
    
    # 2. Obtener el DataFrame original (que sabemos que tiene 'question')
    # Usamos el Dataset original que ya teníamos
    df_original = ragas_dataset.to_pandas() 
    
    # 3. Concatenar (unir) las columnas de 'question' con los resultados
    # Usamos .reset_index(drop=True) para asegurar que las filas coincidan
    df_final = pd.concat([
        df_original['question'].reset_index(drop=True), # Tomamos solo la columna 'question'
        df_metrics[['faithfulness', 'answer_relevancy']].reset_index(drop=True) # Tomamos las métricas
    ], axis=1) # Unimos por columnas (horizontalmente)
    
    print("\nDetalle por pregunta:")
    # Ahora imprimimos el DataFrame final reconstruido:
    print(df_final)


if __name__ == "__main__":
    run_rag_evaluation()