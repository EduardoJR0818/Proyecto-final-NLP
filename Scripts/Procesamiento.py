import os
import glob
import uuid
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader


# --- CONFIGURACIÓN DE CHUNKING ---
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    length_function=len,
    separators=['\n\n', '\n', '.', ' '] # Separadores ligeramente ajustados para mejor manejo de PDFs
)

# --- CONFIGURACIÓN DE EMBEDDINGS ---
embeddings_generator = OllamaEmbeddings(
    model='mxbai-embed-large:latest'
)

# --- CONFIGURACIÓN DE LA BASE DE DATOS ---
chroma_db_path = r'database\chromadb'

# Inicialización de la base de datos
vector_store = Chroma(
    persist_directory=chroma_db_path,
    embedding_function=embeddings_generator,
    collection_name='Terapia'
)

# --- LÓGICA PARA PROCESAR TODOS LOS PDFS (MODIFICADA) ---


# --- FUNCIÓN AUXILIAR PARA CREAR LOTES (BATCHING) ---
def batch_documents(documents_list, batch_size=4000):
    """Divide una lista de documentos en lotes más pequeños."""
    # Usamos un tamaño de lote seguro, menor a 5461.
    for i in range(0, len(documents_list), batch_size):
        yield documents_list[i:i + batch_size]
# ----------------------------------------------------


# --- LÓGICA PARA PROCESAR TODOS LOS PDFS ---


# Especificación de ruta
docs_path = r'database\docs'

pdf_files = glob.glob(os.path.join(docs_path, '*.pdf'))

print(f"📄 Se encontraron {len(pdf_files)} archivos .pdf para procesar.")

all_documents_to_add = []

for file_path in pdf_files:
    try:
        file_name = os.path.splitext(os.path.basename(file_path))[0]
        
        print(f"\nProcesando archivo: {file_name}.pdf")

        loader = PyPDFLoader(file_path)
        documents_from_file = loader.load() 
        
        text_chunks = text_splitter.split_documents(documents_from_file)
        print(f"-> Documento dividido en {len(text_chunks)} chunks para indexación.")

        final_chunks_for_db = []
        for chunk in text_chunks:
             # Aseguramos que los metadatos de source y page se mantengan y agregamos el ID
             chunk.metadata['id'] = str(uuid.uuid4())
             chunk.metadata['name'] = file_name
             
             final_chunks_for_db.append(chunk)

        all_documents_to_add.extend(final_chunks_for_db)

    except Exception as e:
        print(f"Error procesando el archivo {file_path}: {e}")
        continue

# --- CAMBIO CRÍTICO: ITERAR SOBRE LOTES PARA LA ADICIÓN ---

total_added = 0
if all_documents_to_add:
    print(f"\nIniciando indexación de {len(all_documents_to_add)} chunks en lotes.")
    
    # Usar el generador de lotes
    for i, batch in enumerate(batch_documents(all_documents_to_add)):
        print(f"   -> Agregando Lote #{i+1} ({len(batch)} documentos)...")
        # Aquí se llama a add_documents con un número seguro de chunks
        vector_store.add_documents(batch)
        total_added += len(batch)
        
    print(f"\n-> ✅ Se agregaron {total_added} documentos a la base de datos.")

print("\nLa base de datos ha sido generada con todos los archivos.")

# --- BÚSQUEDA DE PRUEBA (SE MANTIENE IGUAL) ---
print("\nRealizando una búsqueda de prueba...")
search_results = vector_store.similarity_search('experimental animal procedures for STS-131', 5)

# ... (El resto del código de resultados de prueba se mantiene) ...