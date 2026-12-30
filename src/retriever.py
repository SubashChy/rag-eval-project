import sys 
from pathlib import Path
import os
import json
sys.path.append(str(Path.cwd()))

from config import CHUNK_OVERLAP , CHUNK_SIZE , RAW_DATA_PATH,CHUNK_DATA_PATH, DB_DIR
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

#load Documets
def load_documents(file_path : str | Path) -> list[Document]:
    reader = PdfReader(file_path)
    path = Path(file_path)
    documents = []
    
    for page_num,page in enumerate(reader.pages, start= 1):
        content = page.extract_text() or ""
        if content.strip():
            documents.append(
                Document(
                    page_content= content , 
                    metadata = {
                        "source" : path.name , 
                        "page" : page_num
                    }
                )
            )
    
    return documents


#Text Splitter 
def split_text(documents : list[Document], chunk_size : int , chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size , 
        chunk_overlap = chunk_overlap,
        separators=["\n\n", "\n",". ", " ",  "" , ]
    )
    return splitter.split_documents(documents)


#embedding the text 
def load_store():
    embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")
    
    if os.path.exists(DB_DIR):
        return Chroma(persist_directory = DB_DIR , embedding_function = embeddings)
    
    docs = load_documents(RAW_DATA_PATH)
    
    chunks = split_text(docs , chunk_size= CHUNK_SIZE , chunk_overlap= CHUNK_OVERLAP)
    
    
    if not os.path.exists(CHUNK_DATA_PATH):
        os.makedirs(os.path.dirname(CHUNK_DATA_PATH) , exist_ok= True)
        with open(CHUNK_DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {f"chunk_{i} " : chunk.page_content for i , chunk in enumerate(chunks , start = 1)},
                f,
                ensure_ascii= False,
                indent= 2,
            )
    
    
    return Chroma.from_documents(chunks , embeddings , persist_directory = DB_DIR)
    
    
def build_retriever():
    return load_store().as_retriever(search_kwargs = {"k" : 5})



