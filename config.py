
#pdf file location 
RAW_DATA_PATH = "data\\raw_data\\constitution_of_nepal.pdf"

#chunked data path 
CHUNK_DATA_PATH = "data\\chunked_data\\chunk.json"

#chunking parameter 
CHUNK_SIZE = 1000 
CHUNK_OVERLAP = 150 

#llm parameter 
MODEL = "gpt-4o-mini"
THRESHOLD = 0.7 


DB_DIR = "Chroma_store"

#goldens dataset path 
RETRIEVER_DATASET = "golden\\retriever_goldens.json"
GENERATOR_DATASET = "golden\\faithfulness_dataset.json"


