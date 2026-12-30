import sys
from pathlib import Path
import json 

if str(Path.cwd()) not in sys.path:
    sys.path.append(str(Path.cwd()))

from dotenv import load_dotenv
from config import RETRIEVER_DATASET
from src.retriever import build_retriever
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval import evaluate
from src.reranker import RerankingRetriever


with open(RETRIEVER_DATASET , "r" , encoding= "utf-8") as f:
    goldens = json.load(f)

retriever = RerankingRetriever()

test_cases = [] 

for g in goldens:
    retrieved = retriever.invoke(g["query"])
    retrieved_context = [doc.page_content for doc in retrieved]
    
    test_cases.append(
        LLMTestCase(
            input = g["query"],
            expected_output = g["ideal_answer"],
            retrieval_context= retrieved_context,
            actual_output= " "
        )
    )
    
metrics = [
    ContextualRecallMetric(threshold= 0.7 , model = "gpt-4o-mini" , include_reason= True),
    ContextualPrecisionMetric(threshold= 0.7 , model = "gpt-4-mini" , include_reason = True)
]

evaluate(
    test_cases= test_cases,
    metrics = metrics , 
    hyperparameters={
        "model": "gpt-4o-mini",
        # Retrieval
        "embedding_model": "text-embedding-3-small",
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "chunk_size": 1000,
        "chunk_overlap": 150,
         "fetch_k": 10,
        "top_k": 5,
        }
)
    
    