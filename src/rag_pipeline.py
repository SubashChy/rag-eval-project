import sys 
from pathlib import Path
if str(Path.cwd()) not in sys.path:
    sys.path.append(str(Path.cwd()))

from reranker import RerankingRetriever
from generator  import generate

class RagPipeline:
    
    def __init__(self , fetch_k = 10 ,  top_k = 5):
        self.retriever = RerankingRetriever(fetch_k , top_k)
    
    
    def invoke_query(self, query : str):
        
        docs = self.retriever.invoke(query)
        
        context = [doc.page_content for doc in docs ]
        
        answer = generate(query , context)  
        
        return {
            "query" : query , 
            "context" :context , 
            "answer" :answer
        }
