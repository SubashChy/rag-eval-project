import sys 
from pathlib import Path 
if str(Path.cwd())  not in sys.path:
    sys.path.append(str(Path.cwd()))

import json 
from config import GENERATOR_DATASET ,MODEL , THRESHOLD 
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric , ContextualRelevancyMetric
from rag_pipeline import RagPipeline

def pipeline_evaluation():
    
    #load goldens for questions
    with open(GENERATOR_DATASET , "r" , encoding ="utf-8") as f:
        goldens = json.load(f)["dataset"]   
        
    test_cases= []
    
    for g in goldens:
        result = RagPipeline.invoke_query(g["query"])
        
        test_cases.append(
            LLMTestCase(
                input = result["query"],
                actual_output = result["answer"],
                retrieval_context= result["context"]
            )
        )
    
    metrics = [   
        FaithfulnessMetric(model= MODEL, threshold= THRESHOLD , include_reason= True),
        AnswerRelevancyMetric(model= MODEL, threshold= THRESHOLD , include_reason= True),
        ContextualRelevancyMetric(model= MODEL, threshold= THRESHOLD , include_reason= True)
    ]
    
    evaluate(test_cases= test_cases , metrics= metrics)
    