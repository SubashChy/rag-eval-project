import sys 
import json 
from pathlib import Path
if str(Path.cwd()) not in sys.path:
    sys.path.append(str(Path.cwd()))
    
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.metrics import FaithfulnessMetric , AnswerRelevancyMetric
from config import GENERATOR_DATASET
from src.generator import generate
from config import MODEL , THRESHOLD
load_dotenv()

def run_eval_generator():
    with open(GENERATOR_DATASET , "r" , encoding= "utf-8") as f:
        goldens = json.load(f)["dataset"]

    test_cases = []

    for g in goldens:
        question = g["query"]
        answer = generate(question , g["ideal_context"])

        test_cases.append(
            LLMTestCase(
                input = question,
                expected_output = answer , 
                retrieval_context= g["ideal_context"]
            )
        )

    metrics = [
        FaithfulnessMetric(model = MODEL , threshold= THRESHOLD , include_reason= True),
        AnswerRelevancyMetric(model = MODEL , threshold= THRESHOLD , include_reason= True)
    ]

    result = evaluate(
        test_cases= test_cases , 
        metrics= metrics 
    )
    
    return result 
    
    
    