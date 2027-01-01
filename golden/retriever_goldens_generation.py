
import sys 
from pathlib import Path
if Path.cwd() not in sys.path:
    sys.path.append(str(Path.cwd()))

from dotenv import load_dotenv
from openai import OpenAI
import json 

from config import CHUNK_DATA_PATH , RETRIEVER_DATASET

with open(CHUNK_DATA_PATH , "r" , encoding= "utf-8") as f:
    data = json.load(f)
    
retriever_dataset_schema = {
    "type": "object",
    "properties": {
        "dataset": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "query": {"type": "string"},
                    "ideal_answer": {"type": "string"},
                    "source": {"type": "string"}
                },
                "required": ["id", "query", "ideal_answer", "source"],
                "additionalProperties": False
            }
        }
    },
    "required": ["dataset"],
    "additionalProperties": False
}
load_dotenv()

client = OpenAI()

response = client.responses.create(
    model="gpt-4o-mini",
    instructions="""You are an assistant helping draft a golden dataset for evaluating retrieval. Keep questions simple, natural, and how a real human would ask them. 
    Include the cited article in the source if mentioned.""",
    input=f"Create 15 questions with ideal answers and sources using these chunks:\n{json.dumps(data, ensure_ascii=False)}",
    text={
        "format": {
            "type": "json_schema",
            "name": "retriever_dataset",
            "strict": True, 
            "schema": retriever_dataset_schema
        }
    }
)

result = json.loads(response.output_text)
dataset = result['dataset']

with open(RETRIEVER_DATASET , "w" , encoding = "utf-8" ) as f:
    json.dump(dataset , f, ensure_ascii= False , indent = 2 )
