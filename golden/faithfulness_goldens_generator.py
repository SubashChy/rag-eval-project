import sys
import json 
from pathlib import Path 

if str(Path.cwd()) not in sys.path:
    sys.path.append(str(Path.cwd()))
    
from openai import OpenAI
from dotenv import load_dotenv
from config import CHUNK_DATA_PATH

load_dotenv()

faithfulness_goldens_dataset_path = "golden\\faithfulness_dataset.json"

faithfulness_generation_schema = {
    "type": "object",
    "properties": {
        "dataset": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string"
                    },
                    "query": {
                        "type": "string"
                    },
                    "ideal_context": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        }
                    },
                    "source": {
                        "type": "string"
                    }
                },
                "required": [
                    "id",
                    "query",
                    "ideal_context",
                    "source"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["dataset"],
    "additionalProperties": False
}

with open(CHUNK_DATA_PATH , "r" , encoding = "utf-8") as f:
    chunk_data = json.load(f)



client = OpenAI()

response = client.responses.create(
    model="gpt-4o-mini",

    instructions="""
    You are an expert dataset generator.

    Generate 15 questions for evaluating the faithfulness
    of an LLM generator using the provided document chunks.

    Rules:
    - Generate meaningful questions based on the chunks.
    - Each question must be answerable from its ideal_context.
    - ideal_context must contain relevant original passages.
    - Do not invent information.
    - Use only the provided document chunks.
    - Generate unique IDs such as f001, f002, etc.
    - Include the source document name.
    """,

    input=json.dumps(chunk_data, ensure_ascii=False),

    text={
        "format": {
            "type": "json_schema",
            "name": "faithfulness_dataset",
            "strict": True,
            "schema": faithfulness_generation_schema
        }
    }
)

result = json.loads(response.output_text) 
dataset = result["dataset"]

with open(faithfulness_goldens_dataset_path , "w" , encoding = "utf-8") as f :
    json.dump(dataset , f , ensure_ascii= False , indent = 2)
