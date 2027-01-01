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

    Generate exactly 15 questions for evaluating LLM faithfulness
    using the provided document chunks.

    Instructions:
    1. Generate meaningful and unique questions.
    2. Write queries in simple, natural, everyday English.
    3. Questions should sound like real people asking ChatGPT.
    4. Keep questions short, clear, and conversational.
    5. Avoid formal, academic, or complicated language.
    6. Do not directly copy article headings as questions.
    7. Each question must be answerable from its ideal_context.
    8. Use only information from the provided chunks.
    9. Keep ideal_context as exact original document text.
    10. Do not paraphrase or summarize ideal_context.
    11. Include relevant passages only.
    12. Cover different topics and avoid repetitive questions.
    13. Do not invent or assume information.
    14. Generate unique sequential IDs: f001 to f015.
    15. Include the source document name consistently.

    Output rules:
    - Return valid JSON only.
    - Follow the provided JSON schema.
    - Do not include explanations or extra fields.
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
