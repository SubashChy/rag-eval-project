from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatOpenAI(model = "gpt-4o-mini" , temperature = 0.0)
prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful AI assistant.

    Answer the user's question using only the
    information provided in the context.

    Context:
    {context}

    Question:
    {query}

    Instructions:
    - Use only the provided context.
    - Do not make up information.
    - If the answer is not available in the context,
      clearly say that you don't have enough information.
    - Provide a clear and concise answer.

    Answer:
    """
)        
chain = prompt | llm | StrOutputParser()

def generate(query : str , context : list[str] ) -> str :
    context = "\n\n".join(context)
    return chain.invoke({
        "query" : query ,
        "context" : context
    }
    )
