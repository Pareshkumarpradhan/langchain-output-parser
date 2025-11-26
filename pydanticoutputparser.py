from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

model = ChatOpenAI()

class User(BaseModel):
    name: str = Field(..., description="The name of the user")
    age: int = Field(gt=18, description="The age of the user")
    city: str = Field(..., description="The city of the user")

parser = PydanticOutputParser(pydantic_object=User)

template = PromptTemplate(
    template = "Give me the name , age and city of a fictional person \n {format_instruction}",
    input_variables = [],
    partial_variables = {"format_instruction": parser.get_format_instructions()},
)

chain = template | model | parser

result = chain.invoke()

print(result)