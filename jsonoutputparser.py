from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

load_dotenv()

# using huggingface
# llm = HuggingFaceEndpoint(
#     repo_id="HuggingFaceH4/zephyr-7b-beta",
#     task="text-generation",
# )

# model = ChatHuggingFace(llm=llm)

model = ChatOpenAI()

parser = JsonOutputParser()


template = PromptTemplate(
    template = "Give me the name , age and city of a fictional person \n {format_instruction}",
    input_variables = [],
    partial_variables = {"format_instruction": parser.get_format_instructions()},
)


chain = template | model | parser

result = chain.invoke({})

print(result)