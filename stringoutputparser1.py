from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

load_dotenv()

# using huggingface
# llm = HuggingFaceEndpoint(
#     repo_id="HuggingFaceH4/zephyr-7b-beta",
#     task="text-generation",
# )

# model = ChatHuggingFace(llm=llm)

model = ChatOpenAI()

#1st prompt -> detailed report

template1 = PromptTemplate(
    template="write a detailed report on {topic}",
    input_variables=["topic"]

)

#2nd prompt -> summary of report

template2 = PromptTemplate(
    template="write a 5 line  summary of the following text. /n {text}",
    input_variables=["text"]

)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic": "quantum computing"})

print(result)



