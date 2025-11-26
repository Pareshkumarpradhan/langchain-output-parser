from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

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


prompt1 = template1.format(topic="black hole")


result1 = model.invoke(prompt1)
# print(result1.content)


prompt2 = template2.format(text=result1.content)

result2 = model.invoke(prompt2)
print(result2.content)




# result = model.invoke("What is LangChain?")
# print(result.content)