from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

load_dotenv()



model = ChatOpenAI()

schema = [
    ResponseSchema(name="fact_1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
    
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template = "Give me 3 facts about {topic} \n {format_instruction}",
    input_variables=  ["topic"],
    partial_variables = {"format_instruction": parser.get_format_instructions()},

)

prompt = template.format(topic = "quantum computing")

response = model.invoke(prompt)

print(parser.parse(response.content))