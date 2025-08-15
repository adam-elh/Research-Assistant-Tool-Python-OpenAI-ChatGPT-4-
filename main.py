from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import tool

#Load environment variables (Api keys, etc)
load_dotenv()

#Define the structured output format into a Pydantic model
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

#Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini")

#Create parser for structured output
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

#Search tool using DuckDuckGo
search_tool = DuckDuckGoSearchRun(name="Search")

#Wiki tool
wiki_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(), name="Wikipedia")

#Custom save tool to write AI output to a local file
@tool
def save_tool(content: str) -> str:
    """Save the research summary to a local file."""
    with open("research_output.txt", "w", encoding="utf-8") as f:
        f.write(content)
    return "Saved to research_output.txt"

#Combining all tools to a list
tools = [search_tool, wiki_tool, save_tool]

#Prompt template including agent_scratchpad
prompt = ChatPromptTemplate.from_messages([
    ("system", """
        You are a research assistant that will help generate a research paper.
        Use the tools when needed to find accurate information.
        Wrap the output in this format and provide no other text:
        {format_instructions}
    """),
    ("human", "{query}"),
    ("placeholder", "{agent_scratchpad}")
]).partial(format_instructions=parser.get_format_instructions())

#Creates an agent that can call external tools
agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)

#wraps the agent and actually runs it
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

#User Query
query = input("What would you like to research?")
raw_response = agent_executor.invoke({"query": query})

#Print raw and parsed output
print("\nRAW RESPONSE:\n", raw_response)

try:
    structured_response = parser.parse(raw_response.get("output", ""))
    print("\nSTRUCTURED RESPONSE:\n", structured_response)
except Exception as e:
    print("\nError parsing response:", e)
    print("Raw Response:", raw_response)