from tools.tools import get_profile_url

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from langchain_classic.agents import AgentType, initialize_agent
from langchain_core.tools import Tool


def lookup(name: str) -> str:
    llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")

    template = """given the full name {name_of_person} I want you to get it me a link to their Linkedin profile page.
                          Your answer should contain only a URL"""
    tools_for_agent1 = [
        Tool(
            name="Crawl Google 4 linkedin profile page",
            func=get_profile_url,
            description="useful for when you need get the Linkedin Page URL",
        ),
    ]

    agent = initialize_agent(
        tools_for_agent1, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True
    )
    prompt_template = PromptTemplate(
        input_variables=["name_of_person"], template=template
    )
    linkedin_username = agent.invoke(
        {"input": prompt_template.format(name_of_person=name)}
    )["output"]

    return linkedin_username
