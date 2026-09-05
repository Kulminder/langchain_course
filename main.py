from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq

def main():
    information = """
    An orange is a round citrus fruit with a sweet and sour taste, a tough fragrant outer peel, and juicy segmented pulp inside.
    """
    print(information)

    summary_template = """
    Given the information below, create:
    1. A short summary
    2. Two interesting facts
    3. Medicinal facts

    Information: {information}
    """

    summary_prompt_template = PromptTemplate(
        template=summary_template,
        input_variables=["information"]
    )

    #llm = ChatOllama(model="gemma3:270m", temperature=0) 
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
