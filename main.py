from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

load_dotenv()


def main():
    print("Hello from langchain-course!")

    information = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
        "in Paris, France. It is named after the engineer Gustave Eiffel, "
        "whose company designed and built the tower."
    )

    summary_template = PromptTemplate(
        input_variables=["information"],
        template="A complete summary of the following information:\n\n{information}",
    )

    llm = OllamaLLM(
        model="gemma3:270m",
        temperature=0,
    )

    chain = summary_template | llm

    response = chain.invoke({"information": information})
    print(response)


if __name__ == "__main__":
    main()