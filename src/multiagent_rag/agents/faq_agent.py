from langchain.agents import create_agent
from langchain.tools import tool
from langchain.agents.middleware import HumanInTheLoopMiddleware

def build_faq_agent(model, vector_store):

    @tool
    def retrieve_business_policies(query: str) -> str:
        """
        Search ABC Grocery Distributors business policy documents.
        Use this tool to retrieve information about business rules,
        invoice policies, pricing, stock and approval procedures.
        """

        retriever = vector_store.as_retriever(
            search_kwargs={"k": 4}
        )
        print("entered FAQ REtriever")

        documents = retriever.invoke(query)

        if not documents:
            return "No relevant policy information was found."

        return "\n\n".join(
            doc.page_content for doc in documents
        )

    faq_agent = create_agent(
        model=model,
        tools=[retrieve_business_policies],
        system_prompt="""
        You are the FAQ specialist for ABC Grocery Distributors.

        Answer business questions using the retrieve_business_policies
        tool.
        Retrieve relevant policies before answering policy questions.

        Do not invent business rules, prices or stock information.

        If the retrieved information does not answer the question,
        clearly tell the user.
        """,
         
    )

    return faq_agent