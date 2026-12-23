
from typing import Annotated, Literal, TypedDict
from dataclasses import dataclass
from langchain_core.messages import (
    AnyMessage,
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


from typing import Literal
from pydantic import BaseModel, Field

from langgraph.runtime import Runtime 
class InvoiceIntent(BaseModel):
    invoice_type: Literal["purchase", "sales", "unknown"]


class InvoiceLineItem(BaseModel):
    product_name: str | None = None
    quantity: str | None = None

    # Purchase invoice: supplier unit price
    # Sales invoice: customer selling price
    unit_price: str | None = None

    discount: str | None = None
    tax_rate: str | None = None
    
class InvoiceExtraction(BaseModel):
    invoice_type: Literal["purchase", "sales", "unknown"]

    supplier_name: str | None = None
    supplier_invoice_number: str | None = None

    customer_name: str | None = None
    invoice_number: str | None = None

    invoice_date: str | None = None

    items: list[InvoiceLineItem] = Field(default_factory=list)

    tax_information: str | None = None
    total_amount: str | None = None

class InvoiceState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    invoice_type: Literal["purchase", "sales", "unknown"]
    policy_context: str
    invoice_details: InvoiceExtraction | None
    
@dataclass  # [!code highlight]
class InvoiceContext:  # [!code highlight]
    """Dependencies injected per run via the `context` argument."""

    model: object  # chat model from your lifespan
    vector_store: object  # vector db client from your lifespan


def identify_invoice_type(state: InvoiceState, runtime: Runtime[InvoiceContext]):  # [!code highlight]
    model = runtime.context.model  # [!code highlight]

    user_message = state["messages"][-1].content

    classifier = model.with_structured_output(InvoiceIntent)

    result = classifier.invoke([
        SystemMessage(
            content="""
            Identify whether the user is providing or requesting
            processing of a purchase invoice or sales invoice.

            Purchase: an invoice received from a supplier.
            Sales: an invoice issued to a customer.

            If the type cannot be determined, return unknown.
            """
        ),
        HumanMessage(content=user_message),
    ])

    return {"invoice_type": result.invoice_type}


def retrieve_invoice_policies(state: InvoiceState, runtime: Runtime[InvoiceContext]):  # [!code highlight]
    vector_store = runtime.context.vector_store  # [!code highlight]

    invoice_type = state["invoice_type"]

    query = (
        f"{invoice_type} invoice policies, mandatory fields, "
        "price validation, tax rules, discounts, approval "
        "requirements and inventory rules"
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    documents = retriever.invoke(query)

    context = "\n\n".join(
        [
            f"Content: {doc.page_content}\n"
            f"Metadata: {doc.metadata}"
            for doc in documents
        ]
    )

    return {"policy_context": context}


def extract_invoice_details(state: InvoiceState, runtime: Runtime[InvoiceContext]):  # [!code highlight]
    model = runtime.context.model  # [!code highlight]

    extractor = model.with_structured_output(InvoiceExtraction)

    user_message = state["messages"][-1].content

    system_message = SystemMessage(
        content=f"""
        You are an invoice extraction specialist for
        ABC Grocery Distributors.

        Invoice type: {state["invoice_type"]}

        Extract the invoice details from the user's message.

        Rules:
        1. Extract only information explicitly provided.
        2. Do not invent missing fields.
        3. Use null for missing values.
        4. Do not calculate invoice totals.
        5. Do not assume tax rates.
        6. Extract every invoice line item separately.
        7. For purchase invoices, unit_price means supplier price.
        8. For sales invoices, unit_price means selling price.

        Relevant business policies:
        {state["policy_context"]}
        """
    )

    result = extractor.invoke([
        system_message,
        HumanMessage(content=user_message),
    ])

    return {"invoice_details": result}


def build_invoice_graph():
   
    builder = StateGraph(InvoiceState, context_schema=InvoiceContext)  # [!code highlight]

    # Nodes are registered directly - no lambdas  # [!code highlight]
    builder.add_node("identify_invoice_type", identify_invoice_type)
    builder.add_node("retrieve_invoice_policies", retrieve_invoice_policies)
    builder.add_node("extract_invoice_details", extract_invoice_details)
  

    builder.add_edge(START, "identify_invoice_type")

    builder.add_conditional_edges(
    "identify_invoice_type",
    lambda state: (
        "unknown"
        if state["invoice_type"] == "unknown"
        else "retrieve_invoice_policies"
    ),
    {
        "unknown": END,
        "retrieve_invoice_policies": "retrieve_invoice_policies",
    },
    )

    builder.add_edge("retrieve_invoice_policies", "extract_invoice_details")

    builder.add_edge("extract_invoice_details", END)

    return builder.compile()



