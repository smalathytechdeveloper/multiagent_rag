
from uuid import uuid4

from deepagents import CompiledSubAgent, create_deep_agent
from fastapi import FastAPI, File,Request, UploadFile
from contextlib import asynccontextmanager
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_core.utils.uuid import uuid7
from langgraph.checkpoint.memory import InMemorySaver
from multiagent_rag.config import settings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from multiagent_rag.agents.faq_agent import build_faq_agent
from multiagent_rag.tools import process_document
from multiagent_rag.agents.invoice_agent import InvoiceContext, build_invoice_graph

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = init_chat_model(
        "groq:openai/gpt-oss-20b",
        api_key= settings.groq_api_key
    )
  
    app.state.checkpointer = InMemorySaver()
    
    
    app.state.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-mpnet-base-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
    app.state.vector_store = Chroma(
        collection_name="documents",
        embedding_function=app.state.embeddings,
        persist_directory="./chroma_db",
        
        )
 
    faq_agent = build_faq_agent(app.state.model,
                app.state.vector_store)
            
    app.state.config = {"configurable": {"thread_id": str(uuid7())}}  
    invoice_graph = build_invoice_graph()
    
        
    subagents = [
        CompiledSubAgent(
            name="faq_agent",
            description=(
                "Handles business FAQs and policy questions. "
                "Uses business policy documents through RAG. "
                "Does not perform database updates."
            ),
            runnable=faq_agent,
        ),

        CompiledSubAgent(
            name="invoice_agent",
            description=(
                "Handles purchase and sales invoice processing. "
                "Retrieves business policies, extracts invoice details, "
                "validates business rules, retrieves live database data "
                "and handles invoice approval workflows."
            ),
            runnable=invoice_graph,
        ),
    ]

    app.state.business_agent = create_deep_agent(
        model=app.state.model,
        tools=[],
        subagents=subagents,
        system_prompt="""
        You are the main business assistant for ABC Grocery Distributors.

        Delegate business FAQ and policy questions to faq_agent.

        Delegate purchase invoice and sales invoice processing
        to invoice_agent.

        Do not invent business information.

        Do not claim that an invoice is approved or saved unless
        the specialist agent confirms the operation.

        Return the specialist agent's result clearly to the user.
        """,
        checkpointer=app.state.checkpointer,
    )
    
   
    
    yield


app = FastAPI(lifespan=lifespan)



@app.post("/document_analysis")
async def document_analysis(
    request: Request,
    file: UploadFile = File(...)
):
    result = await process_document(
        file,
        request.app.state.vector_store
    )

    return result

@app.post("/chats")
async def chat_agent(
    request: Request, message:str
):
    context = InvoiceContext(
        model=request.app.state.model,
        vector_store=request.app.state.vector_store
    )


    result = await app.state.business_agent.ainvoke(
        {
            "messages": [
                HumanMessage(content=message)
            ]
        },
        config= app.state.config,
        context = context
    )

    return {
       
        "response": result["messages"][-1].content
    }






 