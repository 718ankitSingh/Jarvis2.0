from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain.messages import SystemMessage, HumanMessage
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages.utils import (
    trim_messages,
    count_tokens_approximately
)
#config file for mem0
import config2
#import for Rag
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.documents import Document
#-------------------------------------------------
import os
import hashlib
#-------------------------------------------------
load_dotenv()
mem_client = config2.mem_client
search_tool = TavilySearch()
tools = [search_tool]
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    temperature=0.3
)
llm_with_tools = llm.bind_tools(tools)
DB_URL = os.getenv("POSTGRES_URI")
pool = ConnectionPool(
    conninfo=DB_URL,
        min_size=1,
        max_size=5,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row
        }
)
CheckPointer = PostgresSaver(pool)
CheckPointer.setup()

embedding_model = HuggingFaceEmbeddings(
    model_name= 'sentence-transformers/all-MiniLM-L6-v2'
)
# vector_strore = FAISS(
#     embedding_model
# )
class ChatState(MessagesState):
    long_term_memory: str
    rag_response: str

def chatBot(state: ChatState):
    mem_txt = state.get("long_term_memory","")
    rag_responseText = state.get("rag_response","")
    system_message = SystemMessage(
        f'''
        You are a helpful AI, your name is JARVIS introduce yourself accordingly and you have a responsibility to perform some tasks given below:-
        First of all you will get an user query and along with input pdf response as {rag_responseText}
        If the user query and information from the pdf response are sufficient then you just prepare
        an output reponse based on the given information and you can use your own knwoledge but keep in 
        mind the output must not deviate from the input pdf response
        second case: if the input pdf response is not up to the mark use the best provided tool
        to generate the output and in that case only you are allowe to use your onw information fully to 
        generate the output
        
        Use these stored memories about the user
        whenever they are relevant:
        
        Long-term memories:{mem_txt}
        '''
    )
    
    history = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=5000,
        start_on="human",
        end_on=("human", "tool")
    )
    
    messages = [system_message] + history
    
    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }
    
tool_node = ToolNode(tools)

#Graph Building
graph_builder = StateGraph(ChatState)
graph_builder.add_node("chatBot", chatBot)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "chatBot")
graph_builder.add_conditional_edges(
    "chatBot",
    tools_condition
)
graph_builder.add_edge("tools", "chatBot")
    
graph = graph_builder.compile(
    checkpointer=CheckPointer
)

# Chat function ---
def chat(user_id, thread_id,user_input, rag_message):
    search_result = mem_client.search(
        query=user_input,
        filters={"user_id": user_id}
    )
    memories = search_result.get("results", [])
    memories_txt = "\n".join(
        item["memory"] for item in memories
    )
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }
    response = graph.invoke(
        {
            "messages": [
                {
                "role" : "user",
                "content": user_input
                }
            ],
            "long_term_memory": memories_txt,
            "rag_response": rag_message
            
        },
        config
    )
    
    answer = response["messages"][-1].content
    
    mem_client.add(
        [
            
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": answer}
            
        ],
        user_id=user_id
    )
    return answer


def pdfReaderFile(file):
    pdf = PdfReader(file)
    Docs = []
    for index , page in enumerate(pdf.pages):
        text = page.extract_text()

        if text and text.strip():
            doc = Document(
                page_content=text,
                metadata={
                    "source": str(file),
                    "page": index + 1
                    }
                )
            Docs.append(doc)
    return Docs
def generateIds(chunks):
    return [
        hashlib.md5(
            f"{chunk.metadata['source']}_{chunk.metadata['page']}_{index}_{chunk.page_content}".encode()
        ).hexdigest()
        for index, chunk in enumerate(chunks)
    ]

def main():
    pdf = pdfReaderFile("symptoms.pdf")
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size = 200,
        chunk_overlap = 15
    )
    chunks = splitter.split_documents(pdf)
    ids = generateIds(chunks)
    vector_store = FAISS.from_documents(
    chunks,
    embedding_model,
    ids=ids
    )
    #vector_store.add_documents(chunks,ids=ids)
    user_id = input("Please Enter the user_id: ")
    print("Press q to exit :)")
    while(True):
        print("Please Enter your Thread id: ")
        thread_id = input().strip()
        print("Ask Something...\n")
        user_input = input("> ")
        if(user_input.lower()=='q'):
            break
        received_chunks = vector_store.similarity_search(user_input, k=3)
        
        parts = []
        for i, doc in enumerate(received_chunks):
            parts.append(
                f"{i+1}. {doc.page_content} from {doc.metadata.get('source')}"
                )
        context = "\n\n__\n\n".join(parts)
       
        
        try:
            response = chat(user_id, thread_id, user_input, context)
            print(f"\n {response} \n")
        except Exception as e:
            print("Error: ",e)

    
    
if __name__ == "__main__":
    try:
        main()
        
    finally:
        pool.close()
        print("\n Database Connection Pool Closed")