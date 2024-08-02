import os
from langchain.prompts import PromptTemplate
from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from typing import List, Dict
from typing_extensions import TypedDict
import chainlit as cl
from vespa.application import Vespa
from vespa.io import VespaResponse
from langgraph.graph import END, StateGraph, START
from langchain.schema import Document
from langchain.schema.runnable import Runnable
from vespa.io import VespaQueryResponse
from langchain_openai import ChatOpenAI
from process_files import process_files_in_folder

folder_path = "MEB - data"

MODEL_NAME = os.environ["MODEL_NAME"]
MODEL_BASE_URL = os.environ["MODEL_BASE_URL"]
retrieve_method = os.environ['RETRIEVE_METHOD']
model_choice = os.environ['MODEL_CHOICE']


if model_choice == "gemma2":
    llm = ChatOllama(model="gemma2", temperature=0)
    llm_json = ChatOllama(model="gemma2", format="json", temperature=0)
elif model_choice == "command-r":
    llm = ChatOpenAI(openai_api_base=f"{MODEL_BASE_URL}/v1", model_name=MODEL_NAME, streaming=True)
    llm_json = ChatOpenAI(openai_api_base=f"{MODEL_BASE_URL}/v1", model_name=MODEL_NAME, streaming=True, response_format={"type": "json_object"})
else:
    raise ValueError("Model choice must be either 'gemma2' or 'command-r'")

app = Vespa(url="http://localhost", port=2373)

all_sections_and_texts = process_files_in_folder(folder_path)


def callback(response: VespaResponse, id: str):
    """
    Callback function to check if document was fed successfully
    """
    if response.status_code != 200:
        print(f"Failed to feed document {id} with status code {response.status_code}: Reason {response.json}")


def feed_documents(app, doc_list):
    """
    Feed documents to Vespa
    :param app: Vespa application object
    :param doc_list: List of documents to feed
    :return: None
    """
    app.feed_iterable(
        iter=(
            {"id": idx, "fields": {"title": el["section_topic"], "body": el["chunk"]}}
            for idx, el in enumerate(doc_list)
        ),
        schema="doc",
        callback=callback,
    )


feed_documents(app, all_sections_and_texts)


class VespaRetriever(Runnable):
    """
    A retriever that queries Vespa for relevant documents.
    """

    def __init__(self, app: Vespa, ranking: str, hits: int):
        self.app = app
        self.ranking = ranking
        self.hits = hits

    @staticmethod
    def _reformat_query(query: str) -> str:
        return query.replace("\n", " ").replace("\r", " ").strip()

    def invoke(self, input_query, config=None):
        """
        Invoke the retriever
        :param input_query: str: Query to search for
        :param config: dict: Configuration for the retriever
        :return: List of Document objects
        """
        query = self._reformat_query(input_query)

        result: VespaQueryResponse = self.app.query(
            yql="select * from doc where userQuery() or ({targetHits:20}nearestNeighbor(embedding,q))",
            ranking=self.ranking,
            # available ranking profiles are: e5_colbert_minilm,bm25_colbert_mxbai, e5_colbert, bm25_colbert
            query=query,
            hits=self.hits,
            body={
                "input.query(qt)": f'embed(colbert, \"{query}\")',
                "input.query(q)": f'embed(e5, \"{query}\")',
                "input.query(qs)": f'embed(token_embed_mini, \"{query}\")',
            },
            timeout="100s",
        )
        documents = []

        if 'root' in result.json and 'children' in result.json['root']:
            for hit in result.json['root']['children']:
                body_string =''.join(hit['fields']['body'])
                doc = Document(page_content=body_string,
                               metadata={"title": hit['fields']['title'], "score": hit["relevance"]})
                documents.append(doc)
            documents = sorted(documents, key=lambda x: x.metadata["score"], reverse=True)
            print(f"{len(documents)} documents retrieved")
            return documents
        else:
            print("No hits found.")
            return []


vespa_retriever = VespaRetriever(app, retrieve_method, 10)

########### RAG Chain ###########
prompt = PromptTemplate(
    template="""Soru cevaplama görevleri için uzmanlaşmış bir asistansın. Soruyu yanıtlamak için aşağıdaki alınan içerikleri kullanın. İçerikleri dikkatlice oku ve cevabında kullan. Eğer cevabı bilmiyorsanız, sadece bilmediğinizi söyleyin. En fazla üç cümle kullanın ve cevabı kısa tutun. Cevap Türkçe olmalı.

    Soru: {question} 

    Bağlam: {context} 

    Cevap: """,
    input_variables=["question", "context"]
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = prompt | llm | StrOutputParser()

########### Answer Grader ###########
prompt = PromptTemplate(
    template="""Sen, bir cevabın bir soruyu çözmek için yararlı olup olmadığını değerlendiren bir değerlendirme uzmanısın. 
        İşte verilen cevap:
        \n ------- \n
        {generation} 
        \n ------- \n
        İşte soru: {question}
        Cevabın soruyu çözmek için yararlı olup olmadığını belirlemek üzere 'evet' veya 'hayır' şeklinde ikili bir puan ver. 
        Bu ikili puanı, sadece 'puan' anahtarını içeren bir JSON formatında sağlayın. Açıklama veya ek bilgi vermeyin.""",
    input_variables=["generation", "question"],
)

answer_grader = prompt | llm_json | JsonOutputParser()


########### Graph State ###########
class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[str]


########### Nodes ###########

def retrieve(state: GraphState) -> Dict:
    """
    Retrieve documents relevant to the question
    :param state: GraphState: State of the graph
    :return: Dict: Updated state
    """
    print("---RETRIEVE---")
    question = state["question"]
    print(f"Question: {question}, type: {type(question)}")
    docs = vespa_retriever.invoke(question)
    top_docs = docs[:5]
    print(f"Top 5 documents: {top_docs}")
    return {"documents": top_docs, "question": question}


def generate(state: GraphState) -> Dict:
    """
    Generate an answer to the question using the retrieved documents
    :param state: GraphState: State of the graph
    :return: Dict: Updated state
    """
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    generation = rag_chain.invoke({"context": format_docs(documents), "question": question})
    return {"documents": documents, "question": question, "generation": generation}


def is_use(state: GraphState) -> Dict:
    """
    Grade the generation vs the question
    :param state: GraphState: State of the graph
    :return: Dict: Updated state
    """
    question = state["question"]
    generation = state["generation"]
    print("---GRADE GENERATION vs QUESTION---")

    puan = answer_grader.invoke({"question": question, "generation": generation})
    final_grade = puan["puan"]

    if final_grade == "evet":
        print("---DECISION: GENERATION ADDRESSES QUESTION---")
        return state
    else:
        print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
        state["generation"] = "Bilmiyorum!!"
        return state


########### Workflow ###########

def create_workflow():
    """
    Create the workflow graph
    :return: Runnable: Compiled workflow
    """
    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("grade_generation_v_documents_and_question", is_use)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "grade_generation_v_documents_and_question")
    graph.add_edge("grade_generation_v_documents_and_question", END)

    return graph.compile()


workflow = create_workflow()

def format_docs_for_display(docs):
    return "\n\n".join([f"Title: {doc.metadata['title']}\nContent: {doc.page_content}\nScore: {doc.metadata['score']}" for doc in docs])
########### Chatlit UI ###########

@cl.on_chat_start
async def on_chat_start():
    state = {
        "question": "",
        "generation": "",
        "documents": [],
        "rewrite_count": 0
    }
    cl.user_session.set("graph", workflow)
    cl.user_session.set("state", state)

    await cl.Message(
        content="Merhaba! Sadece MEB ile alakalı sorulara cevap veren bir yapay zeka asistanıyım, size nasıl yardımcı olabilirim?").send()

@cl.on_message
async def on_message(message: cl.Message):
    graph: Runnable = cl.user_session.get("graph")
    state = cl.user_session.get("state")

    state["question"] = message.content

    state = await graph.ainvoke(state)

    # Send the generated answer
    await cl.Message(content=state["generation"]).send()

    # Create a button to show relevant documents
    if state["documents"]:
        formatted_docs = format_docs_for_display(state["documents"])
        await cl.Message(
            content="Relevant Documents",
            actions=[
                cl.Action(name="view_docs", value="view", label="View Documents")
            ],
        ).send()

        @cl.action_callback("view_docs")
        async def on_action():
            await cl.Message(content=formatted_docs).send()
