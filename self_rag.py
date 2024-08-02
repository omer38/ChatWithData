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
            {"id": idx, "fields": {"title": el["section_topic"], "body": el["chunk"]}}# değişti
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

# Define Prompts and LLM chains
prompt = PromptTemplate(
    template="""Sen MEB dokümanları hakkında bilgili bir uzmansın. Çok bilgilisin ve bu bilgine göre soruları cevaplayacaksın. \n 
    Retrieve edilen doküman: \n\n {document} \n\n
    Kullanıcının sorusu: {question} \n
    Eğer doküman kullanıcın verdiği soruyla ilgili anahtar kelimeler içeriyorsa, ya da içerik olarak soruyla alakalıysa ilgili olarak derecelendir. \n
    Bu sıkı bir test olmak zorunda değil. Amaç yanlış alımları elemek. \n
    Belgenin soruyla ilgili olup olmadığını belirtmek için 'evet' veya 'hayır' şeklinde ikili bir puan verin. \n
    JSON olarak ikili puanı 'puan' adında tek bir anahtarla ve açıklama olmadan sağlayın.""",
    input_variables=["question", "document"],
)

retrieval_grader = prompt | llm_json | JsonOutputParser()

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

prompt = PromptTemplate(
    template="""Sen, bir cevabın bir dizi gerçeğe dayanıp dayanmadığını / desteklenip desteklenmediğini değerlendiren bir not vericisiniz. Kendine düşünmek için alan tanı ve dikkatli bir şekilde cevap ver. \n 
    İşte Gerçekler:
    \n ------- \n
    {documents} 
    \n ------- \n
    İşte cevap: {generation}
    Cevabın belirtilen faktörlere dayalı olup olmadığını göstermek için 'evet' veya 'hayır' şeklinde ikili bir puan verin. \n
    İkili puanı, açıklama olmadan ve yalnızca 'puan' adında tek bir anahtarla JSON olarak sağlayın.""",
    input_variables=["generation", "documents"],
)

hallucination_grader = prompt | llm_json | JsonOutputParser()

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

re_write_prompt = PromptTemplate(
    template="""Sen girilen bir soruyu optimize edilmiş daha iyi bir sürüme dönüştüren bir soru yeniden yazıcısın. Bu önemli bir görev, kendine düşünmek için alan tanı. Dikkatli bir şekilde cevap ver. \n 
     Vektör store retrieval için ilk soruya bak ve geliştirilmiş bir soru formüle et. \n
     İşte ilk soru: \n\n {question}. Önsöz içermeyen, ve ek bilgi vermeyen geliştirilmiş soru(sakın ek bilgi verme!): \n """,
    input_variables=["question"],
)

question_rewriter = re_write_prompt | llm | StrOutputParser()


class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[str]
    rewrite_count: int


def retrieve(state: GraphState) -> Dict:
    print("---RETRIEVE---")
    question = state["question"]
    docs = vespa_retriever.invoke(question)
    top_docs = docs[:5]
    print(f"Top 5 documents: {top_docs}")
    return {"documents": top_docs, "question": question, "rewrite_count": state.get("rewrite_count", 0)}

def generate(state: GraphState) -> Dict:
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    generation = rag_chain.invoke({"context": format_docs(documents), "question": question})
    return {"documents": documents, "question": question, "generation": generation, "rewrite_count": state.get("rewrite_count", 0)}

def grade_documents(state: GraphState) -> Dict:
    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]
    # Score each doc
    filtered_docs = []
    for d in documents:
        puan = retrieval_grader.invoke({"question": question, "document": d.page_content})
        grade = puan["puan"]
        if grade == "evet":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            continue
    return {"documents": filtered_docs, "question": question, "rewrite_count": state.get("rewrite_count", 0)}


def transform_query(state: GraphState) -> Dict:
    print("---TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]
    rewrite_count = state.get("rewrite_count", 0) + 1

    # Re-write question
    better_question = question_rewriter.invoke({"question": question})
    if rewrite_count >= 3:
        print("---TRANSFORM QUERY: REWRITE COUNT EXCEEDED---")
        return {"documents": documents, "question": question, "rewrite_count": rewrite_count,
                "generation": "Bilmiyorum!!"}
    else:
        return {"documents": documents, "question": better_question, "rewrite_count": rewrite_count}


def decide_to_generate(state: GraphState) -> str:
    print("---ASSESS GRADED DOCUMENTS---")
    filtered_documents = state["documents"]

    if not filtered_documents:
        # All documents have been filtered check_relevance
        # We will re-generate a new query
        print("---DECISION: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, TRANSFORM QUERY---")
        return "transform_query"
    else:
        # We have relevant documents, so generate answer
        print("---DECISION: GENERATE---")
        return "generate"


def decide_to_end(state: GraphState) -> str:
    print("----Decide to end----")

    print(state["rewrite_count"])  # For debug purposes

    if state["rewrite_count"] > 2:

        state["generation"] = "Bilmiyorum!!"

        return "end"

    else:
        return "retrieve"


def grade_generation_v_documents_and_question(state: GraphState) -> str:
    print("---CHECK HALLUCINATIONS---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]

    puan = hallucination_grader.invoke({"documents": documents, "generation": generation})
    grade = puan["puan"]
    # Check hallucination
    if grade == "evet":
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        # Check question-answering
        print("---GRADE GENERATION vs QUESTION---")
        puan = answer_grader.invoke({"question": question, "generation": generation})
        grade = puan["puan"]
        if grade == "evet":
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        else:
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
            return "not useful"
    else:
        print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
        return "not supported"


def create_workflow():
    workflow = StateGraph(GraphState)

    # Define the nodes
    workflow.add_node("retrieve", retrieve)  # retrieve
    workflow.add_node("grade_documents", grade_documents)  # grade documents
    workflow.add_node("generate", generate)  # generate
    workflow.add_node("transform_query", transform_query)  # transform_query

    # Build graph
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
        },
    )

    workflow.add_conditional_edges(
    "transform_query",
    decide_to_end,
    {
        "end": END, # If the rewrite count is less than 3, then generate
        "retrieve": "retrieve",
    },
)
    workflow.add_conditional_edges(
        "generate",
        grade_generation_v_documents_and_question,
        {
            "not supported": "transform_query",
            "useful": END,
            "not useful": "transform_query",
        },
    )

    # Compile
    return workflow.compile()


workflow = create_workflow()

def format_docs_for_display(docs):
    return "\n\n".join([f"Title: {doc.metadata['title']}\nContent: {doc.page_content}\nScore: {doc.metadata['score']}" for doc in docs])

async def output_thought(message: str):
    await cl.Message(content=f"Thought: {message}", type="thought").send()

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
