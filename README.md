# Project Name: Chat with MEB Data
This project implements a chatbot with Retrieval-Augmented-Generation for answering questions related to MEB documents.
It uses Chainlit UI for chat interface and Vespa document store for storing and retrieving documents.
There are two different LLM options for generation: Gemma2 and Command-R.

## Installation
Steps to install the project:
```bash
git clone ....
cd your repo name
pip install -r requirements.txt
```

## Configuration
There are different options for configuration:

1. Large Language Model:
    - Gemma2 : There different options to run gemma2 locally. But I will explain the Ollama option.
        - Download Ollama to your local machine.
        - Choose your model, I chose gemma2.:
            ```bash
            ollama pull gemma2
            ollama run gemma2 # To see how it works locally using the command line. But not used in this project.
            ```
    - Command-R Plus
      Configure the model files in run.py file:

2. Retrieval Process:
There are different options for retrieval and reranking and these are implemented in Vespa db.
Available options are:
    - BM25
    - E5
    - ColBERT
    - Cross-Encoder RoBERTa based: mxbai-rerank-xsmall-v1
    - Cross-Encoder BERT based: ms-marco-MiniLM-L-6-v2

3. RAG Choice:
   - RAG : Retrieve documents and just check the relevance at the end with is_use flag.
   - Self-RAG

!! To use the cross-encoder models, you need to download the model files and put them in the models folder. !!

Multi-Step retrieval process are implemented in this project.

- "e5_colbert" : E5 for first phase retrieval and ColBERT for second step reranking.
- "bm25_colbert" : BM25 for first phase retrieval and ColBERT for second step reranking.
- "e5_colbert_minilm": E5 for first phase retrieval ColBERT for second step reranking and RoBERTa based cross-encoder for third step reranking.
- "bm25_colbert_mxbai": BM25 for first phase retrieval ColBERT for second step reranking and BERT based cross-encoder for third step reranking.

## Run the Project
To run the project, you need to run the following command:
```bash
python3 run.py --retrieve [choose retrieval process] --model [choose LLM model: gemma2 or command-r] --rag [choose RAG process: rag or self-rag]
```
Then open localhost:8000 in your browser to see the chat interface.
