import argparse
import os
import subprocess

os.environ["MODEL_NAME"]="c4ai-command-r-plus-GPTQ"
os.environ["MODEL_BASE_URL"]="https://60l6qo8vnmss71-8000.proxy.runpod.net"
os.environ["OPENAI_API_KEY"] = "Omer"
def parse_arguments():
    parser = argparse.ArgumentParser(description="A basic RAG application")

    # Adding positional arguments with choices
    parser.add_argument("--retrieve", type= str, choices=["e5_colbert_minilm", "bm25_colbert_mxbai", "e5_colbert", "bm25_colbert"],
                        help="Select the ranking model: The options are: e5_colbert_minilm, bm25_colbert_mxbai, e5_colbert, bm25_colbert.")
    parser.add_argument("--model", type=str, choices=["gemma2","command-r"], help="Model choice: gemma2 or command-r")
    parser.add_argument("--rag", type=str, choices=["rag","self-rag"], help="RAG or Self-RAG choice: rag or self-rag")

    # Parsing the arguments
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # Set environment variables
    os.environ['RETRIEVE_METHOD'] = args.retrieve
    os.environ['MODEL_CHOICE'] = args.model
    os.environ['RAG_CHOICE'] = args.rag
    try:
        if args.rag == "rag":
            subprocess.run(["chainlit", "run", "rag.py"])
        else:
            subprocess.run(["chainlit", "run", "self_rag.py"])
    except Exception as e:
        print(f"Failed to run the application: {e}")
