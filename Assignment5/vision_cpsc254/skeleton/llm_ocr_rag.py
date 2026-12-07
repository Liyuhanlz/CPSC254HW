#!/usr/bin/env python3
# llm_ocr_rag.py
"""
RAG pipeline for receipt OCR.

reference knowledge : true_receipt_contents.txt
noisy input         : extracted_receipt_contents.txt
vector database     : Chroma
LLM                 : gpt-oss on the Nautilus Hypercluster

For each receipt, the noisy OCR text is used to retrieve the most similar chunks of the reference
file; the LLM then answers a question (e.g. "list all purchased items") using BOTH the OCR text and
the retrieved reference chunks.

Usage:
    python llm_ocr_rag.py                         # run the demo queries on every receipt
    python llm_ocr_rag.py --receipt 1.jpg         # one receipt only
    python llm_ocr_rag.py --query "What is the total?" --receipt 4.jpg
    python llm_ocr_rag.py --no-rag                # same queries WITHOUT the reference (baseline)
    python llm_ocr_rag.py --interactive           # type your own queries

Requires a .env file containing OPENAI_API_KEY=<api key>
"""
import argparse
import os
import re
import shutil

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

TRUE_FILE = "true_receipt_contents.txt"
OCR_FILE = "extracted_receipt_contents.txt"
CHROMA_DIR = "./chroma_db_receipts"

DEMO_QUERIES = [
    "List all purchased items on this receipt.",
    "List every purchased item with its price.",
    "What is the store name and the total amount?",
]

##########################################################
# Step 1. Connect to GPT-OSS (Nautilus Hypercluster)
##########################################################
llm = ChatOpenAI(
    model="gpt-oss",
    api_key=os.environ["OPENAI_API_KEY"],
    base_url="https://ellm.nrp-nautilus.io/v1",
    temperature=0,
)

##########################################################
# Step 2. Load + split the reference text, build Chroma
##########################################################
def build_vectorstore():
    with open(TRUE_FILE, encoding="utf-8") as fh:
        text = fh.read()

    # Receipts are short, so use small chunks; prefer to split at receipt boundaries first.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n=== ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents([Document(page_content=text, metadata={"source": TRUE_FILE})])

    embedding_model = HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")

    # Always rebuild so edits to it are never ignored.
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
    vs = Chroma.from_documents(documents=chunks, embedding=embedding_model, persist_directory=CHROMA_DIR)
    print(f"Indexed {len(chunks)} reference chunks from {TRUE_FILE}")
    return vs

##########################################################
# Step 3. Load the noisy OCR text, one entry per receipt
##########################################################
def load_ocr_receipts():
    """Parse extracted_receipt_contents.txt  ('=== 3.jpg ===' headers) into {name: text}."""
    with open(OCR_FILE, encoding="utf-8") as fh:
        raw = fh.read()
    parts = re.split(r"^=== (.+?) ===\s*$", raw, flags=re.M)
    # parts = ['', name1, text1, name2, text2, ...]
    return {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}

##########################################################
# Step 4. Prompts
##########################################################
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You help clean up noisy OCR text from shopping receipts. You are given (1) the OCR text of one "
     "receipt, which contains recognition errors, and (2) reference text: correct transcriptions of "
     "receipts. Use the reference to fix misread item names and prices, but ONLY use reference lines "
     "that clearly match this receipt (same store, same items/prices). Do not invent items. If an item "
     "cannot be confirmed, list it as it appears in the OCR text and mark it '(uncertain)'. Answer "
     "concisely."),
    ("human",
     "OCR TEXT:\n{ocr}\n\nREFERENCE TEXT:\n{context}\n\nQUESTION: {question}"),
])

BASELINE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You help clean up noisy OCR text from shopping receipts. Use only the OCR text provided. Do not "
     "invent items. Mark items you are unsure about with '(uncertain)'. Answer concisely."),
    ("human", "OCR TEXT:\n{ocr}\n\nQUESTION: {question}"),
])

def answer(question, ocr_text, vectorstore, use_rag=True, k=4):
    if use_rag:
        # Retrieve with the receipt's own OCR text: similar words/prices pull up the right reference chunk.
        docs = vectorstore.similarity_search(ocr_text[:1500], k=k)
        context = "\n---\n".join(d.page_content for d in docs)
        msgs = RAG_PROMPT.format_messages(ocr=ocr_text, context=context, question=question)
    else:
        msgs = BASELINE_PROMPT.format_messages(ocr=ocr_text, question=question)
    return llm.invoke(msgs).content

def main():
    ap = argparse.ArgumentParser(description="RAG for receipt OCR (gpt-oss + Chroma)")
    ap.add_argument("--query", type=str, default=None, help="a single question to ask")
    ap.add_argument("--receipt", type=str, default=None, help="receipt name from the OCR file, e.g. 1.jpg")
    ap.add_argument("--no-rag", action="store_true", help="skip retrieval (baseline for comparison)")
    ap.add_argument("--interactive", action="store_true", help="type your own questions")
    ap.add_argument("-k", type=int, default=4, help="reference chunks to retrieve")
    args = ap.parse_args()

    receipts = load_ocr_receipts()
    if args.receipt:
        if args.receipt not in receipts:
            raise SystemExit(f"{args.receipt} not found. Available: {', '.join(receipts)}")
        receipts = {args.receipt: receipts[args.receipt]}

    vs = None if args.no_rag else build_vectorstore()
    mode = "WITHOUT reference (baseline)" if args.no_rag else "WITH RAG reference"

    if args.interactive:
        while True:
            q = input("\nQuestion (blank to quit): ").strip()
            if not q:
                break
            for name, ocr in receipts.items():
                print(f"\n[{name}] {mode}\n{answer(q, ocr, vs, not args.no_rag, args.k)}")
        return

    queries = [args.query] if args.query else DEMO_QUERIES
    for name, ocr in receipts.items():
        for q in queries:
            print("=" * 78)
            print(f"Receipt: {name}   Mode: {mode}")
            print(f"Query  : {q}")
            print("-" * 78)
            print(answer(q, ocr, vs, not args.no_rag, args.k))

if __name__ == "__main__":
    main()