# -----------------------------------------------------------------------------------------------------------
# Original Author: Fareed Khan
# Original Source: Building an Agentic Deep-Thinking RAG Pipeline to Solve Complex Queries
# https://levelup.gitconnected.com/building-an-agentic-deep-thinking-rag-pipeline-to-solve-complex-queries-af69c5e044db
# https://github.com/FareedKhan-dev/deep-thinking-rag


# -----------------------------------------------------------------------------------------------------------
# Modifications and Updates by: Mark W Kiehl
# http://mechatronicsolutionsllc.com/
# http://www.savvysolutions.info/savvycodesolutions/
# Modifications are subject to:
#   MIT License:
#   Copyright (c) 2025 Mechatronic Solutions LLC


# Define the script version in terms of Semantic Versioning (SemVer)
# when Git or other versioning systems are not employed.
__version__ = "0.0.0"
from pathlib import Path
print("'" + Path(__file__).stem + ".py'  v" + __version__)

"""
This Python script is derived from the article "Building an Agentic Deep-Thinking RAG Pipeline to Solve Complex Queries" by Fareed Khan.

Building an Agentic Deep-Thinking RAG Pipeline to Solve Complex Queries
Fareed Khan

https://levelup.gitconnected.com/building-an-agentic-deep-thinking-rag-pipeline-to-solve-complex-queries-af69c5e044db
https://github.com/FareedKhan-dev/deep-thinking-rag


Source data:  https://www.sec.gov/Archives/edgar/data/1045810/000104581023000017/nvda-20230129.htm#i8ce5c25b938445b1bec835777d6cece9_13


Library calls have been updated to the current versions of:
Langchain                                1.0.3
langchain-classic                        1.0.0
langchain-community                      0.4.1
langchain-core                           1.0.2
langchain-openai                         1.0.1
langchain-tavily                         0.2.12
langchain-text-splitters                 1.0.0
chromadb                                 1.3.0
pydantic                                 2.12.3
pydantic_core                            2.41.4
sentence-transformers                    5.1.2


The import of the NVIDA 10-K file online filing has been completely re-written because I could not duplicate the success the author claimed with his code. 

The 'plan_node' function has been altered to avoid an infinite loop I experienced where the flow never continued from Step 1 to Step 2. 


Below are the required PIP INSTALLS:

pip install bs4

pip install langchain
pip install langchain-community
pip install langchain-openai
pip install langchain-core
pip install langchain-text-splitters
pip install langchain-tavily

pip install chromadb
pip install pydantic
pip install rich
pip install numpy
pip install rank-bm25
pip install sentence-transformers
pip install huggingface_hub[hf_xet]

pip install dotenv

"""


# Central Configuration Dictionary to manage all system parameters
config = {
    "data_dir": "./data",                                           # Directory to store raw and cleaned data
    "vector_store_dir": "./vector_store",                           # Directory to persist our vector store
    "llm_provider": "openai",                                       # The LLM provider we are using
    "reasoning_llm": "gpt-4o",                                      # The powerful model for planning and synthesis
    "fast_llm": "gpt-4o-mini",                                      # A faster, cheaper model for simpler tasks like the baseline RAG
    "embedding_model": "text-embedding-3-small",                    # The model for creating document embeddings
    "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",       # The model for precision reranking
    "max_reasoning_iterations": 7,                                  # A safeguard to prevent the agent from getting into an infinite loop
    "top_k_retrieval": 10,                                          # Number of documents for initial broad recall
    "top_n_rerank": 3,                                              # Number of documents to keep after precision reranking
    "header_user_ageint": "Mark W Kiehl - markwkiehl@gmail.com",    # Update with your name and email.  Used for request header.
    "graph_recursion_limit": 100                                    # LangGraph recursion_limit
}


import os                  # For interacting with the operating system (e.g., managing environment variables)
import re                  # For regular expression operations, useful for text cleaning
import json                # For working with JSON data
from getpass import getpass # To securely prompt for user input like API keys without echoing to the screen
from pprint import pprint   # For pretty-printing Python objects, making them more readable
import uuid                # To generate unique identifiers
from typing import List, Dict, TypedDict, Literal, Optional # For type hinting to create clean, readable, and maintainable code


import requests # For making HTTP requests to download the document
from bs4 import BeautifulSoup # A powerful library for parsing HTML and XML documents

#from langchain.docstore.document import Document # obsolete
from langchain_core.documents import Document

from langchain_community.document_loaders import TextLoader # A simple loader for .txt files
#from langchain.text_splitter import RecursiveCharacterTextSplitter # A standard text splitter - OBSOLETE
from langchain_text_splitters import RecursiveCharacterTextSplitter  # A standard text splitter

from langchain_community.vectorstores import Chroma # The vector store we will use
from langchain_openai import OpenAIEmbeddings # The function to create embeddings

from langchain_core.prompts import ChatPromptTemplate # For creating prompt templates
from langchain_openai import ChatOpenAI # The OpenAI chat model interface
# RunnablePassThrough is a tool to pass inputs through a LangChain Expression Language (LCEL) chain unchanged.
# from langchain_core.runnable import RunnablePassthrough # OBSOLETE
from langchain_core.runnables.passthrough import RunnablePassthrough
#from langchain_core import RunnablePassThrough
from langchain_core.output_parsers import StrOutputParser # To parse the LLM's output as a simple string

from rich.console import Console # For pretty-printing output with markdown
from rich.markdown import Markdown

from langchain_core.documents import Document

#from langchain_core.pydantic_v1 import BaseModel, Field     # OBSOLETE.  Use: pip install --upgrade pydantic and the next import:
from pydantic import BaseModel, Field

# Planner Agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from rich.pretty import pprint as rprint

from langchain_core.output_parsers import StrOutputParser # To parse the LLM's output as a simple string

import numpy as np # A fundamental library for numerical operations in Python
from rank_bm25 import BM25Okapi # The library for implementing the BM25 keyword search algorithm

import uuid # We'll use this to give each chunk a unique ID, which is good practice

from sentence_transformers import CrossEncoder # The library for using cross-encoder models

#from langchain_community.tools.tavily_search import TavilySearchResults     # OBSOLETE
from langchain_tavily import TavilySearch

from langgraph.graph import StateGraph, END # Import the main graph components

#from IPython.display import Image, display
#from PIL import Image
#import io


# Imports required for modifications & additiohns by Mark W Kiehl
from pathlib import Path
from dotenv import load_dotenv
import openai
from typing import List, Dict, Tuple

# ---------------------------------------------------------------------------
# API Keys

# IMPORTANT:
# Create a .env file in the same folder as this script and populate it with the API key for OpenAI.
# OPENAI_API_KEY=your_164_char_open_api_key

load_dotenv()

# Helper function to securely set environment variables if they are not already present
def _set_env(var: str):
    # Check if the environment variable is not already set
    if not os.environ.get(var):
        # If not, prompt the user to enter it securely
        os.environ[var] = getpass(f"Enter your {var}: ")

# Set the API keys for the services we will use
_set_env("OPENAI_API_KEY")      # For accessing OpenAI models (GPT-4o, embeddings)
_set_env("LANGSMITH_API_KEY")   # For tracing and debugging with LangSmith
_set_env("TAVILY_API_KEY")      # For the web search tool

# Enable LangSmith tracing to get detailed logs and visualizations of our agent's execution
os.environ["LANGSMITH_TRACING"] = "true"
# Define a project name in LangSmith to organize our runs
os.environ["LANGSMITH_PROJECT"] = "Advanced-Deep-Thinking-RAG"

# NOTE: The LangChain classes you use, specifically OpenAIEmbeddings and ChatOpenAI, are designed to automatically read the OPENAI_API_KEY from your system's environment variables (os.environ) if you do not pass it as a parameter.

# ---------------------------------------------------------------------------



def download_and_parse_10k(url, doc_path_raw, doc_path_clean):
    """ 
    Significantly modified by Mark W Kiehl from the code published in the article.

    """

    # Check if the cleaned file already exists to avoid re-downloading
    if os.path.exists(doc_path_clean):
        print(f"Cleaned 10-K file already exists at: {doc_path_clean}")
        return

    if not os.path.exists(doc_path_raw):
        print(f"Downloading 10-K filing from {url}...")
        # Set a User-Agent header to mimic a browser, as some servers block scripts
        #headers = {'User-Agent': 'Mozilla/5.0'}
        headers = {
            'User-Agent': f"{config['header_user_ageint']}",
            'Accept-Encoding': 'gzip, deflate',  # Recommended by SEC
            'Host': 'www.sec.gov'               # Recommended by SEC
        }
        # Make the GET request to the URL
        response = requests.get(url, headers=headers)
        # Raise an error if the download fails (e.g., 404 Not Found)
        response.raise_for_status()

        # Save the raw HTML content to a file for inspection
        with open(doc_path_raw, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print(f"Raw document saved to {doc_path_raw}")

    # Open the raw HTML file and Create a Soup Object
    with open(doc_path_raw, 'r', encoding='utf-8') as file:
        #soup = BeautifulSoup(file, 'html.parser')
        
        soup = BeautifulSoup(file, 'html.parser') 

        # 3. Extract the clean text
        clean_text = soup.get_text(separator='\n\n')

        # Optional: Clean up extra whitespace and empty lines
        lines = (line.strip() for line in clean_text.splitlines())
        clean_text = '\n'.join(line for line in lines if line)

        # 1. CLEANUP STEP: Remove the page number and "Table of Contents" pattern
        # The pattern is: (one or more digits) + \n + "Table of Contents" + \n
        # \d+ matches one or more digits (the page number)
        # \s* matches any intermediate whitespace (including newlines)
        # re.DOTALL makes '.' match newlines, ensuring the match works across lines
        
        # Use a more robust search pattern to catch common variations in spacing:
        page_toc_pattern = r'\n\s*\d+\s*\n\s*Table of Contents\s*\n'
        clean_text = re.sub(page_toc_pattern, '\n', clean_text, flags=re.IGNORECASE | re.DOTALL)
        
        # Remove single-line page numbers (often remaining at the bottom/top)
        single_page_pattern = r'\n\s*\d+\s*\n'
        clean_text = re.sub(single_page_pattern, '\n', clean_text)
        
        # Remove the "•" bullet character.
        clean_text = clean_text.replace("•", "")

        # Remove extra whitespace and empty lines
        lines = (line.strip() for line in clean_text.splitlines())
        clean_text = '\n'.join(line for line in lines if line)

        print("✅ Successfully Extracted Text (Preserving Whitespace):\n")

    # Save the final cleaned text to a .txt file
    with open(doc_path_clean, 'w', encoding='utf-8') as f:
        f.write(clean_text)
    print(f"Cleaned text content extracted and saved to {doc_path_clean}")


# Pydantic model for a single step in the agent's reasoning plan
class Step(BaseModel):
    # A specific, answerable sub-question for this research step
    sub_question: str = Field(description="A specific, answerable question for this step.")
    # The agent's justification for why this step is necessary
    justification: str = Field(description="A brief explanation of why this step is necessary to answer the main query.")
    # The specific tool to use for this step: either internal document search or external web search
    tool: Literal["search_10k", "search_web"] = Field(description="The tool to use for this step.")
    # A list of critical keywords to improve the accuracy of the search
    keywords: List[str] = Field(description="A list of critical keywords for searching relevant document sections.")
    # (Optional) A likely document section to perform a more targeted, filtered search within
    document_section: Optional[str] = Field(description="A likely document section title (e.g., 'Item 1A. Risk Factors') to search within. Only for 'search_10k' tool.")


# Pydantic model for the overall plan, which is a list of individual steps
class Plan(BaseModel):
    # A list of Step objects that outlines the full research plan
    steps: List[Step] = Field(description="A detailed, multi-step plan to answer the user's query.")


# A TypedDict to store the results of a completed step in our research history
class PastStep(TypedDict):
    step_index: int              # The index of the completed step (e.g., 1, 2, 3)
    sub_question: str            # The sub-question that was addressed in this step
    retrieved_docs: List[Document] # The precise documents retrieved and reranked for this step
    summary: str                 # The agent's one-sentence summary of the findings from this step


# The main state dictionary that will be passed between all nodes in our LangGraph agent
class RAGState(TypedDict):
        original_question: str     # The initial, complex query from the user that starts the process
        plan: Plan                 # The multi-step plan generated by the Planner Agent
        past_steps: List[PastStep] # A cumulative history of completed research steps and their findings
        current_step_index: int    # The index of the current step in the plan being executed
        retrieved_docs: List[Document] # Documents retrieved in the current step (results of broad recall)
        reranked_docs: List[Document]  # Documents after precision reranking in the current step
        synthesized_context: str   # The concise, distilled context generated from the reranked docs
        final_answer: str          # The final, synthesized answer to the user's original question



class RetrievalDecision(BaseModel):
    # The chosen retrieval strategy. Must be one of these three options.
    strategy: Literal["vector_search", "keyword_search", "hybrid_search"]
    # The agent's justification for its choice.
    justification: str



def check_openai_key():
    """Checks the validity of the OPENAI_API_KEY and diagnoses common API errors."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("❌ Error: OPENAI_API_KEY environment variable is not set.")
        return False
    
    try:
        # Initialize the client using the environment variable
        client = openai.OpenAI()
        # Make a low-cost call (list models) that requires authentication
        client.models.list()
        print("✅ Success: OpenAI API key is valid and authentication succeeded.")
        return True
    except openai.AuthenticationError:
        print("❌ Fatal Error: Invalid API Key. Please check the value in your .env file or environment.")
        return False
    except openai.APIError as e:
        # A common 429 error is insufficient_quota
        if e.status_code == 429 and "insufficient_quota" in str(e):
            print("⚠️ Warning: Valid key, but **Insufficient Quota (Error 429)**. Check your plan and billing details on the OpenAI platform.")
            return False
        else:
            print(f"❌ Error: An unexpected API error occurred (Status {e.status_code}): {e}")
            return False
    except Exception as e:
        print(f"❌ Error: An unexpected issue occurred: {e}")
        return False


# A helper function to format the list of retrieved documents into a single string
def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def shallow_rag_pipeline():
    """

    Check the OpenAI API key
    Downloading and parsing NVIDIA's 2023 10-K filing

    """

    # ADD THE CALL TO THE CHECK FUNCTION HERE:
    key_is_accepted = check_openai_key()
    if not key_is_accepted and "Insufficient Quota" not in key_is_accepted:
        # If the key is outright invalid, stop execution
        exit()


    print("Downloading and parsing NVIDIA's 2023 10-K filing...")
    # Execute the download and parsing function
    url_10k = "https://www.sec.gov/Archives/edgar/data/1045810/000104581023000017/nvda-20230129.htm"
    doc_path_raw = Path.cwd().joinpath("nvda-20230129_raw.txt")
    doc_path_clean = Path.cwd().joinpath("nvda-20230129_clean.txt")
    print(f"doc_path_raw: {doc_path_raw}")

    download_and_parse_10k(url_10k, str(doc_path_raw), str(doc_path_clean))

    # Open the cleaned file and print a sample to verify the result
    with open(doc_path_clean, 'r', encoding='utf-8') as f:
        print("\n--- Sample content from cleaned 10-K ---")
        print(f.read(1000) + "...")

    print("Loading and chunking the document...")
    # Initialize the loader with the path to our cleaned 10-K file
    loader = TextLoader(doc_path_clean, encoding='utf-8')
    # Load the document into memory
    documents = loader.load()

    # Initialize the text splitter with a defined chunk size and overlap
    # chunk_size=1000: Each chunk will be approximately 1000 characters long.
    # chunk_overlap=150: Each chunk will share 150 characters with the previous one to maintain some context.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    # Split the loaded document into smaller, manageable chunks
    doc_chunks = text_splitter.split_documents(documents)

    print(f"Document loaded and split into {len(doc_chunks)} chunks.")


    print("Creating baseline vector store...")
    # Initialize the embedding function using the model specified in our config
    #embedding_function = OpenAIEmbeddings(model=config['embedding_model'])      # Default batch size is typically 1000 and can cause rate limit errors.
    embedding_function = OpenAIEmbeddings(
            model=config['embedding_model'],
            #chunk_size=100  # <--- ADD THIS PARAMETER to limit documents per API call.  Lower number causees more independent API calls
        )


    # Create the Chroma vector store from our document chunks
    # This process takes each chunk, creates an embedding for it, and indexes it.
    baseline_vector_store = Chroma.from_documents(
        documents=doc_chunks,
        embedding=embedding_function
    )
    # Create a retriever from the vector store
    # The retriever is the component that will actually perform the search.
    # search_kwargs={"k": 3}: This tells the retriever to return the top 3 most relevant chunks for any given query.
    baseline_retriever = baseline_vector_store.as_retriever(search_kwargs={"k": 3})

    print(f"Vector store created with {baseline_vector_store._collection.count()} embeddings.")


    # This template instructs the LLM on how to behave.
    # {context}: This is where we will inject the content from our retrieved documents.
    # {question}: This is where the user's original question will go.
    template = """You are an AI financial analyst. Answer the question based only on the following context:
    {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    # We use our 'fast_llm' for this simple task, as defined in our config
    llm = ChatOpenAI(model=config["fast_llm"], temperature=0)

    # The complete RAG chain defined using LCEL's pipe (|) syntax
    baseline_rag_chain = (
        # The first step is a dictionary that defines the inputs to our prompt
        {"context": baseline_retriever | format_docs, "question": RunnablePassthrough()}
        # The context is generated by taking the question, passing it to the retriever, and formatting the result
        # The original question is passed through unchanged
        | prompt # The dictionary is then passed to the prompt template
        | llm # The formatted prompt is passed to the language model
        | StrOutputParser() # The LLM's output message is parsed into a string
    )

    # Initialize the rich console for better output formatting
    console = Console()

    # Our complex, multi-hop, multi-source query
    complex_query_adv = "Based on NVIDIA's 2023 10-K filing, identify their key risks related to competition. Then, find recent news (post-filing, from 2024) about AMD's AI chip strategy and explain how this new strategy directly addresses or exacerbates one of NVIDIA's stated risks."

    print("Executing complex query on the baseline RAG chain...")
    # Invoke the chain with our challenging query
    baseline_result = baseline_rag_chain.invoke(complex_query_adv)

    console.print("\n--- BASELINE RAG FAILED OUTPUT ---")
    # Print the result using markdown formatting for readability
    console.print(Markdown(baseline_result))
    # OUTPUT:
    """
    --- BASELINE RAG FAILED OUTPUT ---
    Based on NVIDIA's 2023 10-K filing, the key risks related to competition include:

    1 Failure to Meet Evolving Needs: NVIDIA faces the risk of not being able to meet the changing demands of the industry and markets, which could adversely impact their financial      
    results.
    2 Intensifying Competition: The company anticipates an increasingly competitive environment, particularly from companies that provide GPUs, CPUs, DPUs, and other accelerated
    computing products. Competitors may have greater resources, making it challenging for NVIDIA to keep pace with technological changes and customer needs.
    3 Competitors with Greater Resources: Some competitors may possess superior marketing, financial, distribution, and manufacturing capabilities, which could allow them to adapt more  
    quickly to market changes.

    Regarding AMD's AI chip strategy, recent news from 2024 indicates that AMD has made significant advancements in its AI chip offerings, focusing on developing high-performance GPUs    
    specifically designed for AI workloads. This strategy includes enhancing their architecture to better compete with NVIDIA's leading position in the AI space.

    This new strategy directly addresses NVIDIA's stated risk of competition by intensifying the competitive landscape in the AI chip market. AMD's advancements could exacerbate NVIDIA's 
    risk of failing to meet the evolving needs of the market, as AMD's products may attract customers looking for alternatives to NVIDIA's offerings. Additionally, if AMD's resources and 
    innovations allow them to capture market share, it could further challenge NVIDIA's ability to maintain its competitive edge and financial performance.
    """


def item_nos_and_titles():
    """
    Returns a canonical dictionary of Form 10-K item numbers and their standard titles.
    This list is used to define the sections we are looking for in the document body.
    """
    form_10k_items = {
        "Item 1.": "Business",
        "Item 1A.": "Risk Factors",
        "Item 1B.": "Unresolved Staff Comments",
        "Item 2.": "Properties",
        "Item 3.": "Legal Proceedings",
        "Item 4.": "Mine Safety Disclosures",
        "Item 5.": "Market for Registrant’s Common Equity, Related Stockholder Matters and Issuer Purchases of Equity Securities",
        "Item 6.": "[Reserved]",
        "Item 7.": "Management’s Discussion and Analysis of Financial Condition and Results of Operations",
        "Item 7A.": "Quantitative and Qualitative Disclosures About Market Risk",
        "Item 8.": "Financial Statements and Supplementary Data",
        "Item 9.": "Changes in and Disagreements With Accountants on Accounting and Financial Disclosure",
        "Item 9A.": "Controls and Procedures",
        "Item 9B.": "Other Information",
        "Item 9C.": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
        "Item 10.": "Directors, Executive Officers and Corporate Governance",
        "Item 11.": "Executive Compensation",
        "Item 12.": "Security Ownership of Certain Beneficial Owners and Management and Related Stockholder Matters",
        "Item 13.": "Certain Relationships and Related Transactions, and Director Independence",
        "Item 14.": "Principal Accountant Fees and Services",
        "Item 15.": "Exhibit and Financial Statement Schedules",
        "Item 16.": "Form 10-K Summary"
    }
    return form_10k_items


def build_10k_section_titles(raw_text, verbose:bool=False):
    """
    Parses a 10-K filing using a canonical list of section headers for reliable splitting.

    Args:
        raw_text (str): The full text content of the 10-K filing.

    Returns:
        tuple: A tuple containing item_identifiers, section_map, extracted_content.
    """
    
    # 1. Get canonical item list and prepare identifiers.
    item_map = item_nos_and_titles()
    
    # Create the list of uppercase keys (e.g., "ITEM 1.", "ITEM 1A.") for document matching
    item_identifiers = [key.upper() for key in item_map.keys()]
    if verbose: print(f"\nitem_identifiers:\n{item_identifiers}")
    # ['ITEM 1.', 'ITEM 1A.', 'ITEM 1B.', 'ITEM 2.', 'ITEM 3.', 'ITEM 4.', 'ITEM 5.', 'ITEM 6.', 'ITEM 7.', 'ITEM 7A.', 'ITEM 8.', 'ITEM 9.', 'ITEM 9A.', 'ITEM 9B.', 'ITEM 9C.', 'ITEM 10.', 'ITEM 11.', 'ITEM 12.', 'ITEM 13.', 'ITEM 14.', 'ITEM 15.', 'ITEM 16.']
    
    # Create the canonical section map (Key -> Title)
    # Ensure all keys in the map are uppercase for consistent lookup later
    section_map = {key.upper(): title for key, title in item_map.items()}
    if verbose: print(f"\nsection_map:\n{section_map}")
    # {'ITEM 1.': 'Business', 'ITEM 1A.': 'Risk Factors', 'ITEM 1B.': 'Unresolved Staff Comments', 'ITEM 2.': 'Properties', 'ITEM 3.': 'Legal Proceedings', 'ITEM 4.': 'Mine Safety Disclosures', 'ITEM 5.': 'Market for Registrant’s Common Equity, Related Stockholder Matters and Issuer Purchases of Equity Securities', 'ITEM 6.': '[Reserved]', 'ITEM 7.': 'Management’s Discussion and Analysis of Financial Condition and Results of Operations', 'ITEM 7A.': 'Quantitative and Qualitative Disclosures About Market Risk', 'ITEM 8.': 'Financial Statements and Supplementary Data', 'ITEM 9.': 'Changes in and Disagreements With Accountants on Accounting and Financial Disclosure', 'ITEM 9A.': 'Controls and Procedures', 'ITEM 9B.': 'Other Information', 'ITEM 9C.': 'Disclosure Regarding Foreign Jurisdictions that Prevent Inspections', 'ITEM 10.': 'Directors, Executive Officers and Corporate Governance', 'ITEM 11.': 'Executive Compensation', 'ITEM 12.': 'Security Ownership of Certain Beneficial Owners and Management and Related Stockholder Matters', 'ITEM 13.': 'Certain Relationships and Related Transactions, and Director Independence', 'ITEM 14.': 'Principal Accountant Fees and Services', 'ITEM 15.': 'Exhibit and Financial Statement Schedules', 'ITEM 16.': 'Form 10-K Summary'}

    # Find the starting point of the document body after the Table of Contents and the Disclosure section
    # denoted by the unique string "© 2023 NVIDIA Corporation. All rights reserved.".
    start_phrase = "© 2023 NVIDIA Corporation. All rights reserved."

    # 2. Find the starting index of the phrase
    # str.find() returns the index of the first character of the substring,
    # or -1 if the substring is not found.
    start_index = raw_text.find(start_phrase)

    if start_index == -1:
        raise Exception(f"\nPhrase not found: '{start_phrase}'")

    if verbose:
        print(f"\n--- Search Result ---")
        print(f"Found phrase: '{start_phrase}'")
        print(f"Starting Position (Index): {start_index}")

    # 3. Calculate the starting point for content *after* the phrase
    # We add the length of the starting phrase to the start index.
    content_start_index = start_index + len(start_phrase)

    extraction_length = len(raw_text) - content_start_index

    # 4. Extract the content
    # This extracts 'extraction_length' characters starting right after the phrase.
    extracted_content = raw_text[content_start_index : content_start_index + extraction_length].strip()

    """
    print(f"\n--- Extracted Content ({extraction_length} characters) ---")
    # Print the extracted content, enclosed in a box for clear visualization
    print("=" * 70)
    print(extracted_content)
    print("=" * 70)
    """

    return item_identifiers, section_map, extracted_content


def parse_10k_sections(extracted_content: str, item_identifiers: List[str], section_map: Dict[str, str], verbose: bool=False) -> Tuple[List[str], List[str]]:
    """
    Splits the full 10-K text content into specific sections based on
    a list of Item identifiers (e.g., "ITEM 1A.").

    Args:
        extracted_content: The full, clean text of the 10-K document.
        item_identifiers: A sorted list of the Item identifiers (e.g., ["ITEM 1.", "ITEM 1A.", ...]).
        section_map: A dictionary mapping identifiers to user-friendly titles (e.g., {"ITEM 1A.": "Risk Factors"}).

    Returns:
        A tuple containing:
        - section_titles (List[str]): Titles of the extracted sections.
        - sections_content (List[str]): Content of the extracted sections.
    """
    section_titles = []
    sections_content = []
    
    # Store the start index of each identifier found in the text
    # The structure will be: [(index_of_identifier, identifier_string), ...]
    found_sections = []
    
    for identifier in item_identifiers:
        # We search for the identifier in the text
        # Using '\n' ensures we match the identifier at the start of a line, 
        # which is common for structured documents after cleaning.
        # We also need to escape the '.' if using regex, but str.find() is simpler.
        
        # We normalize the search phrase by adding a newline before it
        search_phrase = '\n' + identifier
        start_index = extracted_content.find(search_phrase)
        
        # If the identifier is found, store its index and the identifier itself
        if start_index != -1:
            # We add 1 to the index to account for the leading '\n' in the search_phrase
            found_sections.append((start_index + 1, identifier))

    # Ensure sections are sorted by their starting position in the document
    found_sections.sort(key=lambda x: x[0])
    
    num_sections = len(found_sections)
    if verbose: print(f"Found {num_sections} major sections to parse.")

    for i in range(num_sections):
        start_index, identifier = found_sections[i]
        
        # 1. Determine the end boundary for the current section
        if i < num_sections - 1:
            # The end of the current section is the start of the next section
            end_index = found_sections[i+1][0]
        else:
            # The end of the last section is the end of the entire document
            end_index = len(extracted_content)
            
        # 2. Extract the content slice
        # Start slicing *after* the identifier to exclude the section title itself
        content = extracted_content[start_index : end_index].strip()
        
        # 3. Get the user-friendly title
        title = section_map.get(identifier, f"Unknown Section: {identifier}")
        
        # 4. Separate the title from the content (the title is usually the first line)
        # Find the first double newline after the identifier
        content_start = content.find('\n\n')
        
        if content_start != -1:
            # The section title is everything before the first content break
            section_title = content[:content_start].strip()
            section_content = content[content_start:].strip()
        else:
            # Fallback: Treat the entire content as the section content if no break found
            section_title = title  # Use the mapped title
            section_content = content.strip()
            
        # Use the mapped title for consistency, but ensure the content is clean
        section_titles.append(title)
        sections_content.append(section_content)

    return section_titles, sections_content


def rerank_documents_function(reranker, query: str, documents: List[Document]) -> List[Document]:
    # If we have no documents to rerank, return an empty list immediately.
    if not documents: 
        return []
        
    # Create the pairs of [query, document_content] that the cross-encoder needs.
    pairs = [(query, doc.page_content) for doc in documents]
    
    # Use the reranker to predict a relevance score for each pair. This returns a list of scores.
    scores = reranker.predict(pairs)
    
    # Combine the original documents with their new scores.
    doc_scores = list(zip(documents, scores))
    
    # Sort the list of (document, score) tuples in descending order based on the score.
    doc_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Extract just the Document objects from the top N sorted results.
    # The number of documents to keep is controlled by 'top_n_rerank' in our config.
    reranked_docs = [doc for doc, score in doc_scores[:config["top_n_rerank"]]]
    
    return reranked_docs


def web_search_function(web_search_tool, query: str) -> List[Document]:
    """
    This is a revised Tavily web search tool.
    The one from the article relied on an old version of the Tavily library.
    """

    console = Console()

    # Invoke the Tavily search tool. The output is a dictionary (results_dict).
    #results_dict: Dict[str, Any] = web_search_tool.invoke({"query": query})
    #results_dict = web_search_tool.run(query)
    results_dict = web_search_tool.invoke({"query": query})

    if not isinstance(results_dict, dict):        
        # Gracefully handle the tool failure by logging and returning an empty list
        console.print(f"[!] Web search failed for query: '{query}'")
        console.print(f"[!] Tool returned an invalid format or error: {results_dict}")
        return [] # <--- THIS IS THE CRITICAL CHANGE: Return [] instead of raising


    # CRITICAL FIX: Extract the actual list of search results from the 'results' key.
    # The results list is nested inside the dictionary. We use .get() for safety.
    results_list: List[Dict[str, str]] = results_dict.get('results', [])
    
    # Format the results into a list of LangChain Document objects.
    # The loop now iterates over the list of result dictionaries.
    return [
        Document(
            # 'res' is now correctly a dictionary, allowing string-key access
            page_content=res["content"],
            # We store the source URL in the 'metadata' dictionary for citations.
            metadata={"source": res["url"]}
        ) 
        # Iterate over the extracted list
        for res in results_list
    ]



def planner_agent(verbose:bool=False):

    # Check to be sure the OpenAPI key is valid.
    key_is_accepted = check_openai_key()
    if not key_is_accepted and "Insufficient Quota" not in key_is_accepted:
        # If the key is outright invalid, stop execution
        raise Exception(f"The OpenAPI key is invalid")

    # -----------------------------------------------------------------------------------------------------------
    # Process the NVIDA 2023 10-K filing document

    print("Fetching and parsing NVIDIA's 2023 10-K filing...")
    # Execute the download and parsing function
    url_10k = "https://www.sec.gov/Archives/edgar/data/1045810/000104581023000017/nvda-20230129.htm"
    doc_path_raw = Path.cwd().joinpath("nvda-20230129_raw.txt")
    doc_path_clean = Path.cwd().joinpath("nvda-20230129_clean.txt")
    print(f"doc_path_raw: {doc_path_raw}")

    download_and_parse_10k(url_10k, str(doc_path_raw), str(doc_path_clean))

    """
    # Open the cleaned file and print a sample to verify the result
    with open(doc_path_clean, 'r', encoding='utf-8') as f:
        print("\n--- Sample content from cleaned 10-K ---")
        print(f.read(500) + "...")
    """

    print("Loading and chunking the document...")
    # Initialize the loader with the path to our cleaned 10-K file
    loader = TextLoader(doc_path_clean, encoding='utf-8')
    # Load the document into memory
    documents = loader.load()

    # Work with the raw text loaded earlier from the Document object.
    raw_text = documents[0].page_content
    print(f"len(raw_text): {len(raw_text)}")   # len(raw_text): 664290

    # Build a list of the "ITEM ##" identifiers for each section of interest in 'raw_text', 
    # a map of the ITEM ## and Section Title, and the start of the content with the sections. 
    item_identifiers, section_map, extracted_content = build_10k_section_titles(raw_text)

    # Programmatically parse 'extracted_content' into individual sections. 
    section_titles, sections_content = parse_10k_sections(extracted_content, item_identifiers, section_map)

    # You can now use section_titles and sections_content
    if verbose:
        print(f"len(section_titles): {len(section_titles)}")
        print(f"len(sections_content): {len(sections_content)}")

        if section_titles:
            print("\n--- Sample Titles ---")
            print(f"First Item/Title: {item_identifiers[0]} / {section_titles[0]}")
            print(f"Second Item/Title: {item_identifiers[1]} / {section_titles[1]}")
            print(f"Last Item/Title: {item_identifiers[-1]} / {section_titles[-1]}")

        if sections_content:
            print("\n--- Content Snippet for first item (First 100 chars) ---")
            print(sections_content[0][:100].replace('\n', ' ') + "...")

            print("\n--- Content Snippet for second item (First 100 chars) ---")
            print(sections_content[1][:100].replace('\n', ' ') + "...")

            print(f"\n--- Content Snippet for last item (First 100 chars) ---")
            print(sections_content[-1][:100].replace('\n', ' ') + "...")

    """
    len(section_titles): 16
    len(sections_content): 16

    --- Sample Titles ---
    First Item/Title: ITEM 1. / Business
    Last Item/Title: ITEM 16. / Principal Accountant Fees and Services

    --- Content Snippet for Item 1 (First 100 chars) ---
    ITEM 1. BUSINESS Our Company NVIDIA pioneered accelerated computing to help solve the most challengi...

    --- Content Snippet for {item_identifiers[-1]} (First 100 chars) ---
    ITEM 14. PRINCIPAL ACCOUNTANT FEES AND SERVICES Information regarding accounting fees and services r...
    """

    # This is a crucial sanity check: if the number of titles doesn't match the number of content blocks, something went wrong.
    assert len(section_titles) == len(sections_content), "Mismatch between titles and content sections"


    # Build a metadata rich document chunks.

    # This list will hold our new, metadata-rich document chunks
    doc_chunks_with_metadata = []

    # Initialize the text splitter with a defined chunk size and overlap
    # chunk_size=1000: Each chunk will be approximately 1000 characters long.
    # chunk_overlap=150: Each chunk will share 150 characters with the previous one to maintain some context.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    # Split the loaded document into smaller, manageable chunks

    # Loop through each section's content along with its title using enumerate
    for i, content in enumerate(sections_content):
        # Get the corresponding title for the current content block
        section_title = section_titles[i]
        # Use the same text splitter ONLY on the content of the current section
        section_chunks = text_splitter.split_text(content)
        
        # Now, loop through the smaller chunks created from this one section
        for chunk in section_chunks:
            # Generate a unique ID for this specific chunk
            chunk_id = str(uuid.uuid4())
            # Create a new LangChain Document object for the chunk
            doc_chunks_with_metadata.append(
                Document(
                    page_content=chunk,
                    # This is the most important part: we attach the metadata
                    metadata={
                        "section": section_title,      # The section this chunk belongs to
                        "source_doc": str(doc_path_clean),  # Where the document came from
                        "id": chunk_id                 # The unique ID for this chunk
                    }
                )
            )

    print(f"Created {len(doc_chunks_with_metadata)} chunks with section metadata.")

    # View the second metadata rich document chunk:
    if verbose:
        print(f"len(doc_chunks_with_metadata): {len(doc_chunks_with_metadata)}")
        print(f"\ndoc_chunks_with_metadata[1].page_content: {doc_chunks_with_metadata[1].page_content[:100].replace('\n', ' ') + "..."}")
        print(f"\ndoc_chunks_with_metadata[1].metadata['section']: {doc_chunks_with_metadata[1].metadata['section']}")
        print(f"\ndoc_chunks_with_metadata[1].metadata['source_doc']: {doc_chunks_with_metadata[1].metadata['source_doc']}")
        print(f"\ndoc_chunks_with_metadata[1].metadata['id']: {doc_chunks_with_metadata[1].metadata['id']}\n")
        """
        len(doc_chunks_with_metadata): 436

        doc_chunks_with_metadata[0].page_content: ITEM 1. BUSINESS Our Company NVIDIA pioneered accelerated computing to help solve the most challengi...

        doc_chunks_with_metadata[0].metadata['section']: Business

        doc_chunks_with_metadata[0].metadata['source_doc']: d:\\Documents\\computer\\Python\\venv\\llm\\nvda-20230129_clean.txt

        doc_chunks_with_metadata[0].metadata['id']: da6508cf-b316-4dd0-bd3b-87095c724883
        """

    """
    print(f"\nALL CHUNKS:")
    for chunk in doc_chunks_with_metadata:
        print(f"\n{chunk.page_content[:100].replace('\n', ' ') + "..."}")
        print(f"{chunk.metadata['section']}")
    """

    if verbose:
        # To prove it worked, let's find a chunk that we know should be in the 'Risk Factors' section and print it
        print("\n--- Sample Chunk with Metadata ---")
        sample_chunk = next(c for c in doc_chunks_with_metadata if "Risk Factors" in c.metadata.get("section", ""))
        print(sample_chunk)
        """
        --- Sample Chunk with Metadata ---
        page_content='ITEM 1A. RISK FACTORS
        In evaluating NVIDIA, the following risk factors should be considered in addition to the other information in this Annual Report on Form 10-K. Purchasing or owning NVIDIA common stock involves investment risks including, but not limited to, the risks described below. Any one of the following risks could harm our business, financial condition, results of operations or reputation, which could cause our stock price to decline, and you may lose all or a part of your investment. Additional risks, trends and uncertainties not presently known to us or that we currently believe are immaterial may also harm our business, financial condition, results of operations or reputation.
        Risk Factors Summary
        Risks Related to Our Industry and Markets
        •
        Failure to meet the evolving needs of our industry and markets may adversely impact our financial results.
        15
        Table of Contents
        •
        Competition in our current and target markets could cause us to lose market share and revenue.' metadata={'section': 'Risk Factors', 'source_doc': 'd:\\Documents\\computer\\Python\\venv\\llm\\nvda-20230129_clean.txt', 'id': 'e6cd101b-5730-481c-a9a7-d90e05c7c5a8'}
        """


    # -----------------------------------------------------------------------------------------------------------

    # The complex, multi-hop, multi-source query:
    complex_query_adv = "Based on NVIDIA's 2023 10-K filing, identify their key risks related to competition. Then, find recent news (post-filing, from 2024) about AMD's AI chip strategy and explain how this new strategy directly addresses or exacerbates one of NVIDIA's stated risks."

    retrieval_supervisor_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a retrieval strategy expert. Based on the user's query, you must decide the best retrieval strategy.
    You have three options:
    1. `vector_search`: Best for conceptual, semantic, or similarity-based queries.
    2. `keyword_search`: Best for queries with specific, exact terms, names, or codes (e.g., 'Item 1A', 'Hopper architecture').
    3. `hybrid_search`: A good default that combines both, but may be less precise than a targeted strategy."""),
        ("human", "User Query: {sub_question}") # The rewritten search query will be passed here.
    ])

    # Planner Agent

    # The system prompt that instructs the LLM how to behave as a planner
    planner_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert research planner. Your task is to create a clear, multi-step plan to answer a complex user query by retrieving information from multiple sources.
    You have two tools available:
    1. `search_10k`: Use this to search for information within NVIDIA's 2023 10-K financial filing. This is best for historical facts, financial data, and stated company policies or risks from that specific time period.
    2. `search_web`: Use this to search the public internet for recent news, competitor information, or any topic that is not specific to NVIDIA's 2023 10-K.
    Decompose the user's query into a series of simple, sequential sub-questions. For each step, decide which tool is more appropriate.
    For `search_10k` steps, also identify the most likely section of the 10-K (e.g., 'Item 1A. Risk Factors', 'Item 7. Management's Discussion and Analysis...').
    It is critical to use the exact section titles found in a 10-K filing where possible."""),
        ("human", "User Query: {question}") # The user's original, complex query
    ])


    # Initialize our powerful reasoning model, as defined in the config
    reasoning_llm = ChatOpenAI(model=config["reasoning_llm"], temperature=0)

    # Create the planner agent by piping the prompt to the LLM and instructing it to use our structured 'Plan' output
    planner_agent = planner_prompt | reasoning_llm.with_structured_output(Plan)
    print(f"\nTool-Aware Planner Agent created successfully.")

    if verbose:
        # Let's test the planner agent with our complex query to see its output
        print("\n--- Testing Planner Agent ---")
        test_plan = planner_agent.invoke({"question": complex_query_adv})

        # Use rich's pretty print for a clean, readable display of the Pydantic object
        rprint(test_plan)
        """
        --- Testing Planner Agent ---
        Plan(
        │   steps=[
        │   │   Step(
        │   │   │   sub_question="What are NVIDIA's key risks related to competition as stated in their 2023 10-K filing?",
        │   │   │   justification="Understanding NVIDIA's stated risks related to competition will provide a baseline to compare with AMD's recent strategies.",
        │   │   │   tool='search_10k',
        │   │   │   keywords=['competition', 'risks', 'competitive pressure'],
        │   │   │   document_section='Item 1A. Risk Factors'
        │   │   ),
        │   │   Step(
        │   │   │   sub_question="What is AMD's AI chip strategy as of 2024?",
        │   │   │   justification="Identifying AMD's current AI chip strategy will help in assessing how it might impact NVIDIA's competitive risks.",
        │   │   │   tool='search_web',
        │   │   │   keywords=['AMD', 'AI chip strategy', '2024'],
        │   │   │   document_section=None
        │   │   ),
        │   │   Step(
        │   │   │   sub_question="How does AMD's 2024 AI chip strategy address or exacerbate NVIDIA's competitive risks?",
        │   │   │   justification="This step will directly link AMD's strategy to NVIDIA's risks, providing a clear understanding of the competitive landscape.",
        │   │   │   tool='search_web',
        │   │   │   keywords=['AMD strategy impact on NVIDIA', 'NVIDIA competition', 'AI chips'],
        │   │   │   document_section=None
        │   │   )
        │   ]
        )
        """


    # Query Rewriter Agent

    # The prompt for our query rewriter, instructing it to act as a search expert
    query_rewriter_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a search query optimization expert. Your task is to rewrite a given sub-question into a highly effective search query for a vector database or web search engine, using keywords and context from the research plan.
    The rewritten query should be specific, use terminology likely to be found in the target source (a financial 10-K or news articles), and be structured to retrieve the most relevant text snippets."""),
        ("human", "Current sub-question: {sub_question}\n\nRelevant keywords from plan: {keywords}\n\nContext from past steps:\n{past_context}")
    ])

    # Create the agent by piping the prompt to our reasoning LLM and a string output parser
    query_rewriter_agent = query_rewriter_prompt | reasoning_llm | StrOutputParser()
    print("Query Rewriter Agent created successfully.")

    if verbose:
        # Let's test the rewriter agent. We'll pretend we've already completed the first two steps of our plan.
        print("\n--- Testing Query Rewriter Agent ---")

        # Let's imagine we are at a final synthesis step that needs context from the first two.
        test_sub_q = "How does AMD's 2024 AI chip strategy potentially exacerbate the competitive risks identified in NVIDIA's 10-K?"
        test_keywords = ['impact', 'threaten', 'competitive pressure', 'market share', 'technological change']

        # We create some mock "past context" to simulate what the agent would know at this point in a real run.
        test_past_context = "Step 1 Summary: NVIDIA's 10-K lists intense competition and rapid technological change as key risks. Step 2 Summary: AMD launched its MI300X AI accelerator in 2024 to directly compete with NVIDIA's H100."

        # Invoke the agent with our test data
        rewritten_q = query_rewriter_agent.invoke({
            "sub_question": test_sub_q,
            "keywords": test_keywords,
            "past_context": test_past_context
        })

        print(f"Original sub-question: {test_sub_q}")
        print(f"Rewritten Search Query: {rewritten_q}")
        """
        --- Testing Query Rewriter Agent ---
        Original sub-question: How does AMD's 2024 AI chip strategy potentially exacerbate the competitive risks identified in NVIDIA's 10-K?
        Rewritten Search Query: "AMD 2024 AI chip strategy impact on NVIDIA competitive risks 10-K, MI300X vs H100 market share threat, technological change pressure"
        Retrieval Supervisor Agent created.
        """


    # assemble the Retrieval Supervisor Agent

    # Create the agent by piping our prompt to the reasoning LLM and structuring its output with our Pydantic class
    retrieval_supervisor_agent = retrieval_supervisor_prompt | reasoning_llm.with_structured_output(RetrievalDecision)
    print("Retrieval Supervisor Agent created.")

    if verbose:
        # Let's test it with two different types of queries to see how it behaves
        print("\n--- Testing Retrieval Supervisor Agent ---")
        query1 = "revenue growth for the Compute & Networking segment in fiscal year 2023"
        decision1 = retrieval_supervisor_agent.invoke({"sub_question": query1})

        print(f"Query: '{query1}'")
        print(f"Decision: {decision1.strategy}, Justification: {decision1.justification}")
        """
        --- Testing Retrieval Supervisor Agent ---
        Query: 'revenue growth for the Compute & Networking segment in fiscal year 2023'
        Decision: keyword_search, Justification: The query is looking for specific information related to 'revenue growth', 'Compute & Networking segment', and 'fiscal year 2023'. These are precise terms that are likely to be found in financial reports or documents where exact matches are important. Therefore, a keyword search is the most appropriate strategy to retrieve accurate and relevant information.
        """

        query2 = "general sentiment about market competition and technological innovation"
        decision2 = retrieval_supervisor_agent.invoke({"sub_question": query2})
        print(f"\nQuery: '{query2}'")
        print(f"Decision: {decision2.strategy}, Justification: {decision2.justification}")
        """
        Query: 'general sentiment about market competition and technological innovation'
        Decision: vector_search, Justification: The query is conceptual and seeks an understanding of general sentiment, which involves interpreting nuanced and broad ideas about market competition and technological innovation. Vector search is best suited for capturing the semantic meaning and context of such queries.
        """


    # Create a new, advanced vector store using the metadata-enriched chunks we created previously.

    print(f"\nCreating advanced vector store with metadata...")

    # Initialize the embedding function using the model specified in our config
    #embedding_function = OpenAIEmbeddings(model=config['embedding_model'])      # Default batch size is typically 1000 and can cause rate limit errors.
    embedding_function = OpenAIEmbeddings(
            model=config['embedding_model'],
            #chunk_size=100  # <--- ADD THIS PARAMETER to limit documents per API call.  Lower number causees more independent API calls
        )

    # Create a new Chroma vector store, this time from the metadata-rich chunks
    advanced_vector_store = Chroma.from_documents(
        documents=doc_chunks_with_metadata,
        embedding=embedding_function
    )
    print(f"Advanced vector store created with {advanced_vector_store._collection.count()} embeddings.")

    # -----------------------------------------------------------------------------------------------------------
    # Create a BM25 index for keyword search

    # Pre-process the corpus by splitting each document’s content into a list of words (tokens).

    print("\nBuilding BM25 index for keyword search...")

    # Create a list where each element is a list of words from a document
    tokenized_corpus = [doc.page_content.split(" ") for doc in doc_chunks_with_metadata]

    # Create a list of all unique document IDs
    doc_ids = [doc.metadata["id"] for doc in doc_chunks_with_metadata]

    # Create a mapping from a document's ID back to the full Document object for easy lookup
    doc_map = {doc.metadata["id"]: doc for doc in doc_chunks_with_metadata}

    # Initialize the BM25Okapi index with our tokenized corpus
    bm25 = BM25Okapi(tokenized_corpus)

    # The tokenized_corpus is what the algorithm will search over, and the doc_map will allow us to quickly retrieve the full Document object after the search is complete.

    # Strategy 1: Pure Vector Search with Metadata Filtering
    def vector_search_only(query: str, section_filter: str = None, k: int = 10):
        # This dictionary defines the metadata filter. ChromaDB will only search documents that match this.
        filter_dict = {"section": section_filter} if section_filter and "Unknown" not in section_filter else None
        # Perform the similarity search with the optional filter
        return advanced_vector_store.similarity_search(query, k=k, filter=filter_dict)


    # Strategy 2: Pure Keyword Search (BM25)
    def bm25_search_only(query: str, k: int = 10):
        # Tokenize the incoming query
        tokenized_query = query.split(" ")
        # Get the BM25 scores for the query against all documents in the corpus
        bm25_scores = bm25.get_scores(tokenized_query)
        # Get the indices of the top k documents
        top_k_indices = np.argsort(bm25_scores)[::-1][:k]
        # Use our doc_map to return the full Document objects for the top results
        return [doc_map[doc_ids[i]] for i in top_k_indices]

    # Strategy 3: Hybrid Search with Reciprocal Rank Fusion (RRF)
    def hybrid_search(query: str, section_filter: str = None, k: int = 10):
        # 1. Perform a keyword search
        bm25_docs = bm25_search_only(query, k=k)
        # 2. Perform a semantic search with the metadata filter
        semantic_docs = vector_search_only(query, section_filter=section_filter, k=k)
        # 3. Combine and re-rank the results using Reciprocal Rank Fusion (RRF)
        # Get a unique set of all documents found by either search method
        all_docs = {doc.metadata["id"]: doc for doc in bm25_docs + semantic_docs}.values()
        # Create lists of just the document IDs from each search result
        ranked_lists = [[doc.metadata["id"] for doc in bm25_docs], [doc.metadata["id"] for doc in semantic_docs]]
        
        # Initialize a dictionary to store the RRF scores for each document
        rrf_scores = {}
        # Loop through each ranked list (BM25 and Semantic)
        for doc_list in ranked_lists:
            # Loop through each document ID in the list with its rank (i)
            for i, doc_id in enumerate(doc_list):
                if doc_id not in rrf_scores:
                    rrf_scores[doc_id] = 0
                # The RRF formula: add 1 / (rank + k) to the score. We use k=61 as a standard default.
                rrf_scores[doc_id] += 1 / (i + 61) 
        # Sort the document IDs based on their final RRF scores in descending order
        sorted_doc_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        # Return the top k Document objects based on the fused ranking
        final_docs = [doc_map[doc_id] for doc_id in sorted_doc_ids[:k]]
        return final_docs


    print("\nAll retrieval strategy functions ready.")

    # *** bm25_search_only() doesn't retrieve the exact item ***

    if verbose:
        # Test Keyword Search to see if it can precisely find a specific section
        print("\n--- Testing Keyword Search ---")
        test_query = "Item 1A. Risk Factors"
        #test_query = "Risk Factors"
        test_results = bm25_search_only(test_query)
        print(f"Query: {test_query}")
        print(f"Found {len(test_results)} documents. Top result section: {test_results[0].metadata['section']}")
        
        print(f"\nAll 10 results:")
        for test_result in test_results:
            print(f"\n{test_result.metadata['section']}")
            print(f"{test_result.page_content[:100].replace('\n', ' ') + "..."}")
        """
        --- Testing Keyword Search ---
        Query: Item 1A. Risk Factors
        Found 10 documents. Top result section: Business

        All 10 results:

        Business
        climate change, cryptocurrency, and consumer laws, could increase our costs, impact our competitive ...

        Management’s Discussion and Analysis of Financial Condition and Results of Operations
        ITEM 7. MANAGEMENT’S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS The fo...

        Business
        Our worldwide business activities are subject to various laws, rules, and regulations of the United ...

        Business
        The following section and the Human Capital Management Section below provide an overview of our prin...

        Risk Factors
        ITEM 1A. RISK FACTORS In evaluating NVIDIA, the following risk factors should be considered in addit...

        Legal Proceedings
        ITEM 3. LEGAL PROCEEDINGS Please see Note 13 of the Notes to the Consolidated Financial Statements i...

        Management’s Discussion and Analysis of Financial Condition and Results of Operations
        Due in greater than ten years 3,500 Unamortized debt discount and issuance costs (47) Net carrying a...

        Quantitative and Qualitative Disclosures About Market Risk
        If an adverse 10% foreign exchange rate change was applied to our balance sheet hedging contracts, i...

        Management’s Discussion and Analysis of Financial Condition and Results of Operations
        License and Development Arrangements Our license and development arrangements with customers typical...

        Management’s Discussion and Analysis of Financial Condition and Results of Operations
        Results of Operations A discussion regarding our financial condition and results of operations for f...
        """


    # Reranker

    # We need a way to inspect those 10 candidate documents from the bm25_search_only() results and pick out the absolute best ones. This is where a Reranker comes in.
    # A cross-encoder takes the query and a single document together as a pair and performs a much deeper, more nuanced comparison. It’s slower, but far more accurate.

    print(f"\nInitializing CrossEncoder reranker...")

    # Initialize the CrossEncoder model using the name from our central config dictionary.
    # The library will automatically download the model from the Hugging Face Hub if it's not cached.
    # Loading the pre-trained reranking model into memory only needs to be done once.
    reranker = CrossEncoder(config["reranker_model"])

    # Test reranker
    # rerank_documents_function(reranker, query: str, documents: List[Document])
    # ??? reranked_docs = rerank_documents_function(reranker, query, doc_chunks_with_metadata)


    # Distiller Agent
    # Contextual Distillation. Take the top 3 highly relevant document chunks and distill them into a single, clean, and concise paragraph. 

    # The prompt for our distiller agent, instructing it to synthesize and be concise
    distiller_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant. Your task is to synthesize the following retrieved document snippets into a single, concise paragraph.
    The goal is to provide a clear and coherent context that directly answers the question: '{question}'.
    Focus on removing redundant information and organizing the content logically. Answer only with the synthesized context."""),
        ("human", "Retrieved Documents:\n{context}") # The content of our top 3 reranked documents will be passed here
    ])

    # Create the agent by piping our prompt to the reasoning LLM and a string output parser
    distiller_agent = distiller_prompt | reasoning_llm | StrOutputParser()
    print("Contextual Distiller Agent created.")

    # Web Search Tool

    # Initialize the Tavily search tool.
    # k=3: This parameter instructs the tool to return the top 3 most relevant search results for a given query.
    #web_search_tool = TavilySearchResults(k=3)  # OBSOLETE
    web_search_tool = TavilySearch(k=3)

    if verbose:
        # Test the web search function with a query about AMD's 2024 strategy
        print("\n--- Testing Web Search Tool ---")
        test_query_web = "AMD AI chip strategy 2024"
        test_results_web = web_search_function(web_search_tool, test_query_web)
        print(f"Found {len(test_results_web)} results for query: '{test_query_web}'")
        # Print a snippet from the first result to see what we got back
        if test_results_web:
            print(f"Top result snippet: {test_results_web[0].page_content[:250]}...")


    # -----------------------------------------------------------------------------------------------------------
    # Self-Critique and Control Flow Policy
    #
    # Give the agent the ability to reflect on its findings and decide when its research is complete using two agents:
    #   The Reflection Agent: This agent will take the distilled context from a completed step and create a concise, one-sentence summary. This summary is then added to our agent’s “research history.”
    #   The Policy Agent: This is the master strategist. After reflection, it will examine the entire research history in relation to the original plan and make a crucial decision: CONTINUE_PLAN or FINISH.

    # Reflection Agent
    # The prompt for our reflection agent, instructing it to be concise and factual
    reflection_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a research assistant. Based on the retrieved context for the current sub-question, write a concise, one-sentence summary of the key findings.
    This summary will be added to our research history. Be factual and to the point."""),
        ("human", "Current sub-question: {sub_question}\n\nDistilled context:\n{context}")
    ])

    # Create the agent by piping our prompt to the reasoning LLM and a string output parser
    reflection_agent = reflection_prompt | reasoning_llm | StrOutputParser()
    print(f"Reflection Agent created.")

    # Decision Agent

    class Decision(BaseModel):
        # The decision must be one of these two actions.
        next_action: Literal["CONTINUE_PLAN", "FINISH"]
        # The agent must justify its decision.
        justification: str

    # The prompt for our policy agent, instructing it to act as a master strategist
    policy_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a master strategist. Your role is to analyze the research progress and decide the next action.
    You have the original question, the initial plan, and a log of completed steps with their summaries.
    - If the collected information in the Research History is sufficient to comprehensively answer the Original Question, decide to FINISH.
    - Otherwise, if the plan is not yet complete, decide to CONTINUE_PLAN."""),
        ("human", "Original Question: {question}\n\nInitial Plan:\n{plan}\n\nResearch History (Completed Steps):\n{history}")
    ])

    # Create the agent by piping our prompt to the reasoning LLM and structuring its output with our Decision class
    policy_agent = policy_prompt | reasoning_llm.with_structured_output(Decision)
    print(f"Policy Agent created.")

    # ******
    if verbose:
        # Now, let's test the policy agent with three different states of our research process
        print("\n--- Testing Policy Agent (Incomplete State) ---")

        #plan_str = json.dumps([s.dict() for s in test_plan.steps])  # OBSOLETE
        #plan_str = json.dumps([s.model_dump() for s in test_plan.steps])
        # REVISION: Convert the Pydantic Plan object test_plan.steps to a JSON string for the prompt
        plan_str = json.dumps([s.model_dump() for s in test_plan.steps], indent=4)

        # First, a state where only Step 1 is complete.
        incomplete_history = "Step 1 Summary: NVIDIA's 10-K states that the semiconductor industry is intensely competitive and subject to rapid technological change."
        decision1 = policy_agent.invoke({"question": complex_query_adv, "plan": plan_str, "history": incomplete_history})
        print(f"Decision: {decision1.next_action}, Justification: {decision1.justification}")
        """
        --- Testing Policy Agent (Incomplete State) ---
        Decision: CONTINUE_PLAN, Justification: The research so far has only identified the general competitive nature of the semiconductor industry as a risk for NVIDIA. However, it lacks specific details on how AMD's strategies might impact NVIDIA. The next step in the plan is to gather information on AMD's AI chip strategy as of 2024, which is crucial to understanding how it might address or exacerbate NVIDIA's competitive risks. Without this information, we cannot comprehensively answer the original question.
        """

        # Second, a state where both Step 1 and Step 2 are complete.
        print("\n--- Testing Policy Agent (Complete State) ---")
        complete_history = incomplete_history + "\nStep 2 Summary: In 2024, AMD launched its MI300X accelerator to directly compete with NVIDIA in the AI chip market, gaining adoption from major cloud providers."
        decision2 = policy_agent.invoke({"question": complex_query_adv, "plan": plan_str, "history": complete_history})
        print(f"Decision: {decision2.next_action}, Justification: {decision2.justification}")
        """
        --- Testing Policy Agent (Complete State) ---
        Decision: CONTINUE_PLAN, Justification: The research has identified NVIDIA's key competitive risk as the intense competition and rapid technological change in the semiconductor industry. Additionally, AMD's 2024 AI chip strategy involves launching the MI300X accelerator, which is gaining traction among major cloud providers. However, the analysis of how AMD's strategy specifically addresses or exacerbates NVIDIA's competitive risks has not yet been completed. The next step is crucial to directly connect AMD's strategy to NVIDIA's risks, providing a comprehensive understanding of the competitive dynamics between the two companies. Therefore, it is necessary to continue with the plan to complete this analysis.
        """

        # Third, a state where Step 1, Step 2, and Step 3 are complete.
        print("\n--- Testing Policy Agent (Finished) ---")
        final_history = incomplete_history + complete_history + "\nStep 3 Summary: AMD's AI chip strategy is to develop and release new AI chip technology and to achive adoption of it by major cloud providers."
        decision2 = policy_agent.invoke({"question": complex_query_adv, "plan": plan_str, "history": final_history})
        print(f"Decision: {decision2.next_action}, Justification: {decision2.justification}")
        """
        --- Testing Policy Agent (Finished) ---
        Decision: FINISH, Justification: The research has gathered sufficient information to comprehensively answer the original question. NVIDIA's 2023 10-K filing highlights the competitive risks in the semiconductor industry, particularly the rapid technological changes and intense competition. AMD's 2024 AI chip strategy, specifically the launch of the MI300X accelerator, directly addresses these risks by introducing a competitive product aimed at gaining market share in the AI chip sector. This strategy exacerbates NVIDIA's competitive risks by increasing the level of competition and technological advancement in the market, as AMD's product is being adopted by major cloud providers, which are key customers in this industry.
        """


    # Graph Nodes
    # A node is a Python function that does one specific job. 
    # It takes the agent’s current memory (RAGState) as input, performs its task, and then returns a dictionary with any updates to that memory.
    # Create a node for every major step our agent needs to take.

    # A helper function to format the research history for prompts
    def get_past_context_str(past_steps: List[PastStep]) -> str:
        # This takes the list of PastStep dictionaries and joins them into a single string.
        # Each step is clearly labeled for the LLM to understand the context.
        return "\\n\\n".join([f"Step {s['step_index']}: {s['sub_question']}\\nSummary: {s['summary']}" for s in past_steps])

    # Initialize the rich console for better output formatting (used by plan_node, retrieval_node, web_search_node)
    console = Console()

    # Node 1: The Planner
    '''
    def plan_node(state: RAGState) -> Dict:
        console.print(f"\n--- 🧠: Generating Plan ---")
        # We call the planner_agent we created earlier, passing in the user's original question.
        plan = planner_agent.invoke({"question": state["original_question"]})
        rprint(plan)
        # We return a dictionary with the updates for our RAGState.
        # LangGraph will automatically merge this into the main state.
        return {"plan": plan, "current_step_index": 0, "past_steps": []}
    '''
    # Node 1: The Planner (Corrected for Robust Indexing)
    def plan_node(state: RAGState) -> Dict:
        console.print(f"\n--- 🧠: Generating Plan ---")
        
        # 1. Determine the correct index based on completed steps
        completed_steps_count = len(state.get("past_steps", []))
        
        # 2. If a plan already exists, we are continuing execution (post Step 1).
        if state.get("plan"):
            # The next step index should always be equal to the count of steps completed.
            new_index = completed_steps_count
            
            console.print(f" [FIXED LOOP/INDEX]: Plan exists. Completed steps: {completed_steps_count}. Setting next step index to {new_index}.")
            
            # This enforces the correct index (0->1, 1->2) regardless of errors elsewhere.
            return {"current_step_index": new_index}

        # 3. Original Initialization Logic (runs only on the first pass)
        plan = planner_agent.invoke({"question": state["original_question"]})
        rprint(plan)
        
        # Initial state setup:
        return {"plan": plan, "current_step_index": 0, "past_steps": []}


    # Node 2a: Retrieval from the 10-K document
    def retrieval_node(state: RAGState) -> Dict:
        # First, get the details for the current step in the plan.
        current_step_index = state["current_step_index"]
        current_step = state["plan"].steps[current_step_index]
        console.print(f"--- 🔍: Retrieving from 10-K (Step {current_step_index + 1}: {current_step.sub_question}) ---")
        
        # Use our query rewriter to optimize the sub-question for search.
        past_context = get_past_context_str(state['past_steps'])
        rewritten_query = query_rewriter_agent.invoke({
            "sub_question": current_step.sub_question,
            "keywords": current_step.keywords,
            "past_context": past_context
        })
        console.print(f"  Rewritten Query: {rewritten_query}")
        
        # Get the supervisor's decision on which retrieval strategy is best.
        retrieval_decision = retrieval_supervisor_agent.invoke({"sub_question": rewritten_query})
        console.print(f"  Supervisor Decision: Use `{retrieval_decision.strategy}`. Justification: {retrieval_decision.justification}")

        # Based on the decision, execute the correct retrieval function.
        if retrieval_decision.strategy == 'vector_search':
            retrieved_docs = vector_search_only(rewritten_query, section_filter=current_step.document_section, k=config['top_k_retrieval'])
        elif retrieval_decision.strategy == 'keyword_search':
            retrieved_docs = bm25_search_only(rewritten_query, k=config['top_k_retrieval'])
        else: # hybrid_search
            retrieved_docs = hybrid_search(rewritten_query, section_filter=current_step.document_section, k=config['top_k_retrieval'])
        
        # Return the retrieved documents to be added to the state.
        return {"retrieved_docs": retrieved_docs}


    # Node 2b: Retrieval from the Web
    def web_search_node(state: RAGState) -> Dict:
        # Get the details for the current step.
        current_step_index = state["current_step_index"]
        current_step = state["plan"].steps[current_step_index]
        console.print(f"--- 🌐: Searching Web (Step {current_step_index + 1}: {current_step.sub_question}) ---")
        
        # Rewrite the sub-question for a web search engine.
        past_context = get_past_context_str(state['past_steps'])
        rewritten_query = query_rewriter_agent.invoke({
            "sub_question": current_step.sub_question,
            "keywords": current_step.keywords,
            "past_context": past_context
        })
        console.print(f"  Rewritten Query: {rewritten_query}")
        # Call our web search function.
        retrieved_docs = web_search_function(web_search_tool, rewritten_query)
        # Return the results.
        return {"retrieved_docs": retrieved_docs}


    # Node 3: The Reranker
    def rerank_node(state: RAGState) -> Dict:
        console.print("--- 🎯: Reranking Documents ---")
        # Get the current step's details.
        current_step_index = state["current_step_index"]
        current_step = state["plan"].steps[current_step_index]
        # Call our reranking function on the documents we just retrieved.
        reranked_docs = rerank_documents_function(reranker, current_step.sub_question, state["retrieved_docs"])
        console.print(f"  Reranked to top {len(reranked_docs)} documents.")
        # Update the state with the high-precision documents.
        return {"reranked_docs": reranked_docs}


    # Node 4: The Compressor / Distiller
    def compression_node(state: RAGState) -> Dict:
        console.print("--- ✂️: Distilling Context ---")
        # Get the current step's details.
        current_step_index = state["current_step_index"]
        current_step = state["plan"].steps[current_step_index]
        # Format the top 3 documents into a single string.
        context = format_docs(state["reranked_docs"])
        # Call our distiller agent to synthesize them into one paragraph.
        synthesized_context = distiller_agent.invoke({"question": current_step.sub_question, "context": context})
        console.print(f"  Distilled Context Snippet: {synthesized_context[:200]}...")
        # Update the state with the final, clean context.
        return {"synthesized_context": synthesized_context}


    # Node 5: The Reflection / Update Step
    def reflection_node(state: RAGState) -> Dict:
        console.print("--- : Reflecting on Findings ---")
        # Get the current step's details.
        current_step_index = state["current_step_index"]
        current_step = state["plan"].steps[current_step_index]
        # Call our reflection agent to summarize the findings.
        summary = reflection_agent.invoke({"sub_question": current_step.sub_question, "context": state['synthesized_context']})
        console.print(f"  Summary: {summary}")
        
        # Create a new PastStep dictionary with all the results from this step.
        new_past_step = {
            "step_index": current_step_index + 1,
            "sub_question": current_step.sub_question,
            "retrieved_docs": state['reranked_docs'], # We save the reranked docs for final citation
            "summary": summary
        }
        # Append the new step to our history and increment the step index to move to the next step.
        return {"past_steps": state["past_steps"] + [new_past_step], "current_step_index": current_step_index + 1}


    # Node 6: The Final Answer Generator
    def final_answer_node(state: RAGState) -> Dict:
        console.print("--- ✅: Generating Final Answer with Citations ---")
        # First, we need to gather all the evidence we've collected from ALL past steps.
        final_context = ""
        for i, step in enumerate(state['past_steps']):
            final_context += f"\\n--- Findings from Research Step {i+1} ---\\n"
            # We include the source metadata (section or URL) for each document to enable citations.
            for doc in step['retrieved_docs']:
                source = doc.metadata.get('section') or doc.metadata.get('source')
                final_context += f"Source: {source}\\nContent: {doc.page_content}\\n\\n"
        
        # We create a new prompt specifically for generating the final, citable answer.
        final_answer_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert financial analyst. Synthesize the research findings from internal documents and web searches into a comprehensive, multi-paragraph answer for the user's original question.
            Your answer must be grounded in the provided context. At the end of any sentence that relies on specific information, you MUST add a citation. For 10-K documents, use [Source: <section title>]. For web results, use [Source: <URL>]."""),
            ("human", "Original Question: {question}\n\nResearch History and Context:\n{context}")
        ])
        
        # We create a temporary agent for this final task and invoke it.
        final_answer_agent = final_answer_prompt | reasoning_llm | StrOutputParser()
        final_answer = final_answer_agent.invoke({"question": state['original_question'], "context": final_context})
        # Update the state with the final answer.
        return {"final_answer": final_answer}


    # -----------------------------------------------------------------------------------------------------------
    # Defining the Conditional Edges
    #
    # A conditional edge is a function that looks at the agent’s current memory (RAGState) and makes a decision, routing the workflow down different paths based on the situation.
    # Two key decision-making functions for the agent:
    #   A Tool Router (route_by_tool): After the plan is made, this function will look at the current step of the plan and decide whether to send the workflow to the retrieve_10k node or the retrieve_web node.
    #   The Main Control Loop (should_continue_node): This is the most important one. After each research step is completed and reflected upon, this function will call our policy_agent to decide whether to continue to the next step in the plan or to finish the research and generate the final answer.

    # Conditional Edge 1: The Tool Router
    def route_by_tool(state: RAGState) -> str:
        # Get the index of the current step we are on.
        current_step_index = state["current_step_index"]
        # Get the full details of the current step from the plan.
        current_step = state["plan"].steps[current_step_index]
        # Return the name of the tool specified for this step.
        # LangGraph will use this string to decide which node to go to next.
        return current_step.tool

    # Conditional Edge 2: The Main Control Loop
    def should_continue_node(state: RAGState) -> str:
        console.print("--- 🚦: Evaluating Policy ---")
        
        # Get the index of the step we are about to start.
        current_step_index = state["current_step_index"]
        
        # First, check our basic stopping conditions.
        # Condition 1: Have we completed all the steps in the plan?
        if current_step_index >= len(state["plan"].steps):
            console.print("  -> Plan complete. Finishing.")
            return "finish"
        
        # Condition 2: Have we exceeded our safety limit for the number of iterations?
        if current_step_index >= config["max_reasoning_iterations"]:
            console.print("  -> Max iterations reached. Finishing.")
            return "finish"

        # A special case: If the last retrieval step failed to find any documents,
        # there's no point in reflecting. It's better to just move on to the next step.
        if state.get("reranked_docs") is not None and not state["reranked_docs"]:
            console.print("  -> Retrieval failed for the last step. Continuing with next step in plan.")
            return "continue"

        # If none of the basic conditions are met, it's time to ask our Policy Agent.
        # We format the history and plan into strings for the prompt.
        history = get_past_context_str(state['past_steps'])

        #plan_str = json.dumps([s.dict() for s in state['plan'].steps])      # OBSOLETE
        #plan_str = json.dumps([s.model_dump() for s in test_plan.steps])
        # REVISION: Convert the Pydantic Plan object (state["plan"]) to a JSON string for the prompt
        plan_str = json.dumps([s.model_dump() for s in state["plan"].steps], indent=4)

        # Invoke the policy agent to get its strategic decision.
        decision = policy_agent.invoke({"question": state["original_question"], "plan": plan_str, "history": history})
        console.print(f"  -> Decision: {decision.next_action} | Justification: {decision.justification}")
        
        # Based on the agent's decision, return the appropriate signal.
        if decision.next_action == "FINISH":
            return "finish"
        else: # CONTINUE_PLAN
            return "continue"



    # Instantiate the graph, telling it to use our RAGState TypedDict as its state schema.
    #graph = StateGraph(RAGState)
    graph = StateGraph(RAGState, recursion_limit=config['graph_recursion_limit'])

    # Add all of our Python functions as nodes in the graph
    graph.add_node("plan", plan_node)                     # The node that creates the initial plan
    graph.add_node("retrieve_10k", retrieval_node)        # The node for internal document retrieval
    graph.add_node("retrieve_web", web_search_node)       # The node for external web search
    graph.add_node("rerank", rerank_node)                 # The node that performs precision reranking
    graph.add_node("compress", compression_node)          # The node that distills the context
    graph.add_node("reflect", reflection_node)            # The node that summarizes findings and updates history
    graph.add_node("generate_final_answer", final_answer_node) # The node that synthesizes the final answer

    # The entry point of our graph is the "plan" node. Every run starts here.
    graph.set_entry_point("plan")

    # After the "plan" node, we use our first conditional edge to decide which tool to use.
    graph.add_conditional_edges(
        "plan",           # The source node
        route_by_tool,    # The function that makes the decision
        {                 # A dictionary mapping the function's output string to the destination node
            "search_10k": "retrieve_10k",
            "search_web": "retrieve_web",
        },
    )

    # After retrieving from either the 10-K or the web, the flow is linear for a bit.
    graph.add_edge("retrieve_10k", "rerank") # After internal retrieval, always go to rerank.
    graph.add_edge("retrieve_web", "rerank") # After web retrieval, also always go to rerank.
    graph.add_edge("rerank", "compress")      # After reranking, always go to compress.
    graph.add_edge("compress", "reflect")     # After compressing, always go to reflect.

    # After the "reflect" node, we hit our main conditional edge, which controls the reasoning loop.
    graph.add_conditional_edges(
        "reflect",        # The source node
        should_continue_node, # The function that calls our Policy Agent
        {                 # A dictionary mapping the decision to the next step
            "continue": "plan", # If the decision is "continue", we loop back to the "plan" node to route the next step.
            "finish": "generate_final_answer", # If the decision is "finish", we proceed to generate the final answer.
        },
    )

    # The "generate_final_answer" node is the last step before the end.
    graph.add_edge("generate_final_answer", END) # After generating the answer, the graph concludes.
    print(f"\nStateGraph constructed successfully.")

    # The .compile() method takes our graph definition and creates a runnable object.
    # Note that the LangGraph recursion_limit has a default value of 25.
    deep_thinking_rag_graph = graph.compile()
    print("Graph compiled successfully.")


    # The visualization of the architecture doesn't work in VS Code
    """
    # Now, let's visualize the architecture we've built.
    try:
        #from IPython.display import Image, display
        # We can get a PNG image of the graph's structure.
        png_image_bytes = deep_thinking_rag_graph.get_graph().draw_png()
        
        # Use BytesIO to create an in-memory file-like object from the bytes
        image_buffer = io.BytesIO(png_image_bytes)

        # Open the image buffer with PIL (Pillow)
        pil_image = Image.open(image_buffer)

        #Display the image using PIL's show method (opens an external window)
        #pil_image.show() 
        
        # Alternatively, save it to a file on disk:
        pil_image.save("rag_graph_output.png")


    except Exception as e:
        # This can fail if pygraphviz and its system dependencies are not installed.
        print(f"Graph visualization failed: {e}. Please ensure pygraphviz is installed.")
    """


    # This will hold the final state of the graph after the run is complete.
    final_state = None
    # The initial input for our graph, containing the original user query.
    graph_input = {"original_question": complex_query_adv}

    # 
    # langgraph.errors.GraphRecursionError: Recursion limit of 25 reached without hitting a stop condition. You can increase the limit by setting the `recursion_limit` config key.
    # For troubleshooting, visit: https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT

    print(f"\n--- Invoking Deep Thinking RAG Graph ---")
    print(f"Query:  {complex_query_adv}")

    # We use .stream() to watch the agent's process in real-time.
    # "values" mode means we get the full RAGState object after each step.
    for chunk in deep_thinking_rag_graph.stream(graph_input, stream_mode="values"):
        # The final chunk in the stream will be the terminal state of the graph.
        final_state = chunk
    print("\n--- Graph Stream Finished ---")


    console.print(f"\n--- DEEP THINKING RAG FINAL ANSWER ---")
    console.print(Markdown(final_state['final_answer']))


if __name__ == '__main__':
    pass


    # -----------------------------------------------------------------------------------------------------------
    # The shallow_rag_pipeline() will fail because it implements a linear, one-shot process for solving a cyclical, multi-step problem.
    #shallow_rag_pipeline()
    """
    --- BASELINE RAG FAILED OUTPUT ---
    Based on NVIDIA's 2023 10-K filing, the key risks related to competition include:

    1 Failure to Meet Evolving Needs: NVIDIA faces the risk of not being able to meet the changing demands of the industry and markets, which could adversely impact their financial      
    results.
    2 Intensifying Competition: The company anticipates an increasingly competitive environment, particularly from companies that provide GPUs, CPUs, DPUs, and other accelerated
    computing products. Competitors may have greater resources, allowing them to adapt more quickly to customer or technological changes.
    3 Competitors with Greater Resources: Some competitors may possess superior marketing, financial, distribution, and manufacturing capabilities, which could put NVIDIA at a
    disadvantage.

    Regarding AMD's AI chip strategy, recent news from 2024 indicates that AMD has made significant advancements in its AI chip offerings, focusing on developing high-performance GPUs    
    specifically designed for AI workloads. This strategy includes enhancing their architecture to better compete with NVIDIA's leading position in the AI space.

    This new strategy directly addresses NVIDIA's stated risk of competition by intensifying the competitive landscape. AMD's advancements in AI chips could potentially capture market    
    share from NVIDIA, particularly if AMD's products are perceived as offering better performance or value. This could exacerbate NVIDIA's risk of failing to meet the evolving needs of  
    the market, as customers may opt for AMD's solutions if they align more closely with their requirements or if AMD can leverage its resources to innovate more rapidly.
    """

    # -----------------------------------------------------------------------------------------------------------

    # WARNING:  Make sure to run planner_agent() with verbose=True once to be sure that all of the tools work.  If a tool fails, it will cause issues with the graph flow. 
    planner_agent(verbose=False)
    """
    --- Invoking Deep Thinking RAG Graph ---
    Query:  Based on NVIDIA's 2023 10-K filing, identify their key risks related to competition. Then, find recent news (post-filing, from 2024) about AMD's AI chip strategy and explain how this new strategy directly addresses or exacerbates one of NVIDIA's stated risks.

    --- 🧠: Generating Plan ---
    Plan(
    │   steps=[
    │   │   Step(
    │   │   │   sub_question="What are NVIDIA's key risks related to competition as stated in their 2023 10-K filing?",
    │   │   │   justification="Understanding NVIDIA's stated risks related to competition will provide a baseline to compare against AMD's recent strategies.",
    │   │   │   tool='search_10k',
    │   │   │   keywords=['competition risks', 'competitive landscape', 'market competition'],
    │   │   │   document_section='Item 1A. Risk Factors'
    │   │   ),
    │   │   Step(
    │   │   │   sub_question="What is AMD's AI chip strategy as of 2024?",
    │   │   │   justification="Identifying AMD's current AI chip strategy will help in analyzing how it might impact NVIDIA's competitive risks.",
    │   │   │   tool='search_web',
    │   │   │   keywords=['AMD AI chip strategy 2024', 'AMD AI products 2024', 'AMD competition NVIDIA 2024'],
    │   │   │   document_section=None
    │   │   ),
    │   │   Step(
    │   │   │   sub_question="How does AMD's 2024 AI chip strategy address or exacerbate one of NVIDIA's stated competition risks?",
    │   │   │   justification="This step will directly connect AMD's strategy to NVIDIA's risks, providing a clear analysis of the competitive dynamics.",
    │   │   │   tool='search_web',
    │   │   │   keywords=['AMD AI strategy impact on NVIDIA', 'NVIDIA competition risk AMD 2024'],
    │   │   │   document_section=None
    │   │   )
    │   ]
    )
    --- 🔍: Retrieving from 10-K (Step 1: What are NVIDIA's key risks related to competition as stated in their 2023 10-K filing?) ---
    Rewritten Query: "NVIDIA 2023 10-K competition risks competitive landscape market competition"
    Supervisor Decision: Use `keyword_search`. Justification: The query includes specific terms such as 'NVIDIA', '2023 10-K', and 'competition risks', which are likely to be found in exact form within  
    financial documents or reports. Keyword search is ideal for retrieving documents that contain these specific terms, especially when looking for detailed information in a structured document like a 10-K
    filing.
    --- 🎯: Reranking Documents ---
    Reranked to top 3 documents.
    --- ✂️: Distilling Context ---
    Distilled Context Snippet: NVIDIA's 2023 10-K filing outlines several key risks related to competition. The company faces intense competition in its current and target markets, which could lead to a 
    loss of market share and rev...
    --- : Reflecting on Findings ---
    Summary: NVIDIA's 2023 10-K filing identifies key competitive risks including intense market competition, potential loss of market share and revenue, competitors with cost or functionality 
    advantages, and challenges from new entrants, industry consolidations, and evolving standards.
    --- 🚦: Evaluating Policy ---
    -> Decision: CONTINUE_PLAN | Justification: The research has only completed the first step, which identified NVIDIA's key competitive risks from their 2023 10-K filing. To fully address the original 
    question, we need to gather information on AMD's AI chip strategy as of 2024. This will allow us to analyze how AMD's strategy might impact NVIDIA's competitive risks. Therefore, the next logical step 
    is to continue with the plan and gather information on AMD's 2024 AI chip strategy.

    --- 🧠: Generating Plan ---
    [FIXED LOOP/INDEX]: Plan exists. Completed steps: 1. Setting next step index to 1.
    --- 🌐: Searching Web (Step 2: What is AMD's AI chip strategy as of 2024?) ---
    Rewritten Query: "AMD AI chip strategy 2024 competition NVIDIA AI products"
    --- 🎯: Reranking Documents ---
    Reranked to top 3 documents.
    --- ✂️: Distilling Context ---
    Distilled Context Snippet: As of 2024, AMD's AI chip strategy focuses on enhancing the performance and integration of AI capabilities in their processors. AMD has introduced the AI 300 series 
    processors, which are gaining tract...
    --- : Reflecting on Findings ---
    Summary: As of 2024, AMD's AI chip strategy involves enhancing AI capabilities in their processors, particularly through the AI 300 series, to compete with Intel by offering high performance and 
    value in gaming and business applications, leveraging integrated graphics comparable to discrete GPUs.
    --- 🚦: Evaluating Policy ---
    -> Decision: CONTINUE_PLAN | Justification: The research so far has identified NVIDIA's key competitive risks and AMD's AI chip strategy for 2024. However, the analysis of how AMD's strategy directly
    impacts NVIDIA's stated risks has not yet been completed. The next step in the plan is crucial to connect AMD's strategy to NVIDIA's competitive risks, providing a comprehensive answer to the original 
    question. Therefore, it is necessary to continue with the plan to complete this analysis.

    --- 🧠: Generating Plan ---
    [FIXED LOOP/INDEX]: Plan exists. Completed steps: 2. Setting next step index to 2.
    --- 🌐: Searching Web (Step 3: How does AMD's 2024 AI chip strategy address or exacerbate one of NVIDIA's stated competition risks?) ---
    Rewritten Query: "AMD 2024 AI chip strategy impact on NVIDIA competition risks from 2023 10-K"
    --- 🎯: Reranking Documents ---
    Reranked to top 3 documents.
    --- ✂️: Distilling Context ---
    Distilled Context Snippet: AMD's 2024 AI chip strategy directly addresses one of NVIDIA's competition risks by positioning itself as a formidable alternative in the AI chip market. With a $5 billion 
    investment in AI chip resear...
    --- : Reflecting on Findings ---
    Summary: AMD's 2024 AI chip strategy addresses NVIDIA's competition risks by investing $5 billion in R&D, targeting specific customer segments, and launching the Instinct MI325X chip, which 
    outperforms NVIDIA's H200 chip, thereby intensifying competition and challenging NVIDIA's market dominance.
    --- 🚦: Evaluating Policy ---
    -> Plan complete. Finishing.
    --- ✅: Generating Final Answer with Citations ---

    --- Graph Stream Finished ---

    --- DEEP THINKING RAG FINAL ANSWER ---
    NVIDIA's 2023 10-K filing highlights several key risks related to competition in the AI chip market. One of the primary concerns is the intense competition in their target markets, which could lead to 
    a loss of market share and revenue. NVIDIA acknowledges that their competitors may offer products that are cheaper or provide better functionality or features, potentially resulting in
    lower-than-expected selling prices for NVIDIA's products. Additionally, some competitors have advantages such as operating their own fabrication facilities, having longer operating histories, larger   
    customer bases, and more comprehensive intellectual property portfolios. These factors could enable competitors to more effectively capture market share and capitalize on new market opportunities      
    [Source: Risk Factors].

    In 2024, AMD has made significant strides in its AI chip strategy, which directly addresses NVIDIA's competitive risks. AMD's launch of the Instinct MI325X AI chip is a notable development, as it      
    reportedly delivers up to 40% more inference performance on Meta’s Llama 3.1 AI model compared to NVIDIA’s H200 chip [Source:
    https://www.kavout.com/market-lens/amds-strategic-leap-new-ai-chips-to-challenge-nvidias-dominance]. This technological advancement positions AMD as a formidable competitor in the AI chip market,      
    directly challenging NVIDIA's dominance. Furthermore, AMD's strategic initiatives, including a $5 billion investment into AI chip research and development from 2023 to 2027, underscore its commitment  
    to expanding its market share and enhancing its competitive position [Source: https://patentpc.com/blog/ai-chips-in-2020-2030-how-nvidia-amd-and-google-are-dominating-key-stats].

    AMD's focus on targeting specific customer segments, implementing effective marketing and sales strategies, and expanding production capacity further exacerbates NVIDIA's competitive risks. By
    positioning itself as a strong alternative to NVIDIA, AMD is not only challenging NVIDIA's market share but also potentially impacting NVIDIA's pricing strategies and customer retention efforts        
    [Source: https://www.marketsandmarkets.com/blog/SE/amd-ai-chip-strategy-gaining-ground-in-a-competitive-market]. This competitive pressure from AMD could lead to intensified market dynamics, requiring 
    NVIDIA to innovate and adapt to maintain its leadership position in the AI chip industry.

    """



    # -----------------------------------------------------------------------------------------------------------

    # -+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-