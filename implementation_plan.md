# Implementation Plan: GraphRAG with Tech Company Corpus

## Phase 1: Environment Setup & Data Preparation
- [x] Create and activate Python virtual environment.
- [x] Install dependencies from `requirements.txt` (networkx, neo4j, openai, pandas, matplotlib, python-dotenv, noderag, langchain).
- [x] Configure environment variables (e.g., OPENAI_API_KEY, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD) in a `.env` file.
- [x] Prepare the "Tech Company Corpus" dataset (ensure it's in a readable format, e.g., JSON, CSV, or raw text files).

## Phase 2: Research & Conceptual Understanding
Answer the key research questions as outlined in the README:
- [x] Define strategy for LLM to differentiate between Entities (Nodes) and Attributes.
- [x] Define logic and importance of Deduplication during Graph Construction.
- [x] Compare BFS graph traversal versus traditional vector similarity search for Query Answering.

## Phase 3: Entity and Relation Extraction
- [x] Design prompts for the LLM to extract entities (e.g., Company, Person, Product, Tech) and relationships (e.g., FOUNDED_BY, PRODUCES, PARTNERS_WITH).
- [x] Implement an extraction pipeline using OpenAI's API.
- [x] Process the Tech Company Corpus through the extraction pipeline.
- [x] Format extracted entities and relations strictly as Triples (Subject - Relation - Object) to facilitate seamless graph integration. Leverage LangChain orchestrations to streamline and automate entity extraction logic.

## Phase 4: Graph Construction
- [x] **Prototype with NetworkX:**
  - Build an in-memory graph using the structured data.
  - Apply entity resolution/deduplication to merge similar nodes.
  - Visualize the graph using Matplotlib to verify correctness.
- [x] **Scale with Neo4j:**
  - Connect to a local or cloud Neo4j instance.
  - Write Cypher queries to ingest nodes and relationships.
  - Ensure graph indexes are set up for performant querying.

## Phase 5: Querying and Multi-hop GraphRAG
- [x] Implement query vectorization for the user's question.
- [x] Implement Entity Linking: Map entities in the query to nodes in the constructed graph.
- [x] Implement Graph Traversal (e.g., BFS) to retrieve multi-hop context (subgraphs) up to a certain depth.
- [x] Textualization: Convert the retrieved subgraphs/edges into natural language (e.g., "OpenAI is funded by Microsoft") before passing them to the LLM.
- [x] Synthesize the final answer using the LLM injected with the textualized subgraph context, orchestrating multi-hop queries via LangChain.

## Phase 6: Evaluation & Comparison
- [x] Build a baseline "Flat RAG" using standard vector embeddings and similarity search on the same corpus.
- [x] Prepare exactly 20 benchmark questions focusing on multi-hop reasoning.
- [x] Run both Flat RAG and GraphRAG pipelines against the evaluation queries.
- [x] Compare results based on multiple metrics: Accuracy, Context relevance, Cost (Token usage), and Time latency (processing time). Evaluate ability to perform multi-hop reasoning.
- [x] Document findings and conclusions.
