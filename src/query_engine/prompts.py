"""LightRAG query prompts (dual-level retrieval)."""

KEYWORD_EXTRACTION_PROMPT = """
---Task---
Extract both low-level and high-level keywords from the user query for knowledge graph retrieval.

- Low-level keywords: specific entities, names, technical terms, concrete details
- High-level keywords: abstract themes, topics, concepts, overarching ideas

Return JSON:
{{
  "low_level_keywords": ["keyword1", "keyword2"],
  "high_level_keywords": ["theme1", "theme2"]
}}

---Query---
{query}
"""

NAIVE_RAG_PROMPT = """
---Role---
You are a helpful assistant answering questions based on retrieved text chunks.

---Goal---
Answer the user's question using only the provided sources. If insufficient information, say so.

---Response format---
{response_type}

---Sources---
{context_data}

---Question---
{query}
"""

LIGHTRAG_RAG_PROMPT = """
---Role---
You are a helpful assistant answering questions using a knowledge graph and source documents.

---Goal---
Answer the user's question by synthesizing information from entities, relationships, and source chunks.
Cite data references where appropriate: [Data: Entities (names), Relationships (src->tgt), Sources (ids)].
If you don't know the answer, say so. Do not make anything up.

---Response format---
{response_type}

---Context---
{context_data}

---Question---
{query}
"""

NO_DATA_ANSWER = (
    "I am sorry but I am unable to answer this question given the provided data."
)

DEFAULT_RESPONSE_TYPE = "Multiple Paragraphs"
