"""Shared knowledge-graph helpers."""

from __future__ import annotations

import json
import re

import networkx as nx
from llama_index.core.graph_stores.types import EntityNode

RELATION_KEY_SEP = "\x1f"


def make_relation_key(source: str, relation: str, target: str) -> str:
    """Build a safe relation key (avoids ambiguous '|' splits)."""
    return f"{source}{RELATION_KEY_SEP}{relation}{RELATION_KEY_SEP}{target}"


def parse_relation_key(key: str) -> tuple[str, str, str]:
    """Parse relation key into (source, relation, target)."""
    if RELATION_KEY_SEP in key:
        parts = key.split(RELATION_KEY_SEP, 2)
        if len(parts) == 3:
            return parts[0], parts[1], parts[2]
    if "|" in key:
        source, relation, target = key.rsplit("|", 2)
        return source, relation, target
    return key, "", ""


def entity_embed_text(
    name: str,
    entity_type: str = "Entity",
    description: str = "",
    keywords: str = "",
) -> str:
    """Canonical text for entity embedding (index + query)."""
    parts = [f"{name} ({entity_type}): {description}"]
    if keywords:
        parts.append(f"Keywords: {keywords}")
    return "\n".join(parts)


def relation_embed_text(
    source: str,
    target: str,
    relation: str,
    description: str = "",
    keywords: str = "",
) -> str:
    """Canonical text for relation embedding (global retrieval)."""
    parts = [f"{source} -> {target} [{relation}]: {description}"]
    if keywords:
        parts.append(f"Keywords: {keywords}")
    return "\n".join(parts)


def entity_embed_text_from_node(node: EntityNode) -> str:
    return entity_embed_text(
        node.name,
        node.label or "Entity",
        node.properties.get("entity_description", ""),
        node.properties.get("high_level_keywords", ""),
    )


def build_entity_graph(graph) -> nx.Graph:
    """Build a NetworkX graph from entity nodes and relations only."""
    G = nx.Graph()
    for subj, rel, obj in graph.get_triplets():
        if not isinstance(subj, EntityNode) or not isinstance(obj, EntityNode):
            continue
        G.add_node(subj.name, label=subj.name, entity_type=subj.label)
        G.add_node(obj.name, label=obj.name, entity_type=obj.label)
        G.add_edge(
            subj.name,
            obj.name,
            relation=rel.label,
            description=rel.properties.get("relationship_description", "")[:80],
        )
    return G


def clean_llm_response(raw: str) -> str:
    return re.sub(r"^assistant:\s*", "", raw).strip()


def normalize_entity_name(name: str) -> str:
    return " ".join(name.strip().split()).title()


def extract_json_object(text: str) -> dict | None:
    """Extract the first JSON object from LLM output."""
    start = text.find("{")
    if start < 0:
        return None
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(text, start)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars per token)."""
    return max(1, len(text) // 4)


def truncate_context(text: str, max_tokens: int) -> str:
    """Truncate context to approximate token budget."""
    if max_tokens <= 0:
        return text
    budget_chars = max_tokens * 4
    if len(text) <= budget_chars:
        return text
    return text[:budget_chars] + "\n\n[... context truncated ...]"
