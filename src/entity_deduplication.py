"""Entity deduplication via normalization + embedding similarity merging."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Optional

import numpy as np
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.graph_stores.types import (
    ChunkNode,
    EntityNode,
    LabelledPropertyGraph,
    Relation,
)

from src.graph_utils import entity_embed_text_from_node
from src.logger import PipelineLogger, PipelineStep


def normalize_entity_name_for_dedup(name: str) -> str:
    """Normalize entity names for exact deduplication (lowercase)."""
    name = name.strip()
    name = re.sub(r"\s+", " ", name)
    return name.lower()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _is_word_boundary_prefix(shorter: str, longer: str) -> bool:
    if len(shorter) >= len(longer):
        return False
    if not longer.lower().startswith(shorter.lower()):
        return False
    suffix = longer[len(shorter) :]
    if not suffix:
        return True
    return suffix[0] in (" ", "-", "_", "'")


def _should_merge(
    a: str,
    b: str,
    similarity: float,
    threshold: float,
    prefix_min_similarity: float,
) -> bool:
    a, b = a.strip(), b.strip()
    if normalize_entity_name_for_dedup(a) == normalize_entity_name_for_dedup(b):
        return True
    if similarity >= threshold:
        return True
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if _is_word_boundary_prefix(short, long) and similarity >= prefix_min_similarity:
        return True
    return False


def _pick_canonical(names: list[str]) -> str:
    return max(names, key=lambda n: (len(n), n))


def _merge_entity_nodes(nodes: list[EntityNode], canonical: str) -> EntityNode:
    labels = [n.label for n in nodes if n.label and n.label != "entity"]
    label = Counter(labels).most_common(1)[0][0] if labels else nodes[0].label

    descriptions = [
        n.properties.get("entity_description", "")
        for n in nodes
        if n.properties.get("entity_description")
    ]
    merged_desc = descriptions[0] if descriptions else ""
    if len(descriptions) > 1:
        merged_desc = max(descriptions, key=len)

    source_chunk_ids: set[str] = set()
    merged_from: set[str] = set()
    keywords_parts: list[str] = []
    for n in nodes:
        source_chunk_ids.update(n.properties.get("source_chunk_ids", []))
        sid = n.properties.get("triplet_source_id")
        if sid:
            source_chunk_ids.add(sid)
        merged_from.update(n.properties.get("merged_from", []))
        if n.name != canonical:
            merged_from.add(n.name)
        kw = n.properties.get("high_level_keywords", "")
        if kw and kw not in keywords_parts:
            keywords_parts.append(kw)

    embedding = next((n.embedding for n in nodes if n.embedding), None)
    properties = dict(nodes[0].properties)
    properties["entity_description"] = merged_desc
    properties["source_chunk_ids"] = sorted(source_chunk_ids)
    properties["merged_from"] = sorted(merged_from)
    if keywords_parts:
        properties["high_level_keywords"] = ", ".join(keywords_parts)

    return EntityNode(
        name=canonical,
        label=label,
        properties=properties,
        embedding=embedding,
    )


def _merge_relation_properties(relations: list[Relation]) -> Relation:
    canonical = relations[0]
    descriptions = [
        r.properties.get("relationship_description", "")
        for r in relations
        if r.properties.get("relationship_description")
    ]
    merged_desc = descriptions[0] if descriptions else ""
    if len(descriptions) > 1:
        merged_desc = max(descriptions, key=len)

    source_chunk_ids: set[str] = set()
    keywords_parts: list[str] = []
    for r in relations:
        source_chunk_ids.update(r.properties.get("source_chunk_ids", []))
        sid = r.properties.get("triplet_source_id")
        if sid:
            source_chunk_ids.add(sid)
        kw = r.properties.get("high_level_keywords", "")
        if kw and kw not in keywords_parts:
            keywords_parts.append(kw)

    properties = dict(canonical.properties)
    properties["relationship_description"] = merged_desc
    properties["source_chunk_ids"] = sorted(source_chunk_ids)
    if keywords_parts:
        properties["high_level_keywords"] = ", ".join(keywords_parts)

    return Relation(
        label=canonical.label,
        source_id=canonical.source_id,
        target_id=canonical.target_id,
        properties=properties,
    )


class EntityDeduplicator:
    """Deduplicate synonymous EntityNode instances and rebuild relations."""

    def __init__(
        self,
        embed_model: BaseEmbedding,
        similarity_threshold: float = 0.88,
        prefix_min_similarity: float = 0.5,
        pipeline_logger: Optional[PipelineLogger] = None,
    ):
        self.embed_model = embed_model
        self.similarity_threshold = similarity_threshold
        self.prefix_min_similarity = prefix_min_similarity
        self.logger = pipeline_logger
        self.entity_embeddings: dict[str, list[float]] = {}

    def deduplicate(self, graph: LabelledPropertyGraph) -> dict[str, str]:
        entities = [n for n in graph.nodes.values() if isinstance(n, EntityNode)]
        if not entities:
            return {}

        if self.logger:
            self.logger.log_step_start(
                PipelineStep.ENTITY_DEDUPLICATION,
                raw_entity_count=len(entities),
                similarity_threshold=self.similarity_threshold,
                prefix_min_similarity=self.prefix_min_similarity,
            )

        norm_groups: dict[str, list[str]] = defaultdict(list)
        for e in entities:
            norm_groups[normalize_entity_name_for_dedup(e.name)].append(e.name)

        canonical_map: dict[str, str] = {}
        exact_merges: list[dict] = []
        for names in norm_groups.values():
            unique_names = list(dict.fromkeys(names))
            canonical = _pick_canonical(unique_names)
            for name in unique_names:
                canonical_map[name] = canonical
            if len(unique_names) > 1:
                exact_merges.append({"canonical": canonical, "merged": unique_names})

        entity_by_canonical: dict[str, EntityNode] = {}
        for e in entities:
            canon = canonical_map.get(e.name, e.name)
            if canon not in entity_by_canonical:
                entity_by_canonical[canon] = e

        unique_canonicals = list(entity_by_canonical.keys())
        embed_texts = [
            entity_embed_text_from_node(entity_by_canonical[c])
            for c in unique_canonicals
        ]
        embeddings = self.embed_model.get_text_embedding_batch(embed_texts)
        self.entity_embeddings = dict(zip(unique_canonicals, embeddings))

        parent = {c: c for c in unique_canonicals}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            pa, pb = find(a), find(b)
            if pa == pb:
                return
            longer = _pick_canonical([pa, pb])
            shorter = pb if longer == pa else pa
            parent[shorter] = longer

        fuzzy_merges: list[dict] = []
        for i in range(len(unique_canonicals)):
            for j in range(i + 1, len(unique_canonicals)):
                sim = _cosine_similarity(embeddings[i], embeddings[j])
                a, b = unique_canonicals[i], unique_canonicals[j]
                if _should_merge(
                    a, b, sim, self.similarity_threshold, self.prefix_min_similarity
                ):
                    if find(a) != find(b):
                        fuzzy_merges.append(
                            {
                                "canonical": _pick_canonical([a, b]),
                                "merged": [a, b],
                                "similarity": round(sim, 4),
                            }
                        )
                    union(a, b)

        for name in list(canonical_map.keys()):
            canonical_map[name] = find(canonical_map[name])

        # Re-key embeddings to final canonical names
        final_embeddings: dict[str, list[float]] = {}
        for name, emb in self.entity_embeddings.items():
            final_embeddings[canonical_map.get(name, name)] = emb
        self.entity_embeddings = final_embeddings

        entity_by_name = {e.name: e for e in entities}
        new_graph = LabelledPropertyGraph()

        for node in graph.nodes.values():
            if isinstance(node, ChunkNode):
                new_graph.add_node(node)

        merged_groups: dict[str, list[EntityNode]] = defaultdict(list)
        for e in entities:
            canon = canonical_map.get(e.name, e.name)
            merged_groups[canon].append(entity_by_name[e.name])

        for canon, group in merged_groups.items():
            new_graph.add_node(_merge_entity_nodes(group, canon))

        rel_groups: dict[tuple[str, str, str], list[Relation]] = defaultdict(list)
        for rel in graph.relations.values():
            src = canonical_map.get(rel.source_id, rel.source_id)
            tgt = canonical_map.get(rel.target_id, rel.target_id)
            if src == tgt:
                continue
            rel_groups[(src, rel.label, tgt)].append(rel)

        for rels in rel_groups.values():
            new_graph.add_relation(_merge_relation_properties(rels))

        graph.nodes = new_graph.nodes
        graph.relations = new_graph.relations
        graph.triplets = new_graph.triplets

        deduped_count = len(merged_groups)
        if self.logger:
            for m in exact_merges:
                self.logger.log_detail(
                    PipelineStep.ENTITY_DEDUPLICATION, "exact_merge", **m
                )
            for m in fuzzy_merges:
                self.logger.log_detail(
                    PipelineStep.ENTITY_DEDUPLICATION, "fuzzy_merge", **m
                )
            self.logger.log_step_end(
                PipelineStep.ENTITY_DEDUPLICATION,
                raw_entity_count=len(entities),
                deduped_entity_count=deduped_count,
                merged_count=len(entities) - deduped_count,
                exact_merge_groups=len(exact_merges),
                fuzzy_merge_pairs=len(fuzzy_merges),
            )

        return canonical_map
