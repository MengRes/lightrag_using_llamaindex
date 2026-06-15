"""LightRAG query engine with naive/local/global/hybrid/mix retrieval modes."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
from llama_index.core import PropertyGraphIndex, Settings
from llama_index.core.graph_stores.types import EntityNode
from llama_index.core.llms import ChatMessage, LLM
from llama_index.core.query_engine import CustomQueryEngine

from src.config import QueryConfig
from src.graph_utils import (
    clean_llm_response,
    entity_embed_text,
    entity_embed_text_from_node,
    extract_json_object,
    make_relation_key,
    relation_embed_text,
    truncate_context,
)
from src.logger import PipelineLogger, PipelineStep
from src.query_engine.prompts import (
    DEFAULT_RESPONSE_TYPE,
    KEYWORD_EXTRACTION_PROMPT,
    LIGHTRAG_RAG_PROMPT,
    NAIVE_RAG_PROMPT,
    NO_DATA_ANSWER,
)
from src.stores.light_rag_store import LoggingLightRAGStore


class QueryMode(str, Enum):
    NAIVE = "naive"
    LOCAL = "local"
    GLOBAL = "global"
    HYBRID = "hybrid"
    MIX = "mix"


@dataclass
class GraphContextIndex:
    """Pre-built indexes over graph triplets for efficient retrieval."""

    entities_by_name: dict[str, EntityNode] = field(default_factory=dict)
    entity_catalog: list[tuple[str, str]] = field(default_factory=list)
    relation_catalog: list[tuple[str, str, dict]] = field(default_factory=list)
    adjacency: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    relationships: list[dict] = field(default_factory=list)
    source_ids_by_entity: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    @classmethod
    def from_graph(cls, graph) -> "GraphContextIndex":
        idx = cls()
        rel_seen: set[str] = set()

        for subj, rel, obj in graph.get_triplets():
            if not isinstance(subj, EntityNode) or not isinstance(obj, EntityNode):
                continue

            for entity in (subj, obj):
                if entity.name not in idx.entities_by_name:
                    idx.entities_by_name[entity.name] = entity
                    idx.entity_catalog.append(
                        (entity.name, entity_embed_text_from_node(entity))
                    )

            idx.adjacency[subj.name].add(obj.name)
            idx.adjacency[obj.name].add(subj.name)

            rel_key = make_relation_key(subj.name, rel.label, obj.name)
            if rel_key not in rel_seen:
                rel_seen.add(rel_key)
                rel_info = {
                    "id": len(idx.relationships) + 1,
                    "key": rel_key,
                    "source": subj.name,
                    "target": obj.name,
                    "relation": rel.label,
                    "description": rel.properties.get("relationship_description", ""),
                    "keywords": rel.properties.get("high_level_keywords", ""),
                }
                idx.relationships.append(rel_info)
                idx.relation_catalog.append(
                    (
                        rel_key,
                        relation_embed_text(
                            subj.name,
                            obj.name,
                            rel.label,
                            rel.properties.get("relationship_description", ""),
                            rel.properties.get("high_level_keywords", ""),
                        ),
                        rel_info,
                    )
                )

            for entity in (subj, obj):
                for sid in entity.properties.get("source_chunk_ids", []):
                    idx.source_ids_by_entity[entity.name].add(sid)
                sid = rel.properties.get("triplet_source_id")
                if sid:
                    idx.source_ids_by_entity[entity.name].add(sid)

        for node in graph.nodes.values():
            if isinstance(node, EntityNode) and node.name not in idx.entities_by_name:
                idx.entities_by_name[node.name] = node
                idx.entity_catalog.append(
                    (node.name, entity_embed_text_from_node(node))
                )
                for sid in node.properties.get("source_chunk_ids", []):
                    idx.source_ids_by_entity[node.name].add(sid)
                sid = node.properties.get("triplet_source_id")
                if sid:
                    idx.source_ids_by_entity[node.name].add(sid)

        return idx


class LightRAGQueryEngine(CustomQueryEngine):
    """LightRAG dual-level retrieval: local (entities) + global (relations) + optional vector chunks."""

    graph_store: LoggingLightRAGStore
    index: PropertyGraphIndex
    llm: LLM
    query_config: QueryConfig
    mode: QueryMode = QueryMode.HYBRID
    pipeline_logger: Optional[PipelineLogger] = None
    entity_alias_map: dict[str, str] = {}
    entity_embeddings: dict[str, list[float]] = {}
    relation_embeddings: dict[str, list[float]] = {}

    _graph_ctx: Optional[GraphContextIndex] = None

    def custom_query(self, query_str: str) -> str:
        if self.pipeline_logger:
            self.pipeline_logger.log_step_start(
                PipelineStep.QUERY,
                query=query_str,
                mode=self.mode.value,
            )

        if self.mode == QueryMode.NAIVE:
            answer = self.naive_search(query_str)
        elif self.mode == QueryMode.LOCAL:
            answer = self.local_search(query_str)
        elif self.mode == QueryMode.GLOBAL:
            answer = self.global_search(query_str)
        elif self.mode == QueryMode.MIX:
            answer = self.mix_search(query_str)
        else:
            answer = self.hybrid_search(query_str)

        if self.pipeline_logger:
            self.pipeline_logger.log_step_end(
                PipelineStep.QUERY,
                mode=self.mode.value,
                answer_preview=answer[:300],
            )
        return answer

    def _resolve_entity_name(self, name: str) -> str:
        return self.entity_alias_map.get(name, name)

    def _graph_context(self) -> GraphContextIndex:
        if self._graph_ctx is None:
            self._graph_ctx = GraphContextIndex.from_graph(self.graph_store.graph)
        return self._graph_ctx

    def _extract_query_keywords(self, query_str: str) -> tuple[list[str], list[str]]:
        messages = [
            ChatMessage(
                role="user",
                content=KEYWORD_EXTRACTION_PROMPT.format(query=query_str),
            )
        ]
        raw = str(self.llm.chat(messages))
        low_kw: list[str] = []
        high_kw: list[str] = []

        data = extract_json_object(raw)
        if data:
            low_kw = data.get("low_level_keywords", []) or []
            high_kw = data.get("high_level_keywords", []) or []

        if self.pipeline_logger:
            self.pipeline_logger.log_detail(
                PipelineStep.QUERY,
                "query_keywords_extracted",
                low_level_keywords=low_kw,
                high_level_keywords=high_kw,
            )

        return low_kw, high_kw

    def _cosine_top_k(
        self,
        query_text: str,
        catalog: list[tuple[str, str]],
        embeddings: dict[str, list[float]],
        top_k: int,
        threshold: float = 0.0,
    ) -> list[str]:
        if not catalog:
            return []

        query_emb = np.array(Settings.embed_model.get_query_embedding(query_text))
        query_norm = np.linalg.norm(query_emb)
        if query_norm == 0:
            return []

        names: list[str] = []
        vectors: list[list[float]] = []
        missing: list[str] = []
        for name, text in catalog:
            emb = embeddings.get(name)
            if emb:
                names.append(name)
                vectors.append(emb)
            else:
                missing.append(name)

        if missing and self.pipeline_logger:
            self.pipeline_logger.log_detail(
                PipelineStep.QUERY,
                "embedding_cache_miss",
                missing_keys=missing[:20],
                count=len(missing),
            )

        if not vectors:
            return []

        text_embs = np.array(vectors)
        scores = text_embs @ query_emb / (
            np.linalg.norm(text_embs, axis=1) * query_norm + 1e-9
        )
        ranked = np.argsort(scores)[::-1]
        results: list[str] = []
        for i in ranked:
            if scores[i] < threshold:
                break
            results.append(names[i])
            if len(results) >= top_k:
                break
        return results

    def _relation_top_k(
        self, query_text: str, top_k: int
    ) -> list[dict]:
        ctx = self._graph_context()
        keys = self._cosine_top_k(
            query_text,
            [(k, t) for k, t, _ in ctx.relation_catalog],
            self.relation_embeddings,
            top_k,
        )
        key_set = set(keys)
        return [r for _, _, r in ctx.relation_catalog if r["key"] in key_set]

    def _entity_top_k(self, query_text: str, top_k: int) -> list[str]:
        ctx = self._graph_context()
        names = self._cosine_top_k(
            query_text,
            ctx.entity_catalog,
            self.entity_embeddings,
            top_k,
            threshold=self.query_config.entity_similarity_threshold,
        )
        return [self._resolve_entity_name(n) for n in names]

    def _match_entities_by_vector_retrieval(
        self, query_str: str, ctx: GraphContextIndex
    ) -> list[str]:
        retriever = self.index.as_retriever(
            similarity_top_k=self.query_config.chunk_top_k
        )
        nodes = retriever.retrieve(query_str)
        catalog_names = {name.lower(): name for name, _ in ctx.entity_catalog}

        found: list[str] = []
        for node in nodes:
            text_lower = node.text.lower()
            for key, canonical in sorted(catalog_names.items(), key=lambda x: -len(x[0])):
                pattern = r"\b" + re.escape(key) + r"\b"
                if re.search(pattern, text_lower):
                    resolved = self._resolve_entity_name(canonical)
                    if resolved not in found:
                        found.append(resolved)
        return found[: self.query_config.entity_top_k]

    def _expand_entities(self, seed_entities: list[str]) -> list[dict]:
        ctx = self._graph_context()
        resolved_seeds = [self._resolve_entity_name(e) for e in seed_entities]
        expanded_names = set(resolved_seeds)
        for name in resolved_seeds:
            expanded_names.update(ctx.adjacency.get(name, ()))

        result: list[dict] = []
        for name in expanded_names:
            entity = ctx.entities_by_name.get(name)
            if entity:
                result.append(
                    {
                        "name": name,
                        "type": entity.label or "Entity",
                        "description": entity.properties.get("entity_description", ""),
                        "keywords": entity.properties.get("high_level_keywords", ""),
                    }
                )
        return result

    def _collect_chunks_for_entities(
        self, entities: list[dict], query_str: str
    ) -> list[dict]:
        ctx = self._graph_context()
        entity_names = {e["name"] for e in entities}
        source_ids: set[str] = set()
        for name in entity_names:
            source_ids.update(ctx.source_ids_by_entity.get(name, ()))

        chunks: list[dict] = []
        for sid in source_ids:
            try:
                node = self.index.docstore.get_node(sid)
                if node:
                    chunks.append({"id": sid, "text": node.get_content()})
            except (KeyError, ValueError):
                continue

        if len(chunks) < self.query_config.chunk_top_k:
            retriever = self.index.as_retriever(
                similarity_top_k=self.query_config.chunk_top_k
            )
            for hit in retriever.retrieve(query_str):
                nid = hit.node.node_id
                if not any(c["id"] == nid for c in chunks):
                    chunks.append({"id": nid, "text": hit.text})

        return chunks[: self.query_config.chunk_top_k]

    def _vector_chunks(self, query_str: str) -> list[dict]:
        retriever = self.index.as_retriever(
            similarity_top_k=self.query_config.chunk_top_k
        )
        return [
            {"id": hit.node.node_id, "text": hit.text, "score": hit.score}
            for hit in retriever.retrieve(query_str)
        ]

    def _build_context(
        self,
        entities: list[dict],
        relations: list[dict],
        chunks: list[dict],
    ) -> str:
        sections = []

        if entities:
            rows = [
                f"name: {e['name']}, type: {e['type']}, "
                f"description: {e['description']}, keywords: {e.get('keywords', '')}"
                for e in entities
            ]
            sections.append("-----Entities-----\n" + "\n".join(rows))

        if relations:
            rows = [
                f"source: {r['source']}, target: {r['target']}, "
                f"relation: {r['relation']}, description: {r['description']}, "
                f"keywords: {r.get('keywords', '')}"
                for r in relations
            ]
            sections.append("-----Relationships-----\n" + "\n".join(rows))

        if chunks:
            rows = [f"id: {c['id']}, text: {c['text'][:800]}" for c in chunks]
            sections.append("-----Sources-----\n" + "\n".join(rows))

        return "\n\n".join(sections)

    def _finalize_context(self, context_data: str) -> str:
        return truncate_context(context_data, self.query_config.max_context_tokens)

    def _entity_dict_from_name(self, name: str, ctx: GraphContextIndex) -> dict | None:
        entity = ctx.entities_by_name.get(name)
        if not entity:
            return None
        return {
            "name": name,
            "type": entity.label or "Entity",
            "description": entity.properties.get("entity_description", ""),
            "keywords": entity.properties.get("high_level_keywords", ""),
        }

    def _hybrid_retrieve(
        self, query_str: str, low_kw: list[str], high_kw: list[str]
    ) -> tuple[list[dict], list[dict], list[dict], dict]:
        local_query = " ".join(low_kw) if low_kw else query_str
        global_query = " ".join(high_kw) if high_kw else query_str
        ctx = self._graph_context()

        seed_entities = self._entity_top_k(
            local_query, self.query_config.entity_top_k
        )
        if not seed_entities:
            seed_entities = self._match_entities_by_vector_retrieval(query_str, ctx)

        entities = self._expand_entities(seed_entities)
        relations = self._relation_top_k(
            global_query, self.query_config.relation_top_k
        )

        rel_entity_names = {r["source"] for r in relations} | {
            r["target"] for r in relations
        }
        entity_names = {e["name"] for e in entities}
        for name in rel_entity_names:
            if name in ctx.entities_by_name and name not in entity_names:
                item = self._entity_dict_from_name(name, ctx)
                if item:
                    entities.append(item)
                    entity_names.add(name)

        local_relations = [
            r
            for r in ctx.relationships
            if r["source"] in entity_names or r["target"] in entity_names
        ]
        merged_relations = {r["key"]: r for r in local_relations}
        for r in relations:
            merged_relations[r["key"]] = r
        all_relations = list(merged_relations.values())
        kg_chunks = self._collect_chunks_for_entities(entities, query_str)

        meta = {
            "local_query": local_query,
            "global_query": global_query,
            "seed_entities": seed_entities,
            "entity_count": len(entities),
            "relation_count": len(all_relations),
            "kg_chunk_count": len(kg_chunks),
        }
        return entities, all_relations, kg_chunks, meta

    def _generate_answer(self, query_str: str, context_data: str, naive: bool = False) -> str:
        context_data = self._finalize_context(context_data)
        if not context_data.strip():
            return NO_DATA_ANSWER

        template = NAIVE_RAG_PROMPT if naive else LIGHTRAG_RAG_PROMPT
        prompt = template.format(
            context_data=context_data,
            query=query_str,
            response_type=self.query_config.response_type or DEFAULT_RESPONSE_TYPE,
        )
        messages = [ChatMessage(role="user", content=prompt)]
        return clean_llm_response(str(self.llm.chat(messages)))

    def naive_search(self, query_str: str) -> str:
        chunks = self._vector_chunks(query_str)
        if self.pipeline_logger:
            self.pipeline_logger.log_detail(
                PipelineStep.QUERY,
                "naive_retrieval",
                chunk_count=len(chunks),
                chunk_ids=[c["id"] for c in chunks],
            )
        context = self._build_context([], [], chunks)
        return self._generate_answer(query_str, context, naive=True)

    def local_search(self, query_str: str) -> str:
        low_kw, _ = self._extract_query_keywords(query_str)
        local_query = " ".join(low_kw) if low_kw else query_str
        ctx = self._graph_context()

        seed_entities = self._entity_top_k(
            local_query, self.query_config.entity_top_k
        )
        if not seed_entities:
            seed_entities = self._match_entities_by_vector_retrieval(query_str, ctx)

        entities = self._expand_entities(seed_entities)
        relations = [
            r
            for r in ctx.relationships
            if r["source"] in {e["name"] for e in entities}
            or r["target"] in {e["name"] for e in entities}
        ]
        chunks = self._collect_chunks_for_entities(entities, query_str)

        if self.pipeline_logger:
            self.pipeline_logger.log_detail(
                PipelineStep.QUERY,
                "local_retrieval",
                seed_entities=seed_entities,
                expanded_entity_count=len(entities),
                relation_count=len(relations),
                chunk_count=len(chunks),
            )

        context = self._build_context(entities, relations, chunks)
        return self._generate_answer(query_str, context)

    def global_search(self, query_str: str) -> str:
        _, high_kw = self._extract_query_keywords(query_str)
        global_query = " ".join(high_kw) if high_kw else query_str

        relations = self._relation_top_k(
            global_query, self.query_config.relation_top_k
        )
        entity_names: set[str] = set()
        for r in relations:
            entity_names.add(r["source"])
            entity_names.add(r["target"])

        ctx = self._graph_context()
        entities = [
            {
                "name": name,
                "type": ctx.entities_by_name[name].label or "Entity",
                "description": ctx.entities_by_name[name].properties.get(
                    "entity_description", ""
                ),
                "keywords": ctx.entities_by_name[name].properties.get(
                    "high_level_keywords", ""
                ),
            }
            for name in entity_names
            if name in ctx.entities_by_name
        ]
        chunks = self._collect_chunks_for_entities(entities, query_str)

        if self.pipeline_logger:
            self.pipeline_logger.log_detail(
                PipelineStep.QUERY,
                "global_retrieval",
                high_level_query=global_query,
                relation_count=len(relations),
                entity_count=len(entities),
                chunk_count=len(chunks),
            )

        context = self._build_context(entities, relations, chunks)
        return self._generate_answer(query_str, context)

    def hybrid_search(self, query_str: str) -> str:
        low_kw, high_kw = self._extract_query_keywords(query_str)
        entities, all_relations, chunks, meta = self._hybrid_retrieve(
            query_str, low_kw, high_kw
        )

        if self.pipeline_logger:
            self.pipeline_logger.log_detail(
                PipelineStep.QUERY,
                "hybrid_retrieval",
                **meta,
                chunk_count=len(chunks),
            )

        context = self._build_context(entities, all_relations, chunks)
        return self._generate_answer(query_str, context)

    def mix_search(self, query_str: str) -> str:
        low_kw, high_kw = self._extract_query_keywords(query_str)
        entities, all_relations, kg_chunks, meta = self._hybrid_retrieve(
            query_str, low_kw, high_kw
        )

        vector_chunks = self._vector_chunks(query_str)
        seen_ids = {c["id"] for c in kg_chunks}
        for vc in vector_chunks:
            if vc["id"] not in seen_ids:
                kg_chunks.append(vc)
                seen_ids.add(vc["id"])

        chunk_limit = (
            self.query_config.chunk_top_k * self.query_config.mix_chunk_multiplier
        )
        chunks = kg_chunks[:chunk_limit]

        if self.pipeline_logger:
            self.pipeline_logger.log_detail(
                PipelineStep.QUERY,
                "mix_retrieval",
                **meta,
                vector_chunk_count=len(vector_chunks),
                total_chunk_count=len(chunks),
            )

        context = self._build_context(entities, all_relations, chunks)
        return self._generate_answer(query_str, context)
