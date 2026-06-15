"""LightRAG entity/relation merge and keyword generation."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from typing import Optional

import nest_asyncio
from llama_index.core.async_utils import run_jobs
from llama_index.core.graph_stores.types import EntityNode, Relation
from llama_index.core.llms import ChatMessage, LLM

from src.graph_utils import (
    clean_llm_response,
    extract_json_object,
    make_relation_key,
    normalize_entity_name,
    parse_relation_key,
)
from src.logger import PipelineLogger, PipelineStep

nest_asyncio.apply()

ENTITY_MERGE_PROMPT = """
---Task---
Merge two descriptions of the same entity into a single, comprehensive description.

---Entity---
Name: {entity_name}
Type: {entity_type}

---Description 1---
{description_1}

---Description 2---
{description_2}

---Instructions---
Combine the information from both descriptions. Remove redundancy. Keep all unique facts.
Return only the merged description text, no JSON or extra formatting.
"""

RELATION_MERGE_PROMPT = """
---Task---
Merge two descriptions of the same relationship into a single, comprehensive description.

---Relationship---
{source} -> {target} [{relation}]

---Description 1---
{description_1}

---Description 2---
{description_2}

---Instructions---
Combine the information from both descriptions. Remove redundancy. Keep all unique facts.
Return only the merged description text, no JSON or extra formatting.
"""

ENTITY_KEYWORD_PROMPT = """
---Task---
Generate high-level thematic keywords for the entity below.
These keywords should capture abstract concepts, themes, and topics associated with the entity.
Return JSON: {{"high_level_keywords": ["keyword1", "keyword2", ...]}}

---Entity---
Name: {entity_name}
Type: {entity_type}
Description: {description}
"""

RELATION_KEYWORD_PROMPT = """
---Task---
Generate high-level thematic keywords for the relationship below.
These keywords should capture abstract concepts and themes of this relationship.
Return JSON: {{"high_level_keywords": ["keyword1", "keyword2", ...]}}

---Relationship---
{source} -> {target} [{relation}]
Description: {description}
"""


def _parse_keywords(response: str) -> str:
    data = extract_json_object(response)
    if not data:
        return ""
    keywords = data.get("high_level_keywords", [])
    if isinstance(keywords, list):
        return ", ".join(str(k) for k in keywords)
    return ""


class EntityRelationMerger:
    """Merge duplicate entities/relations and generate high-level keywords."""

    def __init__(
        self,
        llm: LLM,
        pipeline_logger: Optional[PipelineLogger] = None,
        merge_num_workers: int = 4,
        keyword_num_workers: int = 4,
        keyword_enabled: bool = True,
    ):
        self.llm = llm
        self.logger = pipeline_logger
        self.merge_num_workers = merge_num_workers
        self.keyword_num_workers = keyword_num_workers
        self.keyword_enabled = keyword_enabled

    def merge_graph(self, graph) -> dict:
        """Merge entities and relations in-place. Returns stats."""
        entity_stats = self._merge_entities(graph)
        relation_stats = self._merge_relations(graph)
        return {**entity_stats, **relation_stats}

    def _merge_entities(self, graph) -> dict:
        if self.logger:
            self.logger.log_step_start(PipelineStep.ENTITY_MERGE)

        entity_groups: dict[str, list[EntityNode]] = defaultdict(list)
        for node in graph.nodes.values():
            if isinstance(node, EntityNode):
                entity_groups[node.name].append(node)

        merge_count = 0
        for name, nodes in entity_groups.items():
            if len(nodes) <= 1:
                continue

            canonical = nodes[0]
            merged_desc = canonical.properties.get("entity_description", "")
            source_ids: set[str] = set(
                canonical.properties.get("source_chunk_ids", [])
            )

            for other in nodes[1:]:
                other_desc = other.properties.get("entity_description", "")
                if self.logger:
                    self.logger.log_detail(
                        PipelineStep.ENTITY_MERGE,
                        "entity_merge_start",
                        entity_name=name,
                        descriptions=[merged_desc[:80], other_desc[:80]],
                    )

                merged_desc = self._merge_entity_descriptions(
                    name, canonical.label or "Entity", merged_desc, other_desc
                )
                source_ids.update(other.properties.get("source_chunk_ids", []))
                graph.delete_node(other.id)
                merge_count += 1

                if self.logger:
                    self.logger.log_detail(
                        PipelineStep.ENTITY_MERGE,
                        "entity_merge_done",
                        entity_name=name,
                        merged_description=merged_desc[:200],
                    )

            canonical.properties["entity_description"] = merged_desc
            canonical.properties["source_chunk_ids"] = sorted(source_ids)

        if self.logger:
            self.logger.log_step_end(
                PipelineStep.ENTITY_MERGE,
                unique_entities=len(entity_groups),
                merge_operations=merge_count,
            )
        return {"entity_merge_operations": merge_count}

    def _merge_entity_descriptions(
        self, name: str, entity_type: str, desc1: str, desc2: str
    ) -> str:
        if not desc1:
            return desc2
        if not desc2:
            return desc1
        if desc1.strip() == desc2.strip():
            return desc1

        prompt = ENTITY_MERGE_PROMPT.format(
            entity_name=name,
            entity_type=entity_type,
            description_1=desc1,
            description_2=desc2,
        )
        messages = [ChatMessage(role="user", content=prompt)]
        return clean_llm_response(str(self.llm.chat(messages)))

    def _merge_relations(self, graph) -> dict:
        if self.logger:
            self.logger.log_step_start(PipelineStep.RELATION_MERGE)

        rel_groups: dict[str, list[Relation]] = defaultdict(list)
        for subj, rel, obj in graph.get_triplets():
            if not isinstance(subj, EntityNode) or not isinstance(obj, EntityNode):
                continue
            key = make_relation_key(subj.name, rel.label, obj.name)
            rel_groups[key].append(rel)

        merge_count = 0
        for key, relations in rel_groups.items():
            if len(relations) <= 1:
                continue

            canonical = relations[0]
            merged_desc = canonical.properties.get("relationship_description", "")
            source_ids: set[str] = set(
                canonical.properties.get("source_chunk_ids", [])
            )
            source, relation, target = parse_relation_key(key)

            for other in relations[1:]:
                other_desc = other.properties.get("relationship_description", "")
                if self.logger:
                    self.logger.log_detail(
                        PipelineStep.RELATION_MERGE,
                        "relation_merge_start",
                        source=source,
                        target=target,
                        relation=relation,
                    )

                merged_desc = self._merge_relation_descriptions(
                    source, target, relation, merged_desc, other_desc
                )
                source_ids.update(other.properties.get("source_chunk_ids", []))
                graph.delete_relation(other.id)
                merge_count += 1

                if self.logger:
                    self.logger.log_detail(
                        PipelineStep.RELATION_MERGE,
                        "relation_merge_done",
                        source=source,
                        target=target,
                        relation=relation,
                        merged_description=merged_desc[:200],
                    )

            canonical.properties["relationship_description"] = merged_desc
            canonical.properties["source_chunk_ids"] = sorted(source_ids)

        if self.logger:
            self.logger.log_step_end(
                PipelineStep.RELATION_MERGE,
                unique_relations=len(rel_groups),
                merge_operations=merge_count,
            )
        return {"relation_merge_operations": merge_count}

    def _merge_relation_descriptions(
        self, source: str, target: str, relation: str, desc1: str, desc2: str
    ) -> str:
        if not desc1:
            return desc2
        if not desc2:
            return desc1
        if desc1.strip() == desc2.strip():
            return desc1

        prompt = RELATION_MERGE_PROMPT.format(
            source=source,
            target=target,
            relation=relation,
            description_1=desc1,
            description_2=desc2,
        )
        messages = [ChatMessage(role="user", content=prompt)]
        return clean_llm_response(str(self.llm.chat(messages)))

    def generate_keywords(self, graph) -> dict:
        """Generate high-level keywords for all entities and relations."""
        if not self.keyword_enabled:
            if self.logger:
                self.logger.log_info("Keyword generation disabled")
            return {"entity_keywords": 0, "relation_keywords": 0}

        if self.logger:
            self.logger.log_step_start(PipelineStep.KEYWORD_GENERATION)

        entities = [n for n in graph.nodes.values() if isinstance(n, EntityNode)]
        relations: list[tuple[EntityNode, Relation, EntityNode]] = []
        seen: set[str] = set()
        for subj, rel, obj in graph.get_triplets():
            if not isinstance(subj, EntityNode) or not isinstance(obj, EntityNode):
                continue
            key = make_relation_key(subj.name, rel.label, obj.name)
            if key not in seen:
                seen.add(key)
                relations.append((subj, rel, obj))

        entity_kw_count = asyncio.run(
            self._generate_entity_keywords_async(entities)
        )
        relation_kw_count = asyncio.run(
            self._generate_relation_keywords_async(relations)
        )

        if self.logger:
            self.logger.log_step_end(
                PipelineStep.KEYWORD_GENERATION,
                entity_keywords=entity_kw_count,
                relation_keywords=relation_kw_count,
            )
        return {
            "entity_keywords": entity_kw_count,
            "relation_keywords": relation_kw_count,
        }

    async def _generate_entity_keywords_async(self, entities: list[EntityNode]) -> int:
        async def _one(entity: EntityNode) -> EntityNode:
            prompt = ENTITY_KEYWORD_PROMPT.format(
                entity_name=entity.name,
                entity_type=entity.label or "Entity",
                description=entity.properties.get("entity_description", ""),
            )
            response = await self.llm.achat([ChatMessage(role="user", content=prompt)])
            keywords = _parse_keywords(str(response))
            entity.properties["high_level_keywords"] = keywords

            if self.logger:
                self.logger.log_detail(
                    PipelineStep.KEYWORD_GENERATION,
                    "entity_keywords_generated",
                    entity_name=entity.name,
                    keywords=keywords,
                )
            return entity

        if not entities:
            return 0
        await run_jobs(
            [_one(e) for e in entities],
            workers=self.keyword_num_workers,
            show_progress=True,
            desc="Generating entity keywords",
        )
        return len(entities)

    async def _generate_relation_keywords_async(
        self, relations: list[tuple[EntityNode, Relation, EntityNode]]
    ) -> int:
        async def _one(item: tuple[EntityNode, Relation, EntityNode]) -> Relation:
            subj, rel, obj = item
            prompt = RELATION_KEYWORD_PROMPT.format(
                source=subj.name,
                target=obj.name,
                relation=rel.label,
                description=rel.properties.get("relationship_description", ""),
            )
            response = await self.llm.achat([ChatMessage(role="user", content=prompt)])
            keywords = _parse_keywords(str(response))
            rel.properties["high_level_keywords"] = keywords

            if self.logger:
                self.logger.log_detail(
                    PipelineStep.KEYWORD_GENERATION,
                    "relation_keywords_generated",
                    source=subj.name,
                    target=obj.name,
                    relation=rel.label,
                    keywords=keywords,
                )
            return rel

        if not relations:
            return 0
        await run_jobs(
            [_one(r) for r in relations],
            workers=self.keyword_num_workers,
            show_progress=True,
            desc="Generating relation keywords",
        )
        return len(relations)
