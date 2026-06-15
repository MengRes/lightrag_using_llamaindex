"""LightRAG graph store with merge and keyword support."""

from __future__ import annotations

from typing import Optional

from llama_index.core.graph_stores import SimplePropertyGraphStore
from llama_index.core.llms import LLM

from src.graph_utils import make_relation_key
from src.logger import PipelineLogger


class LoggingLightRAGStore(SimplePropertyGraphStore):
    """SimplePropertyGraphStore with LightRAG metadata and logging hooks."""

    def __init__(
        self,
        llm: LLM | None = None,
        pipeline_logger: Optional[PipelineLogger] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._llm = llm
        self._pipeline_logger = pipeline_logger
        self.entity_keywords: dict[str, str] = {}
        self.relation_keywords: dict[str, str] = {}

    def attach_runtime(
        self,
        llm: LLM | None = None,
        pipeline_logger: PipelineLogger | None = None,
    ) -> None:
        if llm is not None:
            self._llm = llm
        if pipeline_logger is not None:
            self._pipeline_logger = pipeline_logger

    def hydrate_from_metadata(self, metadata: dict) -> None:
        self.entity_keywords = metadata.get("entity_keywords", {})
        self.relation_keywords = metadata.get("relation_keywords", {})

    def collect_keywords(self) -> dict:
        """Snapshot keyword maps from graph node properties."""
        from llama_index.core.graph_stores.types import EntityNode

        entity_kw: dict[str, str] = {}
        relation_kw: dict[str, str] = {}

        for node in self.graph.nodes.values():
            if isinstance(node, EntityNode):
                kw = node.properties.get("high_level_keywords", "")
                if kw:
                    entity_kw[node.name] = kw

        seen: set[str] = set()
        for subj, rel, obj in self.graph.get_triplets():
            if not isinstance(subj, EntityNode) or not isinstance(obj, EntityNode):
                continue
            key = make_relation_key(subj.name, rel.label, obj.name)
            if key in seen:
                continue
            seen.add(key)
            kw = rel.properties.get("high_level_keywords", "")
            if kw:
                relation_kw[key] = kw

        self.entity_keywords = entity_kw
        self.relation_keywords = relation_kw
        return {"entity_keywords": entity_kw, "relation_keywords": relation_kw}

    def apply_keywords_from_metadata(self) -> None:
        """Restore keywords from persisted metadata into graph properties."""
        from llama_index.core.graph_stores.types import EntityNode

        for node in self.graph.nodes.values():
            if isinstance(node, EntityNode) and node.name in self.entity_keywords:
                node.properties["high_level_keywords"] = self.entity_keywords[node.name]

        seen: set[str] = set()
        for subj, rel, obj in self.graph.get_triplets():
            if not isinstance(subj, EntityNode) or not isinstance(obj, EntityNode):
                continue
            key = make_relation_key(subj.name, rel.label, obj.name)
            if key in seen:
                continue
            seen.add(key)
            if key in self.relation_keywords:
                rel.properties["high_level_keywords"] = self.relation_keywords[key]
