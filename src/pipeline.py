"""End-to-end LightRAG pipeline orchestration."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Optional

from llama_index.core import Document, PropertyGraphIndex, Settings, StorageContext
from llama_index.core.graph_stores.types import EntityNode
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from src.config import AppConfig, get_openai_api_key
from src.entity_deduplication import EntityDeduplicator
from src.extractors.light_rag_extractor import (
    LIGHTRAG_EXTRACT_TMPL,
    LoggingLightRAGExtractor,
    parse_json_triplets,
)
from src.graph_utils import (
    entity_embed_text_from_node,
    make_relation_key,
    relation_embed_text,
)
from src.logger import PipelineLogger, PipelineStep
from src.merge.entity_relation_merger import EntityRelationMerger
from src.query_engine.light_rag_query_engine import LightRAGQueryEngine, QueryMode
from src.stores.light_rag_store import LoggingLightRAGStore


def load_store_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class LightRAGPipeline:
    """Full LightRAG flow: load → chunk → extract → merge → keywords → index → query."""

    STEPS = [
        "1. load_documents    - Load source documents",
        "2. chunking          - Text chunking (SentenceSplitter)",
        "3. entity_extraction - LLM entity/relation extraction per chunk",
        "4. entity_merge      - Merge duplicate entity descriptions (LLM)",
        "5. relation_merge    - Merge duplicate relation descriptions (LLM)",
        "6. entity_deduplication - Synonym entity merge (normalization + embedding similarity)",
        "7. keyword_generation- Generate high-level keywords for entities/relations",
        "8. graph_index       - Build PropertyGraphIndex knowledge graph",
        "9. embedding_index   - Build entity/relation embedding caches",
        "10. persist          - Persist index and graph data",
    ]

    def __init__(self, config: AppConfig, run_id: str | None = None):
        self.config = config
        self.logger = PipelineLogger(config.logs_path, run_id=run_id)
        self._index: Optional[PropertyGraphIndex] = None
        self._graph_store: Optional[LoggingLightRAGStore] = None
        self._llm: Optional[OpenAI] = None
        self._entity_embeddings: dict[str, list[float]] = {}
        self._relation_embeddings: dict[str, list[float]] = {}
        self._entity_alias_map: dict[str, str] = {}
        self._dedup_entity_embeddings: dict[str, list[float]] = {}

    def _refresh_index_after_graph_changes(
        self, canonical_map: dict[str, str] | None = None
    ) -> None:
        if not self._index or not self._graph_store:
            return
        if canonical_map:
            self._prune_vector_store_aliases(canonical_map)
        storage_context = self._index.storage_context
        self._index = PropertyGraphIndex.from_existing(
            property_graph_store=self._graph_store,
            storage_context=storage_context,
        )

    def _cleanup_empty_index_files(self, index_dir: Path) -> None:
        empty_patterns = (
            ("graph_store.json", {"graph_dict": {}}),
            (
                "image__vector_store.json",
                {"embedding_dict": {}, "text_id_to_ref_doc_id": {}, "metadata_dict": {}},
            ),
        )
        for filename, empty_content in empty_patterns:
            path = index_dir / filename
            if not path.exists():
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    if json.load(f) == empty_content:
                        path.unlink()
            except (json.JSONDecodeError, OSError):
                pass

    def _prune_vector_store_aliases(self, canonical_map: dict[str, str]) -> None:
        if not self._index or not canonical_map:
            return
        vector_store = self._index.vector_store
        for alias, canonical in canonical_map.items():
            if alias == canonical:
                continue
            try:
                vector_store.delete(alias)
            except Exception:
                pass

    def _collect_alias_map(self) -> dict[str, str]:
        alias_map: dict[str, str] = {}
        if not self._graph_store:
            return alias_map
        for node in self._graph_store.graph.nodes.values():
            if isinstance(node, EntityNode):
                for alias in node.properties.get("merged_from", []):
                    alias_map[alias] = node.name
        return alias_map

    def _setup_llm(self) -> None:
        import os

        api_key = get_openai_api_key()
        api_base = os.getenv("OPENAI_API_BASE")
        llm_kwargs: dict = {
            "model": self.config.llm.model,
            "temperature": self.config.llm.temperature,
            "api_key": api_key,
        }
        embed_kwargs: dict = {
            "model": self.config.embedding.model,
            "api_key": api_key,
        }
        if api_base:
            llm_kwargs["api_base"] = api_base
            embed_kwargs["api_base"] = api_base

        self._llm = OpenAI(**llm_kwargs)
        embed_model = OpenAIEmbedding(**embed_kwargs)
        Settings.llm = self._llm
        Settings.embed_model = embed_model

    def load_documents(self, data_dir: Path | None = None) -> list[Document]:
        self.logger.log_step_start(PipelineStep.LOAD_DOCUMENTS)
        data_path = data_dir or self.config.data_path
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory not found: {data_path}")

        reader = SimpleDirectoryReader(
            input_dir=str(data_path),
            required_exts=[".txt", ".md", ".pdf"],
            recursive=True,
        )
        documents = reader.load_data()

        for doc in documents:
            self.logger.log_detail(
                PipelineStep.LOAD_DOCUMENTS,
                "document_loaded",
                file_path=doc.metadata.get("file_path", "unknown"),
                text_length=len(doc.text),
            )

        self.logger.log_step_end(
            PipelineStep.LOAD_DOCUMENTS,
            document_count=len(documents),
            total_chars=sum(len(d.text) for d in documents),
        )
        return documents

    def chunk_documents(self, documents: list[Document]):
        self.logger.log_step_start(
            PipelineStep.CHUNKING,
            chunk_size=self.config.chunking.chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
        )

        splitter = SentenceSplitter(
            chunk_size=self.config.chunking.chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
        )
        nodes = splitter.get_nodes_from_documents(documents)

        for i, node in enumerate(nodes):
            self.logger.log_detail(
                PipelineStep.CHUNKING,
                "chunk_created",
                chunk_index=i,
                node_id=node.node_id,
                text_length=len(node.get_content()),
                text_preview=node.get_content()[:150],
            )

        self.logger.log_step_end(PipelineStep.CHUNKING, chunk_count=len(nodes))
        return nodes

    def build_index(self, nodes) -> PropertyGraphIndex:
        self.logger.log_step_start(PipelineStep.ENTITY_EXTRACTION)
        self.logger.log_info(
            f"Starting entity/relation extraction for {len(nodes)} chunks, "
            f"max_paths_per_chunk={self.config.extraction.max_paths_per_chunk}"
        )

        kg_extractor = LoggingLightRAGExtractor(
            llm=self._llm,
            extract_prompt=LIGHTRAG_EXTRACT_TMPL,
            parse_fn=parse_json_triplets,
            max_paths_per_chunk=self.config.extraction.max_paths_per_chunk,
            num_workers=self.config.extraction.num_workers,
            pipeline_logger=self.logger,
        )

        self._graph_store = LoggingLightRAGStore(
            llm=self._llm,
            pipeline_logger=self.logger,
        )

        self.logger.log_step_start(PipelineStep.GRAPH_INDEX)
        self._index = PropertyGraphIndex(
            nodes=nodes,
            kg_extractors=[kg_extractor],
            property_graph_store=self._graph_store,
            show_progress=True,
        )

        canonical_map: dict[str, str] = {}
        merge_stats: dict = {}

        if self.config.merge.enabled:
            merger = EntityRelationMerger(
                llm=self._llm,
                pipeline_logger=self.logger,
                merge_num_workers=self.config.merge.num_workers,
                keyword_num_workers=self.config.keyword.num_workers,
                keyword_enabled=self.config.keyword.enabled,
            )
            merge_stats = merger.merge_graph(self._graph_store.graph)
            self._refresh_index_after_graph_changes()
        else:
            merger = None
            self.logger.log_info("Entity/relation LLM merge disabled")

        if self.config.deduplication.enabled:
            deduplicator = EntityDeduplicator(
                embed_model=Settings.embed_model,
                similarity_threshold=self.config.deduplication.similarity_threshold,
                prefix_min_similarity=self.config.deduplication.prefix_min_similarity,
                pipeline_logger=self.logger,
            )
            canonical_map = deduplicator.deduplicate(self._graph_store.graph)
            self._dedup_entity_embeddings = deduplicator.entity_embeddings
            self._refresh_index_after_graph_changes(canonical_map)

        if merger and self.config.keyword.enabled:
            kw_stats = merger.generate_keywords(self._graph_store.graph)
            merge_stats.update(kw_stats)
            self._graph_store.collect_keywords()
        elif merger and not self.config.keyword.enabled:
            self.logger.log_info("Keyword generation disabled")

        self._entity_alias_map = self._collect_alias_map()
        if canonical_map:
            merged_aliases = sum(
                1 for alias, canonical in canonical_map.items() if alias != canonical
            )
            for alias, canonical in canonical_map.items():
                if alias != canonical:
                    self._entity_alias_map[alias] = canonical
        else:
            merged_aliases = 0

        triplets = self._graph_store.graph.get_triplets()
        entity_names = set()
        relations = []
        for e1, rel, e2 in triplets:
            if isinstance(e1, EntityNode):
                entity_names.add(e1.name)
            if isinstance(e2, EntityNode):
                entity_names.add(e2.name)
            relations.append(
                {
                    "source": rel.source_id,
                    "target": rel.target_id,
                    "relation": rel.label,
                }
            )

        self.logger.log_step_end(
            PipelineStep.ENTITY_EXTRACTION,
            total_entities=len(entity_names),
            total_relations=len(relations),
            entities=sorted(entity_names)[:100],
        )
        self.logger.log_step_end(
            PipelineStep.GRAPH_INDEX,
            triplet_count=len(triplets),
            entity_count=len(entity_names),
            relation_count=len(relations),
            dedup_merged_aliases=merged_aliases,
            alias_count=len(self._entity_alias_map),
            **merge_stats,
        )
        return self._index

    def build_embeddings(self) -> dict:
        self.logger.log_step_start(PipelineStep.EMBEDDING_INDEX)
        if not self._graph_store:
            return {}

        embed_model = Settings.embed_model
        entities = [
            n
            for n in self._graph_store.graph.nodes.values()
            if isinstance(n, EntityNode)
        ]

        entity_names = [e.name for e in entities]
        missing_names = [
            n for n in entity_names if n not in self._dedup_entity_embeddings
        ]
        missing_texts = [
            entity_embed_text_from_node(e)
            for e in entities
            if e.name in missing_names
        ]

        self._entity_embeddings = dict(self._dedup_entity_embeddings)
        if missing_texts:
            missing_vectors = embed_model.get_text_embedding_batch(missing_texts)
            for name, vector in zip(missing_names, missing_vectors):
                self._entity_embeddings[name] = vector

        for name in entity_names:
            if name in self._entity_embeddings:
                text = entity_embed_text_from_node(
                    next(e for e in entities if e.name == name)
                )
                self.logger.log_detail(
                    PipelineStep.EMBEDDING_INDEX,
                    "entity_embedding_created",
                    entity_name=name,
                    text_preview=text[:120],
                    reused_from_dedup=name in self._dedup_entity_embeddings,
                )

        seen: set[str] = set()
        rel_keys: list[str] = []
        rel_texts: list[str] = []
        for subj, rel, obj in self._graph_store.graph.get_triplets():
            if not isinstance(subj, EntityNode) or not isinstance(obj, EntityNode):
                continue
            key = make_relation_key(subj.name, rel.label, obj.name)
            if key in seen:
                continue
            seen.add(key)
            rel_keys.append(key)
            rel_texts.append(
                relation_embed_text(
                    subj.name,
                    obj.name,
                    rel.label,
                    rel.properties.get("relationship_description", ""),
                    rel.properties.get("high_level_keywords", ""),
                )
            )

        if rel_texts:
            rel_vectors = embed_model.get_text_embedding_batch(rel_texts)
            self._relation_embeddings = dict(zip(rel_keys, rel_vectors))
            for key, text in zip(rel_keys, rel_texts):
                self.logger.log_detail(
                    PipelineStep.EMBEDDING_INDEX,
                    "relation_embedding_created",
                    relation_key=key,
                    text_preview=text[:120],
                )

        self.logger.log_step_end(
            PipelineStep.EMBEDDING_INDEX,
            entity_embedding_count=len(self._entity_embeddings),
            relation_embedding_count=len(self._relation_embeddings),
        )
        return {
            "entity_embeddings": len(self._entity_embeddings),
            "relation_embeddings": len(self._relation_embeddings),
        }

    def persist(self) -> Path:
        self.logger.log_step_start(PipelineStep.PERSIST)
        out = self.config.output_path
        out.mkdir(parents=True, exist_ok=True)

        index_dir = out / "index"
        if self._index:
            self._index.storage_context.persist(persist_dir=str(index_dir))
            self._cleanup_empty_index_files(index_dir)

        if self._graph_store:
            keyword_data = self._graph_store.collect_keywords()
            store_data = {
                "entity_keywords": keyword_data.get("entity_keywords", {}),
                "relation_keywords": keyword_data.get("relation_keywords", {}),
                "build_run_id": self.logger.run_id,
            }
            if self._entity_alias_map:
                store_data["entity_alias_map"] = self._entity_alias_map

            with open(out / "lightrag_store.json", "w", encoding="utf-8") as f:
                json.dump(store_data, f, ensure_ascii=False, indent=2)

            if self._entity_embeddings:
                with open(out / "entity_embeddings.json", "w", encoding="utf-8") as f:
                    json.dump(self._entity_embeddings, f)

            if self._relation_embeddings:
                with open(out / "relation_embeddings.json", "w", encoding="utf-8") as f:
                    json.dump(self._relation_embeddings, f)

            with open(out / "graph_store.pkl", "wb") as f:
                pickle.dump(self._graph_store, f)

        self.logger.log_step_end(PipelineStep.PERSIST, output_dir=str(out))
        return out

    def run_build(self, data_dir: Path | None = None) -> PropertyGraphIndex:
        self.logger.log_step_start(PipelineStep.INIT)
        self.logger.log_info("LightRAG Pipeline steps:")
        for step in self.STEPS:
            self.logger.log_info(f"  {step}")
        self.logger.log_step_end(PipelineStep.INIT)

        self._setup_llm()
        documents = self.load_documents(data_dir)
        nodes = self.chunk_documents(documents)
        index = self.build_index(nodes)
        self.build_embeddings()
        self.persist()
        self.logger.save_summary()
        return index

    def get_query_engine(self, mode: str | None = None) -> LightRAGQueryEngine:
        if not self._index or not self._graph_store or not self._llm:
            raise RuntimeError("Run the build pipeline first")

        qcfg = self.config.query
        resolved_mode = QueryMode((mode or qcfg.default_mode).lower())

        entity_embeddings = self._entity_embeddings
        relation_embeddings = self._relation_embeddings

        if not entity_embeddings:
            emb_path = self.config.output_path / "entity_embeddings.json"
            if emb_path.exists():
                with open(emb_path, encoding="utf-8") as f:
                    entity_embeddings = json.load(f)

        if not relation_embeddings:
            emb_path = self.config.output_path / "relation_embeddings.json"
            if emb_path.exists():
                with open(emb_path, encoding="utf-8") as f:
                    relation_embeddings = json.load(f)

        return LightRAGQueryEngine(
            graph_store=self._graph_store,
            index=self._index,
            llm=self._llm,
            query_config=qcfg,
            mode=resolved_mode,
            pipeline_logger=self.logger,
            entity_alias_map=self._entity_alias_map,
            entity_embeddings=entity_embeddings,
            relation_embeddings=relation_embeddings,
        )

    @classmethod
    def load_from_disk(
        cls, config: AppConfig, run_id: str | None = None
    ) -> "LightRAGPipeline":
        pipeline = cls(config, run_id=run_id)
        pipeline._setup_llm()

        out = config.output_path
        pkl_path = out / "graph_store.pkl"
        index_path = out / "index"
        json_path = out / "lightrag_store.json"

        if not pkl_path.exists():
            raise FileNotFoundError(
                f"Built index not found: {pkl_path}. Run `python main.py build` first."
            )
        if not index_path.exists():
            raise FileNotFoundError(
                f"Index directory not found: {index_path}. Run `python main.py build` first."
            )

        try:
            with open(pkl_path, "rb") as f:
                pipeline._graph_store = pickle.load(f)
        except (pickle.UnpicklingError, EOFError) as exc:
            raise RuntimeError(
                f"Failed to load graph store from {pkl_path}. Re-run build. ({exc})"
            ) from exc

        pipeline._graph_store.attach_runtime(
            llm=pipeline._llm,
            pipeline_logger=pipeline.logger,
        )

        metadata = load_store_metadata(json_path)
        if metadata:
            pipeline._graph_store.hydrate_from_metadata(metadata)
            pipeline._graph_store.apply_keywords_from_metadata()
            pipeline._entity_alias_map = metadata.get("entity_alias_map", {})

        for node in pipeline._graph_store.graph.nodes.values():
            if isinstance(node, EntityNode):
                for alias in node.properties.get("merged_from", []):
                    pipeline._entity_alias_map.setdefault(alias, node.name)

        emb_path = out / "entity_embeddings.json"
        if emb_path.exists():
            with open(emb_path, encoding="utf-8") as f:
                pipeline._entity_embeddings = json.load(f)

        rel_emb_path = out / "relation_embeddings.json"
        if rel_emb_path.exists():
            with open(rel_emb_path, encoding="utf-8") as f:
                pipeline._relation_embeddings = json.load(f)

        storage_context = StorageContext.from_defaults(persist_dir=str(index_path))
        pipeline._index = PropertyGraphIndex.from_existing(
            property_graph_store=pipeline._graph_store,
            storage_context=storage_context,
        )
        return pipeline
