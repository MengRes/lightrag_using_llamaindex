"""NetworkX + PyVis visualization for LightRAG entity-relation graphs."""

from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Optional

import networkx as nx
from llama_index.core.graph_stores.types import EntityNode

TYPE_COLORS = [
    "#4363d8", "#e6194b", "#3cb44b", "#ffe119", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#008080",
    "#e6beff", "#9a6324", "#fffac8", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#808080", "#6699cc",
]

COMPONENT_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
]


def build_full_entity_graph(property_graph) -> nx.Graph:
    """Build NetworkX graph including orphan entities and relation metadata."""
    G = nx.Graph()

    for node in property_graph.nodes.values():
        if not isinstance(node, EntityNode):
            continue
        G.add_node(
            node.name,
            label=node.name,
            entity_type=node.label or "Entity",
            description=(node.properties.get("entity_description", "") or "")[:300],
            keywords=node.properties.get("high_level_keywords", ""),
            merged_from=node.properties.get("merged_from", []),
        )

    seen_edges: set[tuple[str, str, str]] = set()
    for subj, rel, obj in property_graph.get_triplets():
        if not isinstance(subj, EntityNode) or not isinstance(obj, EntityNode):
            continue

        for entity in (subj, obj):
            if entity.name not in G:
                G.add_node(
                    entity.name,
                    label=entity.name,
                    entity_type=entity.label or "Entity",
                    description=(entity.properties.get("entity_description", "") or "")[:300],
                    keywords=entity.properties.get("high_level_keywords", ""),
                    merged_from=entity.properties.get("merged_from", []),
                )

        edge_key = (subj.name, rel.label, obj.name)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)

        G.add_edge(
            subj.name,
            obj.name,
            relation=rel.label,
            description=(rel.properties.get("relationship_description", "") or "")[:120],
            keywords=rel.properties.get("high_level_keywords", ""),
        )

    return G


def _color_palette(mode: str) -> list[str]:
    return COMPONENT_COLORS if mode == "component" else TYPE_COLORS


def _node_color_map(G: nx.Graph, color_by: str) -> dict[str, str]:
    palette = _color_palette(color_by)
    colors: dict[str, str] = {}

    if color_by == "component":
        for i, component in enumerate(nx.connected_components(G)):
            color = palette[i % len(palette)]
            for node in component:
                colors[node] = color
        for node in G.nodes:
            colors.setdefault(node, "#cccccc")
        return colors

    types = sorted({G.nodes[n].get("entity_type", "Entity") for n in G.nodes})
    type_to_color = {t: palette[i % len(palette)] for i, t in enumerate(types)}
    for node in G.nodes:
        entity_type = G.nodes[node].get("entity_type", "Entity")
        colors[node] = type_to_color.get(entity_type, "#cccccc")
    return colors


def _node_size(G: nx.Graph, node_id: str) -> int:
    degree = G.degree(node_id)
    return min(36, 12 + degree * 3)


def render_pyvis_html(
    G: nx.Graph,
    output_path: Path,
    title: str,
    color_by: str = "type",
    alias_map: Optional[dict[str, str]] = None,
    height: str = "850px",
    width: str = "100%",
) -> Path:
    from pyvis.network import Network

    net = Network(
        height=height,
        width=width,
        directed=False,
        notebook=False,
        bgcolor="#ffffff",
        font_color="#333333",
    )
    net.barnes_hut(
        gravity=-8000,
        central_gravity=0.3,
        spring_length=140,
        spring_strength=0.04,
    )

    node_colors = _node_color_map(G, color_by)

    for node_id, data in G.nodes(data=True):
        label = data.get("label", node_id)
        entity_type = data.get("entity_type", "Entity")
        description = data.get("description", "")
        keywords = data.get("keywords", "")
        merged_from = data.get("merged_from", [])
        degree = G.degree(node_id)

        lines = [label, f"Type: {entity_type}", f"Degree: {degree}"]
        if description:
            lines.append(f"Description: {description[:200]}")
        if keywords:
            lines.append(f"Keywords: {keywords[:120]}")
        if merged_from:
            lines.append(f"Merged from: {', '.join(merged_from[:5])}")
        if alias_map:
            aliases = [a for a, c in alias_map.items() if c == node_id]
            if aliases:
                lines.append(f"Aliases: {', '.join(aliases[:5])}")
        node_title = "\n".join(lines)

        display_label = label if len(label) <= 22 else label[:20] + "…"
        net.add_node(
            node_id,
            label=display_label,
            title=node_title,
            color=node_colors.get(node_id, "#cccccc"),
            size=_node_size(G, node_id),
        )

    for u, v, data in G.edges(data=True):
        rel = data.get("relation", "")
        desc = data.get("description", "")
        kw = data.get("keywords", "")
        edge_title = rel
        if desc:
            edge_title += f"\n{desc}"
        if kw:
            edge_title += f"\nKeywords: {kw[:80]}"
        net.add_edge(
            u,
            v,
            title=edge_title,
            label=rel[:18] if rel else "",
        )

    net.set_options(
        """
    {
      "nodes": {"font": {"size": 12}},
      "edges": {
        "font": {"size": 9, "align": "middle"},
        "smooth": {"type": "continuous"}
      },
      "physics": {
        "stabilization": {"iterations": 200}
      },
      "interaction": {
        "hover": true,
        "tooltipDelay": 100
      }
    }
    """
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    html = net.generate_html(notebook=False)

    color_label = "entity type" if color_by == "type" else "connected component"
    header = (
        f"<h2 style='font-family:sans-serif;padding:12px'>{title}</h2>\n"
        f"<p style='font-family:sans-serif;padding:0 12px;color:#666'>"
        f"Nodes {G.number_of_nodes()} · Edges {G.number_of_edges()} · "
        f"Colored by {color_label} · Drag to pan · Scroll to zoom · Hover for details"
        f"</p>\n"
    )
    html = html.replace("<body>", f"<body>\n{header}", 1)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def render_matplotlib_png(
    G: nx.Graph,
    output_path: Path,
    title: str,
    color_by: str = "type",
) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(18, 14))
    pos = nx.spring_layout(G, k=1.8, seed=42, iterations=60)
    node_colors = [_node_color_map(G, color_by).get(n, "#cccccc") for n in G.nodes()]
    sizes = [_node_size(G, n) * 8 for n in G.nodes()]
    labels = {n: (G.nodes[n].get("label", n)[:14]) for n in G.nodes()}

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=sizes, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.35, ax=ax)
    nx.draw_networkx_labels(G, pos, labels, font_size=6, ax=ax)

    edge_labels = {
        (u, v): (d.get("relation", "")[:10])
        for u, v, d in G.edges(data=True)
        if d.get("relation")
    }
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=5, ax=ax)

    ax.set_title(title, fontsize=14)
    ax.axis("off")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def graph_stats(G: nx.Graph, alias_map: dict[str, str]) -> dict:
    type_counts = Counter(
        G.nodes[n].get("entity_type", "Entity") for n in G.nodes
    )
    components = list(nx.connected_components(G))
    top_degree = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:15]

    return {
        "node_count": G.number_of_nodes(),
        "edge_count": G.number_of_edges(),
        "orphan_nodes": [
            n for n in G.nodes if G.degree(n) == 0
        ],
        "connected_components": len(components),
        "largest_component_size": max((len(c) for c in components), default=0),
        "entity_type_counts": dict(type_counts.most_common()),
        "top_degree_entities": [
            {"name": name, "degree": deg} for name, deg in top_degree
        ],
        "alias_count": len(alias_map),
        "aliases": alias_map,
    }


class GraphVisualizer:
    """Load LightRAG graph from built output and generate visualizations."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self._graph_store = None
        self._alias_map: dict[str, str] = {}

    def load(self) -> "GraphVisualizer":
        pkl = self.output_dir / "graph_store.pkl"
        if not pkl.exists():
            raise FileNotFoundError(
                f"Not found: {pkl}. Run `python main.py build` first."
            )
        with open(pkl, "rb") as f:
            self._graph_store = pickle.load(f)

        meta_path = self.output_dir / "lightrag_store.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            self._alias_map = meta.get("entity_alias_map", {})

        for node in self._graph_store.graph.nodes.values():
            if isinstance(node, EntityNode):
                for alias in node.properties.get("merged_from", []):
                    self._alias_map.setdefault(alias, node.name)

        return self

    @property
    def entity_graph(self) -> nx.Graph:
        if not self._graph_store:
            raise RuntimeError("Call load() first")
        return build_full_entity_graph(self._graph_store.graph)

    def visualize(
        self,
        viz_dir: Optional[Path] = None,
        fmt: str = "html",
        color_by: str = "type",
    ) -> dict[str, Path]:
        """
        Generate entity-relation graph visualizations.

        Args:
            fmt: html (interactive PyVis) or png (static matplotlib)
            color_by: type (entity type) or component (connected component)
        """
        if color_by not in ("type", "component"):
            raise ValueError("color_by must be 'type' or 'component'")

        viz_dir = viz_dir or (self.output_dir / "viz")
        G = self.entity_graph
        outputs: dict[str, Path] = {}

        ext = "html" if fmt == "html" else "png"
        color_suffix = "by_type" if color_by == "type" else "by_component"
        graph_path = viz_dir / f"knowledge_graph_{color_suffix}.{ext}"

        title = "LightRAG Knowledge Graph (Entity-Relation)"
        if fmt == "html":
            render_pyvis_html(
                G,
                graph_path,
                title,
                color_by=color_by,
                alias_map=self._alias_map,
            )
        else:
            render_matplotlib_png(G, graph_path, title, color_by=color_by)

        outputs[f"knowledge_graph_{color_suffix}"] = graph_path

        stats_path = viz_dir / "graph_stats.json"
        stats = graph_stats(G, self._alias_map)
        stats["color_by"] = color_by
        stats["build_run_id"] = None
        meta_path = self.output_dir / "lightrag_store.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                stats["build_run_id"] = json.load(f).get("build_run_id")

        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        outputs["graph_stats"] = stats_path

        return outputs
