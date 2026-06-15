#!/usr/bin/env python3
"""LightRAG CLI entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.pipeline import LightRAGPipeline
from src.visualization.graph_visualizer import GraphVisualizer


def cmd_build(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    pipeline = LightRAGPipeline(config, run_id=args.run_id)
    data_dir = Path(args.data_dir) if args.data_dir else None
    pipeline.run_build(data_dir=data_dir)
    print(f"\nBuild complete. Log: {pipeline.logger.jsonl_path}")
    print(f"  Summary: {pipeline.logger.summary_path}")
    print(f"  Output: {config.output_path}")


def cmd_query(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    pipeline = LightRAGPipeline.load_from_disk(config)
    engine = pipeline.get_query_engine(mode=args.mode)
    response = engine.query(args.question)
    print("\n" + "=" * 60)
    print("Question:", args.question)
    print("Mode:", args.mode or config.query.default_mode)
    print("-" * 60)
    print("Answer:", str(response))
    print("=" * 60)


def cmd_steps(_: argparse.Namespace) -> None:
    print("LightRAG Pipeline steps:\n")
    for step in LightRAGPipeline.STEPS:
        print(f"  {step}")
    print("\nQuery modes:")
    print("  naive   - Vector search on text chunks only")
    print("  local   - Low-level keyword → entity retrieval + 1-hop expansion")
    print("  global  - High-level keyword → relation retrieval")
    print("  hybrid  - Combine local + global retrieval (default)")
    print("  mix     - Hybrid + additional vector chunk retrieval")


def cmd_visualize(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    viz = GraphVisualizer(config.output_path).load()
    outputs = viz.visualize(fmt=args.format, color_by=args.color_by)
    print("\nVisualization generated:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")
    if args.format == "html":
        print("\nOpen the HTML file in a browser (drag, zoom, hover for entity/relation details).")


def cmd_logs(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    logs_dir = config.logs_path
    if not logs_dir.exists():
        print("No logs found.")
        return

    log_files = sorted(logs_dir.glob("lightrag_*.jsonl"), reverse=True)
    if args.run_id:
        log_files = [logs_dir / f"lightrag_{args.run_id}.jsonl"]

    if not log_files:
        print("No logs found.")
        return

    log_file = log_files[0]
    print(f"Reading log: {log_file}\n")

    with open(log_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: skipping invalid log line in {log_file}", file=sys.stderr)
                continue
            if args.step and record.get("step") != args.step:
                continue
            if args.event and record.get("event") != args.event:
                continue
            print(json.dumps(record, ensure_ascii=False, indent=2))
            print("-" * 40)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LlamaIndex LightRAG — dual-level retrieval with knowledge graph"
    )
    parser.add_argument(
        "--config", default=None, help="Path to config file (default: config.yaml)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Run the full build pipeline")
    p_build.add_argument("--data-dir", default=None, help="Data directory (default: data/)")
    p_build.add_argument("--run-id", default=None, help="Custom run_id for logs")
    p_build.set_defaults(func=cmd_build)

    p_query = sub.add_parser("query", help="Query the built index")
    p_query.add_argument("question", help="Query question")
    p_query.add_argument(
        "--mode",
        choices=["naive", "local", "global", "hybrid", "mix"],
        default=None,
        help="Retrieval mode (default from config.yaml)",
    )
    p_query.set_defaults(func=cmd_query)

    p_steps = sub.add_parser("steps", help="List pipeline steps and query modes")
    p_steps.set_defaults(func=cmd_steps)

    p_logs = sub.add_parser("logs", help="Query structured logs")
    p_logs.add_argument("--run-id", default=None, help="Filter by run_id")
    p_logs.add_argument(
        "--step",
        default=None,
        help="Filter by step: chunking / entity_deduplication / entity_extraction / query, etc.",
    )
    p_logs.add_argument(
        "--event",
        default=None,
        help="Filter by event: chunk_created / hybrid_retrieval / query_keywords_extracted, etc.",
    )
    p_logs.set_defaults(func=cmd_logs)

    p_viz = sub.add_parser("visualize", help="Visualize entity-relation knowledge graph")
    p_viz.add_argument(
        "--format",
        choices=["html", "png"],
        default="html",
        help="Output format: html=interactive (PyVis), png=static (matplotlib)",
    )
    p_viz.add_argument(
        "--color-by",
        choices=["type", "component"],
        default="type",
        help="Node coloring: type=entity type, component=connected component",
    )
    p_viz.set_defaults(func=cmd_visualize)

    args = parser.parse_args()
    try:
        args.func(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
