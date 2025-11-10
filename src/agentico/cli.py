"""
Command-line entry-point for the Agentic Web Researcher.
"""

from __future__ import annotations

import argparse

from rich import print

from agentico.agent import AgentState, run_agent


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="LangGraph + Databricks FM agentic web search (CLI mode)")
    parser.add_argument("--model", default="meta-llama-3-1-70b-instruct", help="Databricks chat model name")
    parser.add_argument(
        "--embed-model",
        default="bge-large-en-v1.5",
        help="Databricks embedding model name",
    )
    parser.add_argument("--question", required=True, help="User question to research")
    parser.add_argument("--max-iters", type=int, default=2, help="Max reflect cycles (>=1)")
    args = parser.parse_args()

    def log_event(snap: AgentState) -> None:
        if snap.plan and not snap.results:
            print(f"[bold]Plan:[/bold] {snap.plan}")
        elif snap.results and not snap.pages:
            print(f"[bold]Search hits:[/bold] {len(snap.results)}")
        elif snap.pages and not snap.chunks:
            print(f"[bold]Fetched pages:[/bold] {len(snap.pages)}")
        elif snap.answer and snap.iter == 0:
            print("[bold]Draft answer produced.[/bold]")

    result = run_agent(
        question=args.question,
        model=args.model,
        embed_model=args.embed_model,
        max_iters=max(1, args.max_iters),
        on_event=log_event,
    )

    print(f"\n[bold green]ANSWER (iterations: {result.iterations})[/bold green]\n{result.answer}")
    if result.plan:
        print("\n[bold]Plan[/bold]")
        for i, step in enumerate(result.plan, 1):
            print(f"{i}. {step}")
    if result.sources:
        print("\n[bold]Collected Sources:[/bold]")
        for i, url in enumerate(result.sources, 1):
            print(f"{i}. {url}")


def main() -> None:  # pragma: no cover - CLI wrapper
    run_cli()


if __name__ == "__main__":  # pragma: no cover
    main()
