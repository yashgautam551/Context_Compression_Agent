"""
chat.py  –  Run the agent in your terminal
===========================================
Usage:
    python chat.py              # normal mode
    python chat.py --baseline   # no compression (for comparison)
    python chat.py --load       # resume saved session

Commands during chat:
    /memory   – show what the agent remembers
    /reset    – start fresh
    /save     – save session to disk
    /stats    – show compression statistics
    /quit     – exit
"""

import sys
import argparse
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule

console = Console()


def parse_args():
    p = argparse.ArgumentParser(description="Context Compression Agent – Chat")
    p.add_argument("--baseline", action="store_true",
                   help="Run without compression (for comparison)")
    p.add_argument("--load",     action="store_true",
                   help="Load previous session from session.json")
    p.add_argument("--system",   type=str, default="",
                   help="Custom system prompt (overrides default)")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Validate config ───────────────────────────────────────────────────────
    import config
    ok, errors = config.validate_config()
    if not ok:
        console.print("[red bold]Configuration errors found:[/red bold]")
        for err in errors:
            console.print(f"  ✗ {err}")
        console.print("\n[yellow]Copy .env.template → .env and fill in your API key.[/yellow]")
        sys.exit(1)

    # ── Start agent ───────────────────────────────────────────────────────────
    from agent.agent import Agent, DEFAULT_SYSTEM_PROMPT

    system = args.system if args.system else DEFAULT_SYSTEM_PROMPT
    agent = Agent(system_prompt=system, baseline_mode=args.baseline)

    if args.load:
        loaded = agent.load_session()
        if loaded:
            console.print("[green]✓ Session loaded.[/green]")
        else:
            console.print("[yellow]No saved session found – starting fresh.[/yellow]")

    # ── Welcome banner ────────────────────────────────────────────────────────
    console.print(Panel(
        "[bold cyan]Context Compression Agent[/bold cyan]\n"
        "Talk to me about anything. I remember facts across the whole conversation.\n\n"
        "[dim]Commands: /memory  /stats  /save  /reset  /quit[/dim]",
        border_style="cyan",
    ))

    # ── Chat loop ─────────────────────────────────────────────────────────────
    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        # ── Slash commands ────────────────────────────────────────────────────
        cmd = user_input.lower()

        if cmd in ("/quit", "/exit", "/q"):
            console.print("[dim]Goodbye![/dim]")
            break

        if cmd == "/memory":
            console.print(Rule("Memory Snapshot"))
            console.print(agent.get_memory_snapshot())
            agent.memory.display_table()
            continue

        if cmd == "/stats":
            console.print(Rule("Compression Stats"))
            comp = agent.compressor.get_compression_stats()
            asm  = agent.assembler.get_assembly_stats()
            mem  = agent.memory.get_compression_stats()
            console.print(f"Tool compressions:  {comp}")
            console.print(f"Assembly stats:     {asm}")
            console.print(f"Memory stats:       {mem}")
            continue

        if cmd == "/save":
            agent.save_session()
            console.print("[green]✓ Session saved to session.json[/green]")
            continue

        if cmd == "/reset":
            agent.reset()
            console.print("[yellow]Conversation reset.[/yellow]")
            continue

        if cmd == "/help":
            console.print(
                "/memory – what I remember\n"
                "/stats  – compression numbers\n"
                "/save   – save session\n"
                "/reset  – fresh start\n"
                "/quit   – exit"
            )
            continue

        # ── Normal turn ───────────────────────────────────────────────────────
        response, meta = agent.chat(user_input)

        console.print(f"\n[bold blue]Agent[/bold blue]")
        console.print(response)

        # Show a one-line status
        tc = len(meta.get("tool_calls", []))
        mode = "[red]BASELINE[/red]" if meta["mode"] == "baseline" else "[green]CCM[/green]"
        console.print(
            f"\n[dim]{mode} | Turn {meta['turn']} | "
            f"Buffer: {meta['buffer_turns']} turns | "
            f"Index: {meta['retriever_chunks']} chunks"
            + (f" | Tools: {tc}" if tc else "")
            + "[/dim]"
        )


if __name__ == "__main__":
    main()
