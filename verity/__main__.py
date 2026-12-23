"""Command line: ``python -m verity --help``."""
from __future__ import annotations

import argparse
import json
import sys

from rich.console import Console
from rich.table import Table

from .backtest import CONSTRUCTIONS, BacktestConfig
from .data import load_csv, load_yahoo, synthetic_market
from .engine import Engine
from .research import autopilot, calibrate

con = Console()
MARK = {"pass": "[green]PASS[/]", "fail": "[red]FAIL[/]", "skipped": "[dim]SKIP[/]"}
TONE = {"supported": "bold green", "fragile": "bold yellow", "rejected": "bold red"}


def show_dataset(d: dict) -> None:
    a, h = d["audit"], d["holdout"]
    con.print(f"[bold]{d['name']}[/]  id [cyan]{d['id']}[/]  {a['assets']} assets, "
              f"{a['observations']} development days from {a['start']}")
    con.print(f"Holdout sealed from {h['starts']} to {h['ends']}. Looks so far: {h['looks']}.")
    for i in a["issues"]:
        con.print(f"  [{'red' if i['severity'] == 'error' else 'yellow'}]{i['severity']}[/] {i['detail']}")


def show_metrics(r: dict) -> None:
    m = r["metrics"]
    con.print(f"\n[bold]{r['signal']}[/]", highlight=False)
    con.print(f"Net Sharpe [bold]{m['sharpe']:.2f}[/] (gross {m['gross_sharpe']:.2f}), CAGR {m['cagr']:.1%}, "
              f"max drawdown {m['max_drawdown']:.1%}, turnover {m['annual_turnover']:.0f}x a year")
    con.print(f"Trial {r['trials_so_far']} on this dataset. Luck alone would reach about {r['luck_hurdle']:.2f}.")


def show_report(r: dict) -> None:
    show_metrics(r)
    t = Table(show_lines=False, box=None, pad_edge=False)
    for c in ("", "Test", "Finding"):
        t.add_column(c, overflow="fold")
    for g in r["gates"]:
        t.add_row(MARK[g["status"]], g["title"] + (" *" if g["critical"] else ""), g["summary"])
    con.print(t)
    v = r["verdict"]
    con.print(f"\n[{TONE[v['label']]}]{v['label'].upper()}[/] {v['text']}   [dim]* critical test[/]")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="verity", description="Evidence-first analytics for financial AI.")
    p.add_argument("--home", help="Where datasets and the trial ledger live (default .verity)")
    p.add_argument("--json", action="store_true", help="Print raw JSON")
    sub = p.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="Run the full search on a noise market and on one with a real edge")
    demo.add_argument("--budget", type=int, default=30)
    imp = sub.add_parser("import", help="Add a dataset")
    src = imp.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="Path to a wide or long CSV")
    src.add_argument("--yahoo", nargs="+", metavar="SYMBOL", help="Download with yfinance")
    src.add_argument("--synthetic", type=float, metavar="EDGE", help="Simulated market (0 = no edge)")
    imp.add_argument("--start", default="2010-01-01")
    imp.add_argument("--name")
    imp.add_argument("--seed", type=int, default=7)
    sub.add_parser("datasets", help="List datasets")
    for name, text in (("evaluate", "Backtest one alpha (counts as a trial)"),
                       ("gauntlet", "Full evidence review of one alpha")):
        s = sub.add_parser(name, help=text)
        s.add_argument("dataset")
        s.add_argument("expression")
        s.add_argument("--construction", choices=CONSTRUCTIONS, default="long_short")
        s.add_argument("--rebalance", type=int, default=5)
        s.add_argument("--cost-bps", type=float, default=5.0)
    s = sub.add_parser("research", help="Autonomous search, then review the winner (no API key)")
    s.add_argument("dataset")
    s.add_argument("--budget", type=int, default=40)
    for name, text in (("leaderboard", "All trials on a dataset"), ("risk", "Risk report, equal weight"),
                       ("allocate", "Compare portfolio allocators")):
        sub.add_parser(name, help=text).add_argument("dataset")
    s = sub.add_parser("calibrate", help="Measure the engine's own false-discovery rate")
    s.add_argument("--markets", type=int, default=40)
    s.add_argument("--budget", type=int, default=30)
    s.add_argument("--edge", type=float, default=0.0)
    sub.add_parser("mcp", help="Serve tools to Claude over MCP (stdio)")
    return p


def run(args: argparse.Namespace) -> None:
    if args.cmd == "mcp":
        from .mcp_server import build_server
        build_server(Engine(args.home)).run()
        return
    if args.cmd == "calibrate":
        con.print_json(data=calibrate(args.markets, args.budget, args.edge))
        return
    eng = Engine(args.home)

    def out(data: dict, human) -> None:
        print(json.dumps(data, indent=2)) if args.json else human(data)

    if args.cmd == "demo":
        for title, edge in (("A market with nothing to find", 0.0), ("A market with a real, hidden edge", 0.1)):
            con.rule(title)
            d = eng.add_dataset(synthetic_market(edge=edge, seed=7))
            show_dataset(d)
            show_report(autopilot(eng, d["id"], args.budget)["report"])
    elif args.cmd == "import":
        if args.csv:
            panel = load_csv(args.csv, args.name or args.csv.rsplit("/", 1)[-1])
        elif args.yahoo:
            panel = load_yahoo(args.yahoo, args.start, name=args.name or "yahoo")
        else:
            panel = synthetic_market(edge=args.synthetic, seed=args.seed, name=args.name)
        out(eng.add_dataset(panel), show_dataset)
    elif args.cmd == "datasets":
        out(eng.datasets(), lambda ds: [con.print(f"[cyan]{d['id']}[/]  {d['name']}  {d['assets']} assets, "
                                                  f"{d['trials']} trials") for d in ds] or con.print("None yet."))
    elif args.cmd in ("evaluate", "gauntlet"):
        cfg = BacktestConfig(construction=args.construction, rebalance=args.rebalance, cost_bps=args.cost_bps)
        if args.cmd == "evaluate":
            out(eng.evaluate(args.dataset, args.expression, cfg), show_metrics)
        else:
            out(eng.run_gauntlet(args.dataset, args.expression, cfg), show_report)
    elif args.cmd == "research":
        out(autopilot(eng, args.dataset, args.budget), lambda r: show_report(r["report"]))
    elif args.cmd == "leaderboard":
        def board(d: dict) -> None:
            t = Table("Sharpe", "Signal", "Holdout", title=f"{d['total']} trials, luck hurdle {d['luck_hurdle']:.2f}")
            for r in d["trials"][:25]:
                h = r["holdout_sharpe"]
                t.add_row(f"{r['sharpe']:.2f}", r["signal"], "sealed" if h is None else f"{h:.2f}")
            con.print(t)
        out(eng.leaderboard(args.dataset), board)
    elif args.cmd == "risk":
        def rep(d: dict) -> None:
            t = Table("Model", "1-day VaR", "Expected shortfall", title=f"Equal weight, {d['level']:.0%}")
            for k, v in d["var"].items():
                t.add_row(k, f"{v['var']:.2%}", "-" if v["es"] is None else f"{v['es']:.2%}")
            con.print(t)
            for k, v in d["var_backtest"]["models"].items():
                con.print(f"  {k}: {v['breaches']} breaches, {v['expected']:.0f} expected, "
                          f"{'adequate' if v['adequate'] else '[red]not reliable[/]'}")
        out(eng.risk_report(args.dataset), rep)
    elif args.cmd == "allocate":
        def alloc(d: dict) -> None:
            t = Table("Method", "Sharpe", "Volatility", "Max drawdown", "Turnover")
            for r in d["rows"]:
                m = r["metrics"]
                t.add_row(r["method"], f"{m['sharpe']:.2f}", f"{m['volatility']:.1%}", f"{m['max_drawdown']:.1%}",
                          f"{r['annual_turnover']:.1f}x")
            con.print(t)
        out(eng.compare_allocators(args.dataset), alloc)


def main() -> None:
    try:
        run(parser().parse_args())
    except (ValueError, FileNotFoundError) as exc:
        con.print(f"[red]Error:[/] {exc}")
        sys.exit(2)


if __name__ == "__main__":
    main()
