import { Check, ChevronDown, Lock, Minus, X } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { num, pct, type Evaluation, type Gate, type GauntletReport } from "@/lib/quant";
import { SERIES } from "./chartTheme";
import { Columns, LineChart } from "./charts";

export const Tile = ({ label, value, note }: { label: string; value: string; note?: string }) => (
    <div className="rounded-lg border border-white/10 bg-[#191919] px-4 py-3">
        <div className="text-xs text-[#9c9c9c]">{label}</div>
        <div className="mt-1 text-xl font-semibold text-[#efefef]">{value}</div>
        {note && <div className="mt-0.5 text-xs text-[#9c9c9c]">{note}</div>}
    </div>
);

const STATUS = {
    pass: { icon: Check, text: "Pass", className: "bg-[#0aac23]/15 text-[#53c556]" },
    fail: { icon: X, text: "Fail", className: "bg-[#dc3c3d]/20 text-[#ff8b8b]" },
    skipped: { icon: Minus, text: "Not run", className: "bg-white/10 text-[#b5b5b5]" },
};

function Evidence({ gate }: { gate: Gate }): ReactNode {
    const d = gate.data;
    if (gate.key === "deflated_sharpe" && Array.isArray(d.curve)) {
        const c = d.curve, n = d.n_trials ?? 1;
        return <LineChart title="Best Sharpe that luck alone would produce" note="It rises with every idea you test"
            labels={c.map((p) => String(p.trials))} positions={c.map((p) => Math.log10(p.trials))} height={190}
            series={[{ name: "Luck hurdle, by number of trials", color: SERIES.primary, values: c.map((p) => p.hurdle) }]}
            marker={{ position: Math.min(Math.log10(n), 3), value: d.sharpe ?? 0, label: `This strategy: ${num(d.sharpe ?? 0)} after ${n} trials` }}
            format={(v) => num(v, 1)} />;
    }
    if (d.histogram) {
        const { counts, edges } = d.histogram, total = counts.reduce((a, b) => a + b, 0);
        return <Columns title="Out-of-sample rank of the in-sample winner" height={180} showLabels={false}
            note="0% is worst, 100% is best. Blue marks the bottom half, a sign of overfitting."
            bars={counts.map((c, i) => ({ label: pct(edges[i], 0), value: c / total, detail: `of splits, ranked in the ${pct(edges[i], 0)} to ${pct(edges[i + 1], 0)} band (100% is best)` }))}
            highlight={(i) => edges[i + 1] <= 0.5 + 1e-9} format={(v) => pct(v, 0)} />;
    }
    if (d.neighbours?.length) {
        return <Columns title="Sharpe with every window rescaled" height={180} format={(v) => num(v)}
            bars={d.neighbours.map((n) => ({ label: `×${n.factor}`, value: n.sharpe, detail: n.expression }))} />;
    }
    if (d.sharpes) {
        return <Columns title="Sharpe by quarter of the sample" height={180} format={(v) => num(v)}
            bars={d.sharpes.map((s, i) => ({ label: ["First", "Second", "Third", "Fourth"][i], value: s }))} />;
    }
    if (gate.key === "holdout" && d.curve && !Array.isArray(d.curve)) {
        return <LineChart title="Growth of 1 on the holdout" labels={d.curve.dates} height={180} format={(v) => num(v)}
            series={[{ name: "Strategy", color: SERIES.primary, values: d.curve.equity }]} />;
    }
    return null;
}

function GateRow({ gate }: { gate: Gate }) {
    const s = STATUS[gate.status];
    const Icon = gate.key === "holdout" && gate.status === "skipped" ? Lock : s.icon;
    const evidence = Evidence({ gate });
    const head = (
        <div className="grid w-full grid-cols-[84px_1fr_16px] items-start gap-3 px-4 py-3 text-left">
            <span className={cn("inline-flex w-fit items-center gap-1 rounded px-1.5 py-0.5 text-xs font-medium", s.className)}>
                <Icon className="h-3 w-3" aria-hidden /> {Icon === Lock ? "Sealed" : s.text}
            </span>
            <span className="min-w-0">
                <span className="text-sm font-medium text-[#efefef]">{gate.title}</span>
                {gate.critical && <span className="ml-2 text-xs text-[#9c9c9c]">Critical</span>}
                <span className="mt-0.5 block text-sm text-[#b5b5b5]">{gate.summary}</span>
            </span>
            {evidence && <ChevronDown className="mt-1 h-4 w-4 text-[#9c9c9c] transition-transform group-open:rotate-180" aria-hidden />}
        </div>
    );
    if (!evidence) return <li>{head}</li>;
    return (
        <li>
            <details className="group">
                <summary className="cursor-pointer list-none hover:bg-white/[0.03] [&::-webkit-details-marker]:hidden">{head}</summary>
                <div className="px-4 pb-4">
                    <p className="mb-2 text-xs text-[#9c9c9c]">{gate.question}</p>
                    {evidence}
                </div>
            </details>
        </li>
    );
}

const VERDICT = {
    supported: { title: "Supported by the evidence", className: "border-[#0aac23]/50", icon: Check },
    fragile: { title: "Real but fragile", className: "border-[#fbb315]/50", icon: Minus },
    rejected: { title: "Rejected", className: "border-[#dc3c3d]/60", icon: X },
};

const money = (v: number) => (v >= 1e9 ? `$${v / 1e9}B` : `$${v / 1e6}M`);

export function Report({ result }: { result: Evaluation | GauntletReport }) {
    const m = result.metrics;
    const full = "gates" in result ? result : null;
    const v = full && VERDICT[full.verdict.label];
    const beats = m.sharpe > result.luck_hurdle;

    return (
        <div className="space-y-4">
            {full && v ? (
                <div className={cn("flex gap-4 rounded-lg border bg-[#191919] p-5", v.className)} role="status">
                    <v.icon className="mt-1 h-6 w-6 shrink-0 text-[#efefef]" aria-hidden />
                    <div className="min-w-0">
                        <h2 className="text-xl font-semibold text-[#efefef]">{v.title}</h2>
                        <p className="mt-1 text-sm text-[#b5b5b5]">{full.verdict.text}</p>
                        <p className="mt-2 break-words font-mono text-xs text-[#9c9c9c]">{result.signal}</p>
                    </div>
                </div>
            ) : (
                <div className="rounded-lg border border-white/10 bg-[#191919] p-4 text-sm text-[#b5b5b5]" role="status">
                    <span className="break-words font-mono text-[#efefef]">{result.signal}</span>
                    <p className="mt-1">
                        {beats
                            ? "This beats what luck would produce so far. Run the gauntlet to find out whether it holds up."
                            : "This does not beat what luck alone would produce after this many trials."}
                    </p>
                </div>
            )}
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
                <Tile label="Net Sharpe" value={num(m.sharpe)} note={`${num(m.gross_sharpe)} before costs`} />
                <Tile label="Luck hurdle" value={num(result.luck_hurdle)} note={`after ${result.trials_so_far} trial${result.trials_so_far === 1 ? "" : "s"}`} />
                <Tile label="Annual return" value={pct(m.cagr)} note={`${pct(m.volatility)} volatility`} />
                <Tile label="Max drawdown" value={pct(m.max_drawdown)} note={`beta ${num(m.beta)}`} />
                <Tile label="Turnover" value={`${m.annual_turnover.toFixed(0)}×`} note={m.breakeven_bps === null ? "a year" : `breaks even at ${num(m.breakeven_bps, 0)} bps`} />
            </div>
            <div className="grid gap-4 xl:grid-cols-2">
                <LineChart title="Growth of 1, net of costs" note="Development period only" labels={result.curve.dates} format={(x) => num(x)}
                    series={[{ name: "Strategy", color: SERIES.primary, values: result.curve.equity }, { name: "Equal-weight market", color: SERIES.neutral, values: result.benchmark_equity }]} />
                <LineChart title="Strategy drawdown" note="Fall from the previous peak" labels={result.curve.dates} format={(x) => pct(x, 0)} area
                    series={[{ name: "Drawdown", color: SERIES.primary, values: result.curve.drawdown }]} />
            </div>
            {full && (
                <>
                    <section className="rounded-lg border border-white/10 bg-[#191919]">
                        <h3 className="border-b border-white/10 px-4 py-3 text-sm font-medium text-[#efefef]">
                            The gauntlet: {full.verdict.passed} passed, {full.verdict.failed} failed, {full.verdict.skipped} not run
                        </h3>
                        <ul className="divide-y divide-white/10">{full.gates.map((g) => <GateRow key={g.key} gate={g} />)}</ul>
                    </section>
                    <div className="grid gap-4 xl:grid-cols-2">
                        {full.regimes.length > 0 && <Columns title="Sharpe by market volatility" note="Using volatility visible the day before" format={(x) => num(x)}
                            bars={full.regimes.map((r) => ({ label: r.regime, value: r.sharpe }))} />}
                        {full.capacity.length > 0 && <Columns title="Sharpe by capital deployed" note="Includes estimated market impact" format={(x) => num(x)}
                            bars={full.capacity.map((c) => ({ label: money(c.capital), value: c.sharpe }))} />}
                    </div>
                </>
            )}
        </div>
    );
}
