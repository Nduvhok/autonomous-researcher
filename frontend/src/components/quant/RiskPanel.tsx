import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { num, pct, quant, type AllocatorReport, type RiskReport } from "@/lib/quant";
import { Columns } from "./charts";
import { Tile } from "./Report";

const NAMES: Record<string, string> = {
    historical: "Historical", gaussian: "Gaussian", cornish_fisher: "Cornish-Fisher", garch_filtered: "GARCH-filtered",
    ewma_filtered: "EWMA-filtered", equal_weight: "Equal weight", inverse_volatility: "Inverse volatility",
    minimum_variance: "Minimum variance", maximum_diversification: "Maximum diversification", risk_parity: "Risk parity",
    hierarchical_risk_parity: "Hierarchical risk parity",
};

const Th = ({ children }: { children: string }) => <th className="px-4 py-2 font-medium first:text-left">{children}</th>;
const card = "min-w-0 overflow-x-auto rounded-lg border border-white/10 bg-[#191919]";

export function RiskPanel({ dataset }: { dataset: string }) {
    const [risk, setRisk] = useState<RiskReport | null>(null);
    const [alloc, setAlloc] = useState<AllocatorReport | null>(null);
    const [error, setError] = useState<string | null>(null);

    // The parent remounts this panel (key=dataset) when the dataset changes.
    useEffect(() => {
        let live = true;
        const fail = (e: Error) => live && setError(e.message);
        quant.risk(dataset).then((r) => live && setRisk(r)).catch(fail);
        quant.allocators(dataset).then((a) => live && setAlloc(a)).catch(fail);
        return () => { live = false; };
    }, [dataset]);

    const loading = <p className="flex items-center gap-2 text-sm text-[#9c9c9c]"><Loader2 className="h-4 w-4 animate-spin" /> Calculating…</p>;
    return (
        <div className="space-y-4">
            {error && <p role="alert" className="rounded-lg border border-[#dc3c3d]/60 bg-[#191919] p-4 text-sm text-[#efefef]">{error}</p>}
            {!risk && !error && loading}
            {risk && (
                <>
                    <p className="text-sm text-[#b5b5b5]">Risk of holding every asset in equal weight, using the full history.</p>
                    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                        <Tile label={`1-day VaR, ${pct(risk.level, 0)}`} value={pct((risk.var.garch_filtered ?? risk.var.historical).var)} note="loss exceeded 1 day in 100" />
                        <Tile label="Volatility forecast" value={pct(risk.forecast_volatility)} note={`${pct(risk.summary.volatility)} long-run average`} />
                        <Tile label="Max drawdown" value={pct(risk.summary.max_drawdown)} />
                        <Tile label="Independent bets" value={num(risk.independent_bets, 1)} note="after allowing for correlation" />
                    </div>
                    <div className="grid gap-4 xl:grid-cols-2">
                        <Columns title="Worst five-day episodes" note="Replayed with today's weights" format={(v) => pct(v)} height={200}
                            bars={risk.stress.map((s) => ({ label: s.end.slice(0, 7), value: s.loss, detail: `${s.start} to ${s.end}` }))} />
                        <div className={card}>
                            <h3 className="px-4 pt-4 text-sm font-medium text-[#efefef]">Can the VaR models be trusted?</h3>
                            <p className="px-4 pb-2 text-xs text-[#9c9c9c]">Replayed over {risk.var_backtest.observations.toLocaleString()} days</p>
                            <table className="w-full text-right text-sm tabular-nums text-[#efefef]">
                                <thead className="text-xs text-[#9c9c9c]"><tr><Th>Model</Th><Th>Breaches</Th><Th>Expected</Th><Th>Verdict</Th></tr></thead>
                                <tbody className="divide-y divide-white/10">
                                    {Object.entries(risk.var_backtest.models).map(([k, v]) => (
                                        <tr key={k}><td className="px-4 py-2 text-left">{NAMES[k] ?? k}</td><td className="px-4">{v.breaches}</td>
                                            <td className="px-4">{num(v.expected, 0)}</td><td className="px-4">{v.adequate ? "✓ Reliable" : "✕ Unreliable"}</td></tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    </div>
                </>
            )}
            {risk && !alloc && !error && loading}
            {alloc && (
                <div className={card}>
                    <h3 className="px-4 pt-4 text-sm font-medium text-[#efefef]">Ways to weight the portfolio</h3>
                    <p className="px-4 pb-2 text-xs text-[#9c9c9c]">Walk-forward, monthly, after costs, on the development period. No position above {pct(alloc.cap, 0)}.</p>
                    <table className="w-full text-right text-sm tabular-nums text-[#efefef]">
                        <thead className="text-xs text-[#9c9c9c]"><tr><Th>Method</Th><Th>Sharpe</Th><Th>Return</Th><Th>Volatility</Th><Th>Max drawdown</Th><Th>Turnover</Th></tr></thead>
                        <tbody className="divide-y divide-white/10">
                            {alloc.rows.map((r) => (
                                <tr key={r.method}><td className="px-4 py-2 text-left">{NAMES[r.method] ?? r.method}</td><td className="px-4">{num(r.metrics.sharpe)}</td>
                                    <td className="px-4">{pct(r.metrics.cagr)}</td><td className="px-4">{pct(r.metrics.volatility)}</td>
                                    <td className="px-4">{pct(r.metrics.max_drawdown)}</td><td className="px-4">{num(r.annual_turnover, 1)}×</td></tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            )}
        </div>
    );
}
