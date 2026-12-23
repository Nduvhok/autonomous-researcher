import { useCallback, useEffect, useState, type ChangeEvent, type FormEvent } from "react";
import { AlertTriangle, Loader2, Lock, Upload } from "lucide-react";
import { cn } from "@/lib/utils";
import {
    num, quant, type Construction, type DatasetInfo, type DatasetRow, type Evaluation, type GauntletReport, type Leaderboard,
} from "@/lib/quant";
import { Report } from "./Report";
import { RiskPanel } from "./RiskPanel";

const IDEAS = [
    ["Short-term reversal", "rank(-ts_sum(ret, 5))"],
    ["12-1 momentum", "rank(delay(close, 21) / delay(close, 252))"],
    ["Low volatility", "rank(-ts_std(ret, 63))"],
];
const BUDGET = 40;
const field = "rounded-md border border-white/15 bg-[#0b0b0b] px-3 py-2 text-sm text-[#efefef] focus:border-white/50 focus:outline-none";
const button = "inline-flex items-center justify-center gap-2 rounded-md px-4 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40";
const quiet = cn(button, "border border-white/15 text-[#efefef] hover:bg-white/10");

type Busy = null | "data" | "evaluate" | "gauntlet" | "autopilot";

export function QuantDesk() {
    const [datasets, setDatasets] = useState<DatasetRow[] | null>(null);
    const [info, setInfo] = useState<DatasetInfo | null>(null);
    const [board, setBoard] = useState<Leaderboard | null>(null);
    const [result, setResult] = useState<Evaluation | GauntletReport | null>(null);
    const [tab, setTab] = useState<"research" | "risk">("research");
    const [expression, setExpression] = useState(IDEAS[0][1]);
    const [construction, setConstruction] = useState<Construction>("long_short");
    const [rebalance, setRebalance] = useState(5);
    const [cost, setCost] = useState(5);
    const [busy, setBusy] = useState<Busy>(null);
    const [error, setError] = useState<string | null>(null);

    const run = useCallback(async (kind: Busy, job: () => Promise<void>) => {
        setBusy(kind);
        setError(null);
        try {
            await job();
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setBusy(null);
        }
    }, []);

    const refresh = useCallback(async (id: string) => {
        const [d, b, all] = await Promise.all([quant.dataset(id), quant.leaderboard(id), quant.datasets()]);
        setInfo(d);
        setBoard(b);
        setDatasets(all);
    }, []);

    useEffect(() => {
        let live = true;
        quant.datasets().then(async (all) => {
            if (!live) return;
            setDatasets(all);
            if (all.length) await refresh(all[0].id);
        }).catch((e: Error) => live && setError(e.message));
        return () => { live = false; };
    }, [refresh]);

    const open = (load: () => Promise<{ id: string }>) => run("data", async () => {
        const { id } = await load();
        setResult(null);
        await refresh(id);
    });

    const onFile = async (e: ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        e.target.value = "";
        if (file) await open(async () => quant.uploadCsv(file.name.replace(/\.csv$/i, "").slice(0, 80) || "uploaded", await file.text()));
    };

    const submit = (kind: "evaluate" | "gauntlet") => info && run(kind, async () => {
        const req = { dataset: info.id, expression, construction, rebalance, cost_bps: cost };
        setResult(kind === "evaluate" ? await quant.evaluate(req) : await quant.gauntlet(req));
        await refresh(info.id);
    });

    const autopilot = () => info && run("autopilot", async () => {
        const out = await quant.autopilot(info.id, BUDGET);
        setExpression(out.winner);
        setConstruction(out.report.config.construction);
        setRebalance(out.report.config.rebalance);
        setCost(out.report.config.cost_bps);
        setResult(out.report);
        await refresh(info.id);
    });

    const spinner = <Loader2 className="h-4 w-4 animate-spin" aria-hidden />;

    return (
        <div className="flex h-full w-full flex-col overflow-y-auto bg-[#0b0b0b] text-[#efefef] lg:flex-row lg:overflow-hidden">
            <aside className="shrink-0 space-y-6 border-b border-white/10 p-5 lg:w-72 lg:overflow-y-auto lg:border-b-0 lg:border-r">
                <section>
                    <h2 className="mb-2 text-sm font-medium">Market data</h2>
                    {datasets?.length ? (
                        <ul className="space-y-1">
                            {datasets.map((d) => (
                                <li key={d.id}>
                                    <button onClick={() => open(async () => d)} disabled={busy !== null} aria-current={d.id === info?.id}
                                        className={cn("w-full rounded-md px-3 py-2 text-left hover:bg-white/10", d.id === info?.id && "bg-white/10")}>
                                        <span className="block truncate text-sm">{d.name}</span>
                                        <span className="text-xs text-[#9c9c9c]">{d.assets} assets, {d.trials} trial{d.trials === 1 ? "" : "s"}</span>
                                    </button>
                                </li>
                            ))}
                        </ul>
                    ) : <p className="text-sm text-[#9c9c9c]">{datasets ? "No data yet. Upload prices, or practise on a simulated market." : error ? "Not connected." : "Loading…"}</p>}
                    <div className="mt-3 space-y-2">
                        <label className={cn(quiet, "w-full cursor-pointer focus-within:ring-1 focus-within:ring-white/60")}>
                            <Upload className="h-4 w-4" aria-hidden /> Upload prices (CSV)
                            <input type="file" accept=".csv,text/csv" onChange={onFile} disabled={busy !== null} className="sr-only" />
                        </label>
                        <button className={cn(quiet, "w-full")} disabled={busy !== null} onClick={() => open(() => quant.synthetic(0.1, 7))}>Simulate: hidden edge</button>
                        <button className={cn(quiet, "w-full")} disabled={busy !== null} onClick={() => open(() => quant.synthetic(0, 7))}>Simulate: pure noise</button>
                    </div>
                    <p className="mt-2 text-xs text-[#9c9c9c]">CSV columns: date plus one per asset, or date, symbol, close.</p>
                </section>
                {info && (
                    <section className="space-y-3 border-t border-white/10 pt-5 text-sm">
                        <h2 className="font-medium">About this data</h2>
                        <p className="text-[#b5b5b5]">Research uses {info.audit.start} to {info.audit.end}.</p>
                        <p className="flex gap-2 text-[#b5b5b5]">
                            <Lock className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
                            <span>Everything from {info.holdout.starts} is sealed. {info.holdout.looks === 0 ? "Nobody has looked yet." : `Opened for ${info.holdout.looks} strateg${info.holdout.looks === 1 ? "y" : "ies"}; each look raises the bar.`}</span>
                        </p>
                        {info.audit.issues.map((i) => (
                            <p key={i.check} className="flex gap-2 text-[#b5b5b5]">
                                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#fbb315]" aria-hidden />
                                <span><span className="text-[#efefef]">{i.severity === "error" ? "Problem" : "Caution"}:</span> {i.detail}</span>
                            </p>
                        ))}
                    </section>
                )}
            </aside>

            <main className="min-w-0 flex-1 p-5 lg:overflow-y-auto lg:p-8">
                <div className="mx-auto max-w-6xl space-y-6">
                    <div role="tablist" aria-label="Quant desk" className="flex gap-6 border-b border-white/10">
                        {([["research", "Research"], ["risk", "Risk and allocation"]] as const).map(([key, label]) => (
                            <button key={key} role="tab" aria-selected={tab === key} onClick={() => setTab(key)}
                                className={cn("-mb-px border-b-2 pb-2 text-sm font-medium", tab === key ? "border-white" : "border-transparent text-[#9c9c9c] hover:text-white")}>{label}</button>
                        ))}
                    </div>
                    {error && <p role="alert" className="rounded-lg border border-[#dc3c3d]/60 bg-[#191919] p-4 text-sm">{error}</p>}
                    {tab === "risk" && (info ? <RiskPanel key={info.id} dataset={info.id} /> : <p className="text-sm text-[#9c9c9c]">Add market data first.</p>)}
                    {tab === "research" && (
                        <>
                            <form className="space-y-3" onSubmit={(e: FormEvent) => { e.preventDefault(); submit("evaluate"); }}>
                                <label className="block">
                                    <span className="mb-1 block text-sm font-medium">Trading idea</span>
                                    <textarea value={expression} onChange={(e) => setExpression(e.target.value)} rows={2} spellCheck={false} maxLength={600}
                                        className={cn(field, "w-full resize-y font-mono")} />
                                </label>
                                <div className="flex flex-wrap items-center gap-2 text-xs text-[#9c9c9c]">
                                    Start from:
                                    {IDEAS.map(([name, e]) => (
                                        <button type="button" key={name} onClick={() => setExpression(e)} className="rounded border border-white/15 px-2 py-1 text-[#efefef] hover:bg-white/10">{name}</button>
                                    ))}
                                </div>
                                <div className="flex flex-wrap items-end gap-3">
                                    <label className="text-xs text-[#9c9c9c]">Portfolio
                                        <select value={construction} onChange={(e) => setConstruction(e.target.value as Construction)} className={cn(field, "mt-1 block")}>
                                            <option value="long_short">Long-short</option><option value="quantile">Top vs bottom 20%</option>
                                            <option value="long_only">Long top 20%</option><option value="time_series">Trend, per asset</option>
                                        </select>
                                    </label>
                                    <label className="text-xs text-[#9c9c9c]">Trade every (days)
                                        <input type="number" min={1} max={252} required value={rebalance} onChange={(e) => setRebalance(e.target.valueAsNumber || 1)} className={cn(field, "mt-1 block w-28")} />
                                    </label>
                                    <label className="text-xs text-[#9c9c9c]">Cost (bps)
                                        <input type="number" min={0} max={500} step={0.5} required value={cost} onChange={(e) => setCost(e.target.valueAsNumber || 0)} className={cn(field, "mt-1 block w-24")} />
                                    </label>
                                    <button type="submit" disabled={!info || busy !== null} className={quiet}>{busy === "evaluate" && spinner}Test idea</button>
                                    <button type="button" onClick={() => submit("gauntlet")} disabled={!info || busy !== null} className={cn(button, "bg-white text-black hover:bg-[#dcdcdc]")}>{busy === "gauntlet" && spinner}Run the gauntlet</button>
                                    <button type="button" onClick={autopilot} disabled={!info || busy !== null} className={quiet}>{busy === "autopilot" && spinner}{busy === "autopilot" ? `Testing ${BUDGET} ideas…` : "Search for me"}</button>
                                </div>
                                <p className="text-xs text-[#9c9c9c]">Every new idea counts as a trial and raises the bar for all of them.</p>
                            </form>

                            <div className={cn("transition-opacity", busy && "opacity-50")}>{result && <Report result={result} />}</div>

                            {board && board.total > 0 && (
                                <section className="overflow-x-auto rounded-lg border border-white/10 bg-[#191919]">
                                    <h3 className="px-4 pt-4 text-sm font-medium">Every trial on this data</h3>
                                    <p className="px-4 pb-2 text-xs text-[#9c9c9c]">{board.total} so far. Luck alone would reach a Sharpe of about {num(board.luck_hurdle)}.</p>
                                    <table className="w-full text-sm">
                                        <thead className="text-right text-xs text-[#9c9c9c]"><tr><th className="px-4 py-2 text-left font-medium">Idea</th><th className="px-4 font-medium">Net Sharpe</th><th className="px-4 font-medium">Beats luck</th><th className="px-4 font-medium">Holdout</th></tr></thead>
                                        <tbody className="divide-y divide-white/10">
                                            {board.trials.slice(0, 15).map((t) => (
                                                <tr key={t.trial_id} className="hover:bg-white/[0.03]">
                                                    <td className="px-4 py-2"><button className="break-all text-left font-mono text-xs hover:underline" onClick={() => {
                                                        // Python signals have no expression to load back into the editor.
                                                        if (t.signal.startsWith("python:")) return;
                                                        setExpression(t.signal); setConstruction(t.config.construction); setRebalance(t.config.rebalance); setCost(t.config.cost_bps);
                                                    }}>{t.signal}</button></td>
                                                    <td className="px-4 text-right tabular-nums">{num(t.sharpe)}</td>
                                                    <td className="px-4 text-right">{t.sharpe > board.luck_hurdle ? "Yes" : "No"}</td>
                                                    <td className="whitespace-nowrap px-4 text-right tabular-nums">{t.holdout_sharpe === null ? "Sealed" : num(t.holdout_sharpe)}</td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                </section>
                            )}
                        </>
                    )}
                </div>
            </main>
        </div>
    );
}
