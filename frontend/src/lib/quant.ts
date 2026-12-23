import { API_BASE_URL } from "@/lib/api";

export type Construction = "long_short" | "quantile" | "long_only" | "time_series";

export interface DatasetRow {
    id: string;
    name: string;
    assets: number;
    observations: number;
    trials: number;
}

export interface DatasetInfo {
    id: string;
    name: string;
    trials: number;
    meta: { synthetic?: boolean; edge?: number };
    audit: {
        ok: boolean;
        observations: number;
        assets: number;
        start: string;
        end: string;
        fields: string[];
        issues: { severity: "error" | "warning"; check: string; detail: string }[];
    };
    holdout: { starts: string; ends: string; observations: number; looks: number };
}

export interface Curve {
    dates: string[];
    equity: number[];
    drawdown: number[];
}

export interface Metrics {
    sharpe: number;
    gross_sharpe: number;
    cagr: number;
    volatility: number;
    max_drawdown: number;
    annual_turnover: number;
    breakeven_bps: number | null;
    alpha_annual: number;
    alpha_tstat: number;
    beta: number;
}

export interface StrategyConfig {
    construction: Construction;
    rebalance: number;
    cost_bps: number;
}

export interface Evaluation {
    trial_id: string;
    signal: string;
    config: StrategyConfig;
    metrics: Metrics;
    trials_so_far: number;
    luck_hurdle: number;
    curve: Curve;
    benchmark_equity: number[];
}

export interface GateData {
    curve?: { trials: number; hurdle: number }[] | Curve;
    histogram?: { counts: number[]; edges: number[] };
    neighbours?: { factor: number; expression: string; sharpe: number }[];
    sharpes?: number[];
    n_trials?: number;
    sharpe?: number;
    pbo?: number;
}

export interface Gate {
    key: string;
    title: string;
    question: string;
    critical: boolean;
    status: "pass" | "fail" | "skipped";
    summary: string;
    data: GateData;
}

export interface GauntletReport extends Evaluation {
    gates: Gate[];
    verdict: { label: "supported" | "fragile" | "rejected"; text: string; passed: number; failed: number; skipped: number };
    regimes: { regime: string; sharpe: number; days: number }[];
    capacity: { capital: number; sharpe: number }[];
}

export interface Leaderboard {
    total: number;
    luck_hurdle: number;
    trials: {
        trial_id: string;
        signal: string;
        sharpe: number;
        config: StrategyConfig;
        source: string;
        metrics: Metrics;
        holdout_sharpe: number | null;
    }[];
}

export interface RiskReport {
    level: number;
    summary: { volatility: number; max_drawdown: number };
    forecast_volatility: number;
    independent_bets: number;
    var: Record<string, { var: number; es: number | null }>;
    var_backtest: {
        observations: number;
        models: Record<string, { breaches: number; expected: number; adequate: boolean }>;
    };
    contributions: { asset: string; weight: number; risk_share: number }[];
    stress: { start: string; end: string; loss: number }[];
}

export interface AllocatorReport {
    cap: number;
    rows: {
        method: string;
        metrics: { sharpe: number; volatility: number; max_drawdown: number; cagr: number };
        annual_turnover: number;
        weights: Record<string, number>;
    }[];
}

async function call<T>(path: string, body?: unknown): Promise<T> {
    let response: Response;
    try {
        response = await fetch(`${API_BASE_URL}/api/quant${path}`, body === undefined ? undefined : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
    } catch {
        throw new Error("Can't reach the engine. Start it with `python run_app.py`, then try again.");
    }
    const data = await response.json().catch(() => null);
    if (!response.ok) {
        const detail = data?.detail;
        throw new Error(typeof detail === "string" ? detail : detail?.[0]?.msg ?? `Request failed (${response.status}).`);
    }
    return data as T;
}

export interface StrategyRequest extends StrategyConfig {
    dataset: string;
    expression: string;
}

export const quant = {
    datasets: () => call<DatasetRow[]>("/datasets"),
    dataset: (id: string) => call<DatasetInfo>(`/datasets/${id}`),
    synthetic: (edge: number, seed: number) => call<DatasetInfo>("/datasets/synthetic", { edge, seed }),
    uploadCsv: (name: string, csv: string) => call<DatasetInfo>("/datasets/csv", { name, csv }),
    leaderboard: (id: string) => call<Leaderboard>(`/datasets/${id}/leaderboard`),
    evaluate: (req: StrategyRequest) => call<Evaluation>("/evaluate", req),
    gauntlet: (req: StrategyRequest) => call<GauntletReport>("/gauntlet", req),
    autopilot: (dataset: string, budget: number) =>
        call<{ winner: string; trials_run: number; report: GauntletReport }>("/autopilot", { dataset, budget }),
    risk: (dataset: string) => call<RiskReport>("/risk", { dataset }),
    allocators: (dataset: string) => call<AllocatorReport>("/allocators", { dataset }),
};

// True minus sign, and never "-0".
const tidy = (s: string) => (Number(s) === 0 ? s.replace("-", "") : s.replace("-", "\u2212"));
export const num = (x: number, digits = 2) => tidy(x.toFixed(digits));
export const pct = (x: number, digits = 1) => `${num(x * 100, digits)}%`;
