import { useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { INK, SERIES } from "./chartTheme";

function useWidth() {
    const ref = useRef<HTMLDivElement>(null);
    const [width, setWidth] = useState(0);
    useEffect(() => {
        if (!ref.current) return;
        const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
        observer.observe(ref.current);
        return () => observer.disconnect();
    }, []);
    return [ref, width] as const;
}

function niceTicks(min: number, max: number, count = 4): number[] {
    const span = max - min || Math.abs(max) || 1;
    const raw = span / count;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
    const ticks: number[] = [];
    for (let v = Math.floor(min / step) * step; v < max + step * 0.999; v += step) ticks.push(Number(v.toPrecision(12)));
    return ticks;
}

interface TableData {
    head: string[];
    rows: string[][];
}

function Frame({ title, note, legend, table, children }: {
    title: string;
    note?: string;
    legend?: { name: string; color: string }[];
    table: TableData;
    children: ReactNode;
}) {
    return (
        <figure className="min-w-0 rounded-lg border border-white/10 bg-[#191919] p-4">
            <figcaption className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
                <div>
                    <h3 className="text-sm font-medium text-[#efefef]">{title}</h3>
                    {note && <p className="mt-0.5 text-xs text-[#9c9c9c]">{note}</p>}
                </div>
                {legend && legend.length > 1 && (
                    <ul className="flex gap-4 text-xs text-[#9c9c9c]">
                        {legend.map((s) => (
                            <li key={s.name} className="flex items-center gap-1.5">
                                <span className="h-0.5 w-4 rounded" style={{ background: s.color }} />
                                {s.name}
                            </li>
                        ))}
                    </ul>
                )}
            </figcaption>
            {children}
            <details className="mt-2 text-xs text-[#9c9c9c]">
                <summary className="w-fit cursor-pointer hover:text-[#efefef]">Show data</summary>
                <div className="mt-2 max-h-48 overflow-auto">
                    <table className="w-full text-left tabular-nums">
                        <thead><tr>{table.head.map((h) => <th key={h} className="pr-4 pb-1 font-medium">{h}</th>)}</tr></thead>
                        <tbody>{table.rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className="pr-4 py-0.5">{c}</td>)}</tr>)}</tbody>
                    </table>
                </div>
            </details>
        </figure>
    );
}

export interface LineSeries {
    name: string;
    color: string;
    values: number[];
}

export function LineChart({ title, note, labels, series, format, height = 220, area = false, positions, reference, marker }: {
    title: string;
    note?: string;
    labels: string[];
    series: LineSeries[];
    format: (v: number) => string;
    height?: number;
    area?: boolean;
    positions?: number[]; // x values when not evenly spaced
    reference?: { value: number; label: string };
    marker?: { position: number; value: number; label: string };
}) {
    const [ref, width] = useWidth();
    const [active, setActive] = useState<number | null>(null);
    const id = useId();
    const xs = positions ?? labels.map((_, i) => i);
    const all = series.flatMap((s) => s.values).concat(reference ? [reference.value] : [], marker ? [marker.value] : [], area ? [0] : []);
    const ticks = niceTicks(Math.min(...all), Math.max(...all), 4);
    const [lo, hi] = [ticks[0], ticks[ticks.length - 1]];
    const m = { left: 48, right: 12, top: 10, bottom: 24 };
    const w = Math.max(width - m.left - m.right, 10);
    const h = height - m.top - m.bottom;
    const xMin = xs[0], xSpan = xs[xs.length - 1] - xs[0] || 1;
    const X = (v: number) => m.left + ((v - xMin) / xSpan) * w;
    const Y = (v: number) => m.top + (1 - (v - lo) / (hi - lo || 1)) * h;
    const path = (v: number[]) => v.map((y, i) => `${i ? "L" : "M"}${X(xs[i]).toFixed(1)},${Y(y).toFixed(1)}`).join("");

    const onMove = (e: PointerEvent<SVGSVGElement>) => {
        const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
        const target = xMin + ((px - m.left) / w) * xSpan;
        let best = 0;
        xs.forEach((x, i) => { if (Math.abs(x - target) < Math.abs(xs[best] - target)) best = i; });
        setActive(best);
    };
    const onKey = (e: KeyboardEvent) => {
        if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
        e.preventDefault();
        const step = (e.key === "ArrowLeft" ? -1 : 1) * Math.max(1, Math.round(xs.length / 60));
        setActive((a) => Math.min(xs.length - 1, Math.max(0, (a ?? (step > 0 ? -step : xs.length)) + step)));
    };
    const nLabels = positions ? labels.length : Math.max(2, Math.min(6, Math.floor(w / 110)));
    const labelAt = positions ? xs.map((_, i) => i)
        : Array.from({ length: nLabels }, (_, i) => Math.round((i * (labels.length - 1)) / (nLabels - 1)));

    return (
        <Frame title={title} note={note} legend={series}
            table={{ head: ["", ...series.map((s) => s.name)], rows: labels.map((l, i) => [l, ...series.map((s) => format(s.values[i]))]) }}>
            <div ref={ref} className="relative">
                {width > 0 && (
                    <svg width={width} height={height} role="img" aria-label={title} tabIndex={0} aria-describedby={id}
                        className="block touch-pan-y rounded outline-none focus-visible:ring-1 focus-visible:ring-white/40"
                        onPointerMove={onMove} onPointerLeave={() => setActive(null)} onBlur={() => setActive(null)} onKeyDown={onKey}>
                        {ticks.map((t) => (
                            <g key={t}>
                                <line x1={m.left} x2={m.left + w} y1={Y(t)} y2={Y(t)} stroke={t === 0 ? INK.axis : INK.grid} />
                                <text x={m.left - 8} y={Y(t) + 4} textAnchor="end" fontSize={11} fill={INK.muted} className="tabular-nums">{format(t)}</text>
                            </g>
                        ))}
                        {labelAt.map((i, k) => (
                            <text key={i} x={X(xs[i])} y={height - 6} fontSize={11} fill={INK.muted}
                                textAnchor={k === 0 ? "start" : k === labelAt.length - 1 ? "end" : "middle"}>{positions ? labels[i] : labels[i].slice(0, 7)}</text>
                        ))}
                        {reference && (
                            <g>
                                <line x1={m.left} x2={m.left + w} y1={Y(reference.value)} y2={Y(reference.value)} stroke={INK.muted} strokeWidth={1.5} strokeDasharray="6 4" />
                                <text x={m.left + 4} y={Y(reference.value) - 6} fontSize={11} fill={INK.text}>{reference.label}</text>
                            </g>
                        )}
                        {series.map((s) => (
                            <g key={s.name}>
                                {area && <path d={`${path(s.values)}L${X(xs[xs.length - 1])},${Y(0)}L${X(xs[0])},${Y(0)}Z`} fill={s.color} opacity={0.12} />}
                                <path d={path(s.values)} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
                            </g>
                        ))}
                        {marker && (
                            <g>
                                <circle cx={X(marker.position)} cy={Y(marker.value)} r={5} fill={SERIES.secondary} stroke={INK.surface} strokeWidth={2} />
                                <text x={X(marker.position) + (X(marker.position) > m.left + w * 0.6 ? -10 : 10)} y={Y(marker.value) + 4} fontSize={11} fill={INK.text}
                                    textAnchor={X(marker.position) > m.left + w * 0.6 ? "end" : "start"}>{marker.label}</text>
                            </g>
                        )}
                        {active !== null && (
                            <g pointerEvents="none">
                                <line x1={X(xs[active])} x2={X(xs[active])} y1={m.top} y2={m.top + h} stroke={INK.muted} />
                                {series.map((s) => <circle key={s.name} cx={X(xs[active])} cy={Y(s.values[active])} r={4} fill={s.color} stroke={INK.surface} strokeWidth={2} />)}
                            </g>
                        )}
                    </svg>
                )}
                {active !== null && (
                    <div className="pointer-events-none absolute top-2 z-10 rounded-md border border-white/10 bg-[#0b0b0b] px-3 py-2 text-xs shadow-lg"
                        style={X(xs[active]) > width / 2 ? { right: width - X(xs[active]) + 12 } : { left: X(xs[active]) + 12 }}>
                        <div className="mb-1 text-[#9c9c9c]">{labels[active]}</div>
                        {series.map((s) => (
                            <div key={s.name} className="flex items-center gap-2 whitespace-nowrap">
                                <span className="h-0.5 w-3 rounded" style={{ background: s.color }} />
                                <strong className="font-semibold text-[#efefef] tabular-nums">{format(s.values[active])}</strong>
                                <span className="text-[#9c9c9c]">{s.name}</span>
                            </div>
                        ))}
                    </div>
                )}
                <span id={id} className="sr-only" aria-live="polite">
                    {active !== null ? `${labels[active]}: ${series.map((s) => `${s.name} ${format(s.values[active])}`).join(", ")}` : "Use the arrow keys to read values."}
                </span>
            </div>
        </Frame>
    );
}

export function Columns({ title, note, bars, format, height = 200, highlight, showLabels = true }: {
    title: string;
    note?: string;
    bars: { label: string; value: number; detail?: string }[];
    format: (v: number) => string;
    height?: number;
    highlight?: (index: number) => boolean; // other bars are muted
    showLabels?: boolean;
}) {
    const [ref, width] = useWidth();
    const [active, setActive] = useState<number | null>(null);
    const ticks = niceTicks(Math.min(0, ...bars.map((b) => b.value)), Math.max(0, ...bars.map((b) => b.value)), 3);
    const [lo, hi] = [ticks[0], ticks[ticks.length - 1]];
    const m = { left: 44, right: 8, top: 18, bottom: 24 };
    const w = Math.max(width - m.left - m.right, 10), h = height - m.top - m.bottom;
    const band = w / bars.length;
    const thick = Math.max(Math.min(24, band - 2), 1);
    const Y = (v: number) => m.top + (1 - (v - lo) / (hi - lo || 1)) * h;
    const every = Math.ceil(bars.length / Math.max(1, Math.floor(w / 56)));

    const bar = (v: number, cx: number) => {
        const x = cx - thick / 2, y0 = Y(0), y1 = Y(v), r = Math.min(4, thick / 2, Math.abs(y1 - y0));
        const s = v >= 0 ? 1 : -1;
        return `M${x},${y0}V${y1 + s * r}Q${x},${y1} ${x + r},${y1}H${x + thick - r}Q${x + thick},${y1} ${x + thick},${y1 + s * r}V${y0}Z`;
    };
    return (
        <Frame title={title} note={note} table={{ head: ["", "Value"], rows: bars.map((b) => [b.detail ?? b.label, format(b.value)]) }}>
            <div ref={ref} className="relative">
                {width > 0 && (
                    <svg width={width} height={height} role="group" aria-label={title} className="block">
                        {ticks.map((t) => (
                            <g key={t}>
                                <line x1={m.left} x2={m.left + w} y1={Y(t)} y2={Y(t)} stroke={t === 0 ? INK.axis : INK.grid} />
                                <text x={m.left - 8} y={Y(t) + 4} textAnchor="end" fontSize={11} fill={INK.muted}>{format(t)}</text>
                            </g>
                        ))}
                        {bars.map((b, i) => {
                            const cx = m.left + band * (i + 0.5);
                            return (
                                <g key={i} tabIndex={0} role="img" aria-label={`${b.detail ?? b.label}: ${format(b.value)}`} className="outline-none"
                                    onPointerEnter={() => setActive(i)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(i)} onBlur={() => setActive(null)}>
                                    <rect x={cx - band / 2} y={m.top} width={band} height={h} fill="transparent" />
                                    <path d={bar(b.value, cx)} fill={!highlight || highlight(i) ? SERIES.primary : "#5a5a5a"} opacity={active === null || active === i ? 1 : 0.6} />
                                    {showLabels && <text x={cx} y={Y(b.value) + (b.value >= 0 ? -6 : 14)} textAnchor="middle" fontSize={11} fill={INK.text}>{format(b.value)}</text>}
                                    {i % every === 0 && <text x={cx} y={height - 6} textAnchor="middle" fontSize={11} fill={INK.muted}>{b.label}</text>}
                                </g>
                            );
                        })}
                    </svg>
                )}
                {active !== null && !showLabels && (
                    <div className="pointer-events-none absolute top-0 z-10 rounded-md border border-white/10 bg-[#0b0b0b] px-3 py-2 text-xs"
                        style={active > bars.length / 2 ? { right: width - (m.left + band * active) + 8 } : { left: m.left + band * (active + 1) + 8 }}>
                        <strong className="font-semibold text-[#efefef]">{format(bars[active].value)}</strong>{" "}
                        <span className="text-[#9c9c9c]">{bars[active].detail ?? bars[active].label}</span>
                    </div>
                )}
            </div>
        </Frame>
    );
}
