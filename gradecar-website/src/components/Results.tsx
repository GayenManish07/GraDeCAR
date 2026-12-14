import { useMemo, useState } from 'react';
import {
  APTOS_STRUCTURED,
  APTOS_SYMMETRIC,
  HAM10000_SYMMETRIC,
  type BenchmarkRow,
} from '../data/paperData';

type BenchmarkTab = 'aptos_structured' | 'aptos_symmetric' | 'ham10000_symmetric';

const TAB_CONFIG: Record<
  BenchmarkTab,
  {
    title: string;
    shortLabel: string;
    tableRef: string;
    hasQwk: boolean;
    summary: string;
    rows: BenchmarkRow[];
  }
> = {
  aptos_structured: {
    title: 'APTOS 2019 · Structured Noise',
    shortLabel: 'APTOS Structured (Table 2)',
    tableRef: 'Table 2',
    hasQwk: true,
    summary:
      'Under ordinal-adjacent structured noise, GraDeCAR achieves the highest Macro-F1 across every single noise rate (0.1–0.5), peaking at 0.5548 (+12.3 pts over CleanLab at 20% noise).',
    rows: APTOS_STRUCTURED,
  },
  aptos_symmetric: {
    title: 'APTOS 2019 · Symmetric Noise',
    shortLabel: 'APTOS Symmetric (Table 3)',
    tableRef: 'Table 3',
    hasQwk: true,
    summary:
      'Under uniform symmetric corruption, GraDeCAR leads Macro-F1 at every noise rate (0.4931 → 0.4564) while maintaining stable Accuracy and QWK where competing methods degrade.',
    rows: APTOS_SYMMETRIC,
  },
  ham10000_symmetric: {
    title: 'HAM10000 · Symmetric Noise',
    shortLabel: 'HAM10000 Symmetric (Table 4)',
    tableRef: 'Table 4',
    hasQwk: false,
    summary:
      'Across 7 highly imbalanced dermatoscopic classes (58:1 ratio), GraDeCAR outperforms all baselines in both Accuracy and Macro-F1 across 10%–50% noise (0.6769 → 0.4769). QWK is omitted as lesion categories are non-ordinal.',
    rows: HAM10000_SYMMETRIC,
  },
};

const METHOD_STYLES: Record<string, { color: string; width: number; dash?: string }> = {
  'GraDeCAR (Ours)': { color: '#0f5c6e', width: 3.2 },
  CleanLab: { color: '#c26527', width: 2.1 },
  PSSCL: { color: '#5c6b73', width: 1.7, dash: '5 3' },
  'Co-correcting': { color: '#7c6a96', width: 1.7, dash: '3 3' },
  'Co-teaching': { color: '#9ca3af', width: 1.5, dash: '2 3' },
  ActiveNegLoss: { color: '#b48a78', width: 1.5, dash: '6 3' },
};

const METHODS_ORDER = [
  'GraDeCAR (Ours)',
  'CleanLab',
  'PSSCL',
  'Co-correcting',
  'Co-teaching',
  'ActiveNegLoss',
];

const RATES = [0.1, 0.2, 0.3, 0.4, 0.5];

export function Results() {
  const [activeTab, setActiveTab] = useState<BenchmarkTab>('aptos_structured');
  const [rateFilter, setRateFilter] = useState<number | 'all'>('all');
  const [hoveredMethod, setHoveredMethod] = useState<string | null>(null);

  const cfg = TAB_CONFIG[activeTab];

  // Compute best & second-best per (noiseRate, metric) for paper-exact formatting
  const rankings = useMemo(() => {
    const map: Record<string, { best: number; second: number }> = {};
    for (const rate of RATES) {
      const subset = cfg.rows.filter((r) => r.noiseRate === rate);
      for (const metric of ['accuracy', 'f1', 'qwk'] as const) {
        const vals = subset
          .map((r) => r[metric])
          .filter((v): v is number => v !== undefined)
          .sort((a, b) => b - a);
        if (vals.length >= 2) {
          map[`${rate}-${metric}`] = { best: vals[0], second: vals[1] };
        }
      }
    }
    return map;
  }, [cfg.rows]);

  const displayedRows = useMemo(
    () =>
      rateFilter === 'all'
        ? cfg.rows
        : cfg.rows.filter((r) => r.noiseRate === rateFilter),
    [cfg.rows, rateFilter],
  );

  // SVG chart geometry
  const W = 640;
  const H = 260;
  const pad = { top: 20, right: 24, bottom: 38, left: 50 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const allF1 = cfg.rows.map((r) => r.f1);
  const yMin = Math.max(0, Math.floor((Math.min(...allF1) - 0.05) * 10) / 10);
  const yMax = Math.min(1, Math.ceil((Math.max(...allF1) + 0.04) * 10) / 10);

  const xScale = (rate: number) =>
    pad.left + ((rate - 0.1) / 0.4) * plotW;
  const yScale = (val: number) =>
    pad.top + plotH - ((val - yMin) / Math.max(0.01, yMax - yMin)) * plotH;

  const yTicks = Array.from({ length: 5 }, (_, i) => yMin + ((yMax - yMin) * i) / 4);

  const renderMetricCell = (
    rate: number,
    metric: 'accuracy' | 'f1' | 'qwk',
    value: number | undefined,
  ) => {
    if (value === undefined) return '—';
    const rank = rankings[`${rate}-${metric}`];
    const isBest = rank && Math.abs(value - rank.best) < 1e-6;
    const isSecond = !isBest && rank && Math.abs(value - rank.second) < 1e-6;
    return (
      <span
        className={
          isBest
            ? 'font-bold text-[var(--color-ink)]'
            : isSecond
              ? 'underline decoration-[var(--color-ink-soft)] underline-offset-4 text-[var(--color-ink)]'
              : 'text-[var(--color-ink-soft)]'
        }
      >
        {value.toFixed(4)}
      </span>
    );
  };

  return (
    <section id="benchmarks" className="py-16 md:py-24 px-4 sm:px-6 bg-[var(--color-surface)] border-b border-[var(--color-border)] scroll-mt-16">
      <div className="container mx-auto max-w-6xl">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
          <div>
            <div className="font-mono text-xs uppercase tracking-widest text-[var(--color-teal)] mb-2">
              Quantitative Evaluation · Section 5
            </div>
            <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-[var(--color-ink)]">
              Benchmark Comparisons Across Noise Regimes
            </h2>
          </div>

          {/* Dataset / Noise Tabs */}
          <div className="inline-flex flex-wrap rounded-xl bg-[var(--color-muted)] p-1 border border-[var(--color-border)] text-xs font-medium">
            {(Object.keys(TAB_CONFIG) as BenchmarkTab[]).map((tabKey) => (
              <button
                key={tabKey}
                type="button"
                onClick={() => setActiveTab(tabKey)}
                className={`px-3.5 py-2 rounded-lg transition-colors cursor-pointer ${
                  activeTab === tabKey
                    ? 'bg-[var(--color-surface)] text-[var(--color-teal-dark)] shadow-xs font-semibold'
                    : 'text-[var(--color-ink-soft)] hover:text-[var(--color-ink)]'
                }`}
              >
                {TAB_CONFIG[tabKey].shortLabel}
              </button>
            ))}
          </div>
        </div>

        <p className="text-sm sm:text-base text-[var(--color-ink-soft)] mb-8 max-w-4xl leading-relaxed">
          {cfg.summary}
        </p>

        {/* Macro-F1 Curve Chart */}
        <div className="rounded-2xl bg-[var(--color-paper)] border border-[var(--color-border)] p-4 sm:p-6 mb-8">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h3 className="font-semibold text-sm sm:text-base text-[var(--color-ink)]">
                Macro-F1 Trajectory vs. Label Noise Rate — {cfg.title}
              </h3>
              <p className="text-xs text-[var(--color-ink-soft)]">
                Hover legend items to isolate a method's trajectory across 10%–50% corruption.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {METHODS_ORDER.map((m) => {
                const st = METHOD_STYLES[m];
                const active = hoveredMethod === null || hoveredMethod === m;
                return (
                  <button
                    key={m}
                    type="button"
                    onMouseEnter={() => setHoveredMethod(m)}
                    onMouseLeave={() => setHoveredMethod(null)}
                    onClick={() => setHoveredMethod(hoveredMethod === m ? null : m)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border transition-opacity cursor-pointer ${
                      m === 'GraDeCAR (Ours)'
                        ? 'bg-[var(--color-teal-soft)] border-[var(--color-teal)]/40 font-semibold text-[var(--color-teal-dark)]'
                        : 'bg-[var(--color-surface)] border-[var(--color-border)] text-[var(--color-ink-soft)]'
                    }`}
                    style={{ opacity: active ? 1 : 0.35 }}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full inline-block"
                      style={{ backgroundColor: st.color }}
                    />
                    {m}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="w-full overflow-x-auto">
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="w-full min-w-[460px] h-auto"
              role="img"
              aria-label={`Macro-F1 vs noise rate line chart for ${cfg.title}`}
            >
              {/* Horizontal Gridlines */}
              {yTicks.map((tick, idx) => {
                const y = yScale(tick);
                return (
                  <g key={idx}>
                    <line
                      x1={pad.left}
                      y1={y}
                      x2={W - pad.right}
                      y2={y}
                      stroke="#e4ddd3"
                      strokeDasharray="3 3"
                    />
                    <text
                      x={pad.left - 8}
                      y={y + 4}
                      textAnchor="end"
                      fontSize="11"
                      fill="#4b5262"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {tick.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {/* X-Axis ticks */}
              {RATES.map((rate) => {
                const x = xScale(rate);
                return (
                  <g key={rate}>
                    <line
                      x1={x}
                      y1={pad.top}
                      x2={x}
                      y2={H - pad.bottom}
                      stroke="#ece6de"
                    />
                    <text
                      x={x}
                      y={H - pad.bottom + 18}
                      textAnchor="middle"
                      fontSize="11"
                      fill="#4b5262"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {Math.round(rate * 100)}%
                    </text>
                  </g>
                );
              })}

              {/* Axis label */}
              <text
                x={pad.left + plotW / 2}
                y={H - 4}
                textAnchor="middle"
                fontSize="11"
                fill="#4b5262"
              >
                Label Noise Rate (η)
              </text>

              {/* Curves (draw GraDeCAR last so it stays on top) */}
              {[...METHODS_ORDER].reverse().map((method) => {
                const pts = RATES.map((rate) => {
                  const row = cfg.rows.find(
                    (r) => r.noiseRate === rate && r.method === method,
                  );
                  return { rate, f1: row ? row.f1 : 0 };
                });
                const st = METHOD_STYLES[method];
                const isDimmed = hoveredMethod !== null && hoveredMethod !== method;
                const d = pts
                  .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xScale(p.rate)} ${yScale(p.f1)}`)
                  .join(' ');
                return (
                  <g key={method} style={{ opacity: isDimmed ? 0.16 : 1 }} className="transition-opacity duration-200">
                    <path
                      d={d}
                      fill="none"
                      stroke={st.color}
                      strokeWidth={st.width}
                      strokeDasharray={st.dash}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    {pts.map((p) => (
                      <g key={p.rate}>
                        <circle
                          cx={xScale(p.rate)}
                          cy={yScale(p.f1)}
                          r={method === 'GraDeCAR (Ours)' ? 4.5 : 3}
                          fill={method === 'GraDeCAR (Ours)' ? '#ffffff' : st.color}
                          stroke={st.color}
                          strokeWidth={method === 'GraDeCAR (Ours)' ? 2.4 : 1.5}
                        >
                          <title>{`${method} @ ${Math.round(p.rate * 100)}% noise: Macro-F1 = ${p.f1.toFixed(4)}`}</title>
                        </circle>
                        {method === 'GraDeCAR (Ours)' && (
                          <text
                            x={xScale(p.rate)}
                            y={yScale(p.f1) - 10}
                            textAnchor="middle"
                            fontSize="10.5"
                            fontWeight="600"
                            fill="#0a4250"
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {p.f1.toFixed(3)}
                          </text>
                        )}
                      </g>
                    ))}
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        {/* Full Publication Table */}
        <div className="rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)] overflow-hidden">
          <div className="px-5 py-4 bg-[var(--color-paper)] border-b border-[var(--color-border)] flex flex-wrap items-center justify-between gap-3">
            <div className="text-xs sm:text-sm font-medium text-[var(--color-ink)]">
              <strong>{cfg.tableRef}:</strong> {cfg.title}{' '}
              <span className="text-[var(--color-ink-soft)] font-normal">
                (<strong>bold</strong> = best, <span className="underline">underlined</span> =
                second-best)
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5 text-xs font-mono">
              <button
                type="button"
                onClick={() => setRateFilter('all')}
                className={`px-2.5 py-1 rounded-md cursor-pointer transition-colors ${
                  rateFilter === 'all'
                    ? 'bg-[var(--color-ink)] text-white'
                    : 'bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-ink-soft)] hover:border-[var(--color-teal)]'
                }`}
              >
                All
              </button>
              {RATES.map((rate) => (
                <button
                  key={rate}
                  type="button"
                  onClick={() => setRateFilter(rate)}
                  className={`px-2.5 py-1 rounded-md cursor-pointer transition-colors ${
                    rateFilter === rate
                      ? 'bg-[var(--color-teal)] text-white'
                      : 'bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-ink-soft)] hover:border-[var(--color-teal)]'
                  }`}
                >
                  {rate.toFixed(1)}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-[var(--color-border)] bg-[var(--color-paper)]/60 text-xs font-mono uppercase tracking-wider text-[var(--color-ink-soft)]">
                  <th className="py-3 px-4">Noise Rate</th>
                  <th className="py-3 px-4">Method</th>
                  <th className="py-3 px-4 text-right">Accuracy ↑</th>
                  <th className="py-3 px-4 text-right">Macro-F1 ↑</th>
                  {cfg.hasQwk && <th className="py-3 px-4 text-right">QWK ↑</th>}
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--color-border)]/70">
                {displayedRows.map((row, idx) => {
                  const isOurs = row.method === 'GraDeCAR (Ours)';
                  const showRate =
                    idx === 0 || displayedRows[idx - 1].noiseRate !== row.noiseRate;
                  return (
                    <tr
                      key={`${row.noiseRate}-${row.method}`}
                      className={
                        isOurs
                          ? 'bg-[var(--color-teal-soft)]/70'
                          : 'hover:bg-[var(--color-paper)]/70'
                      }
                    >
                      <td className="py-2.5 px-4 font-mono text-xs text-[var(--color-ink-soft)] tabular-nums">
                        {showRate ? `${(row.noiseRate * 100).toFixed(0)}% (${row.noiseRate.toFixed(1)})` : ''}
                      </td>
                      <td
                        className={`py-2.5 px-4 ${
                          isOurs
                            ? 'font-semibold text-[var(--color-teal-dark)]'
                            : 'text-[var(--color-ink)]'
                        }`}
                      >
                        {row.method}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono text-xs sm:text-sm tabular-nums">
                        {renderMetricCell(row.noiseRate, 'accuracy', row.accuracy)}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono text-xs sm:text-sm tabular-nums">
                        {renderMetricCell(row.noiseRate, 'f1', row.f1)}
                      </td>
                      {cfg.hasQwk && (
                        <td className="py-2.5 px-4 text-right font-mono text-xs sm:text-sm tabular-nums">
                          {renderMetricCell(row.noiseRate, 'qwk', row.qwk)}
                        </td>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}
