import { useState } from 'react';
import { AlertTriangle, Compass, ShieldCheck } from 'lucide-react';
import { ABLATION_RESULTS } from '../data/paperData';

type MetricKey = 'f1' | 'accuracy' | 'qwk';

const METRIC_LABELS: Record<MetricKey, string> = {
  f1: 'Macro-F1',
  accuracy: 'Accuracy',
  qwk: 'Quadratic Weighted Kappa (QWK)',
};

export function Ablations() {
  const [metric, setMetric] = useState<MetricKey>('f1');
  const fullEntry = ABLATION_RESULTS[0];

  const formatDelta = (val: number, base: number) => {
    const diff = val - base;
    const sign = diff >= 0 ? '+' : '';
    const color =
      diff < -0.005
        ? 'text-[#a33b20]'
        : diff > 0.005
          ? 'text-[var(--color-teal-dark)]'
          : 'text-[var(--color-ink-soft)]';
    return (
      <span className={`ml-1.5 font-mono text-[11px] ${color}`}>
        ({sign}
        {diff.toFixed(4)})
      </span>
    );
  };

  return (
    <section id="ablations" className="py-16 md:py-24 px-4 sm:px-6 bg-[var(--color-paper)] border-b border-[var(--color-border)] scroll-mt-16">
      <div className="container mx-auto max-w-6xl">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
          <div>
            <div className="font-mono text-xs uppercase tracking-widest text-[var(--color-teal)] mb-2">
              Component Analysis · Section 5.1 & Section 6
            </div>
            <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-[var(--color-ink)]">
              Ablation Studies & Clinical Discussion
            </h2>
          </div>

          <div className="inline-flex rounded-xl bg-[var(--color-muted)] p-1 border border-[var(--color-border)] text-xs font-medium">
            {(['f1', 'accuracy', 'qwk'] as MetricKey[]).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMetric(m)}
                className={`px-3.5 py-2 rounded-lg transition-colors cursor-pointer ${
                  metric === m
                    ? 'bg-[var(--color-surface)] text-[var(--color-teal-dark)] shadow-xs font-semibold'
                    : 'text-[var(--color-ink-soft)] hover:text-[var(--color-ink)]'
                }`}
              >
                {m === 'f1' ? 'Macro-F1' : m === 'accuracy' ? 'Accuracy' : 'QWK'}
              </button>
            ))}
          </div>
        </div>

        {/* Table 5 Ablation Table */}
        <div className="rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)] overflow-hidden mb-10">
          <div className="px-5 py-4 bg-[var(--color-paper)]/80 border-b border-[var(--color-border)] flex flex-wrap items-center justify-between gap-2 text-xs sm:text-sm">
            <span>
              <strong>Table 5:</strong> APTOS 2019 Symmetric Noise Ablations — displaying{' '}
              <strong className="text-[var(--color-teal-dark)]">{METRIC_LABELS[metric]}</strong>
            </span>
            <span className="font-mono text-xs text-[var(--color-ink-soft)]">
              Δ shown relative to GraDeCAR (Full)
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-[var(--color-border)] text-xs font-mono uppercase tracking-wider text-[var(--color-ink-soft)] bg-[var(--color-paper)]/50">
                  <th className="py-3 px-4">Configuration</th>
                  <th className="py-3 px-4 hidden lg:table-cell">What Changes</th>
                  <th className="py-3 px-4 text-right">10% Noise (0.1)</th>
                  <th className="py-3 px-4 text-right">30% Noise (0.3)</th>
                  <th className="py-3 px-4 text-right">50% Noise (0.5)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--color-border)]/70">
                {ABLATION_RESULTS.map((row) => {
                  const vals = row[metric];
                  const baseVals = fullEntry[metric];
                  return (
                    <tr
                      key={row.configuration}
                      className={
                        row.isFull
                          ? 'bg-[var(--color-teal-soft)]/70'
                          : 'hover:bg-[var(--color-paper)]/60'
                      }
                    >
                      <td
                        className={`py-3 px-4 whitespace-nowrap ${
                          row.isFull
                            ? 'font-semibold text-[var(--color-teal-dark)]'
                            : 'font-medium text-[var(--color-ink)]'
                        }`}
                      >
                        {row.configuration}
                      </td>
                      <td className="py-3 px-4 text-xs text-[var(--color-ink-soft)] hidden lg:table-cell max-w-md">
                        {row.description}
                      </td>
                      {[0, 1, 2].map((i) => (
                        <td
                          key={i}
                          className="py-3 px-4 text-right font-mono text-xs sm:text-sm tabular-nums whitespace-nowrap"
                        >
                          <span className={row.isFull ? 'font-bold text-[var(--color-ink)]' : 'text-[var(--color-ink)]'}>
                            {vals[i].toFixed(4)}
                          </span>
                          {!row.isFull && formatDelta(vals[i], baseVals[i])}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Discussion: Strengths, Limitations & Clinical Considerations (Section 6) */}
        <div className="grid md:grid-cols-3 gap-5">
          <div className="p-5 sm:p-6 rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)]">
            <div className="w-10 h-10 rounded-lg bg-[var(--color-teal-soft)] text-[var(--color-teal)] flex items-center justify-center mb-4">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <h3 className="font-serif text-xl font-semibold text-[var(--color-ink)] mb-2">
              Why Every Component Matters
            </h3>
            <p className="text-sm text-[var(--color-ink-soft)] leading-relaxed">
              At 50% noise, removing Mixup drops Macro-F1 by <strong className="text-[var(--color-ink)]">9.4 pts</strong>,
              unilateral CNN relabeling drops it by <strong className="text-[var(--color-ink)]">8.2 pts</strong>,
              removing annealing drops it by <strong className="text-[var(--color-ink)]">6.7 pts</strong>,
              and skipping final weight-reset retraining drops it by <strong className="text-[var(--color-ink)]">6.2 pts</strong>.
              Early-round relabeling precision outweighs late-round quantity.
            </p>
          </div>

          <div className="p-5 sm:p-6 rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)]">
            <div className="w-10 h-10 rounded-lg bg-[var(--color-amber-soft)] text-[var(--color-amber)] flex items-center justify-center mb-4">
              <AlertTriangle className="w-5 h-5" />
            </div>
            <h3 className="font-serif text-xl font-semibold text-[var(--color-ink)] mb-2">
              Limitations & Failure Modes
            </h3>
            <p className="text-sm text-[var(--color-ink-soft)] leading-relaxed">
              Evaluations rely primarily on synthetic corruption rather than multi-grader clinical
              disagreement labels. Late rounds exhibit declining relabeling precision as remaining
              samples become highly ambiguous, and dual-model iterative retraining incurs higher
              compute overhead and requires probability recalibration before clinical triage use.
            </p>
          </div>

          <div className="p-5 sm:p-6 rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)]">
            <div className="w-10 h-10 rounded-lg bg-[var(--color-muted)] text-[var(--color-ink)] flex items-center justify-center mb-4">
              <Compass className="w-5 h-5" />
            </div>
            <h3 className="font-serif text-xl font-semibold text-[var(--color-ink)] mb-2">
              Future Directions
            </h3>
            <p className="text-sm text-[var(--color-ink-soft)] leading-relaxed">
              Promising extensions include evaluating on multi-rater clinical datasets with
              disagreement metadata, lightweight shared-backbone variants for hospital deployment,
              adaptive uncertainty-calibrated relabeling thresholds, domain-shift robustness, and
              adapting GraDeCAR to pixel-wise noisy medical image segmentation.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
