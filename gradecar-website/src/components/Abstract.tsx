import { useState } from 'react';
import { motion } from 'motion/react';
import {
  APTOS_CLASSES,
  HAM10000_CLASSES,
  computeNoiseMatrix,
} from '../data/paperData';

const CONTRIBUTIONS = [
  {
    num: '01',
    title: 'Progressive Conservative Denoising',
    body: 'Combines early-stopping pristine sample selection, Mixup regularization, and conservative agreement relabeling to mitigate both high label noise (up to 50%) and severe medical class imbalance.',
  },
  {
    num: '02',
    title: 'Dual Complementary Inductive Biases',
    body: 'Trains a supervised contrastive learner and a discriminative CNN in parallel with no shared weights, capturing complementary representation-level and decision-boundary cues to prevent confirmation bias.',
  },
  {
    num: '03',
    title: 'Comprehensive Medical Benchmarks',
    body: 'Demonstrates consistent macro-F1 superiority across APTOS 2019 (ordinal DR grading under structured & symmetric noise) and HAM10000 (7-class dermatoscopic lesions under 58:1 imbalance).',
  },
];

const NOISE_RATES = [0.1, 0.2, 0.3, 0.4, 0.5];

export function Abstract() {
  const [selectedDataset, setSelectedDataset] = useState<'aptos' | 'ham10000'>('aptos');
  const [noiseType, setNoiseType] = useState<'structured' | 'symmetric'>('structured');
  const [noiseRate, setNoiseRate] = useState<number>(0.3);

  const activeClasses = selectedDataset === 'aptos' ? APTOS_CLASSES : HAM10000_CLASSES;
  const totalSamples = activeClasses.reduce((sum, c) => sum + c.count, 0);
  const maxCount = Math.max(...activeClasses.map((c) => c.count));
  const minCount = Math.min(...activeClasses.map((c) => c.count));
  const imbalanceRatio = (maxCount / minCount).toFixed(1);

  const matrix = computeNoiseMatrix(noiseType, noiseRate, 5);

  return (
    <section id="abstract" className="py-16 md:py-24 px-4 sm:px-6 bg-[var(--color-surface)] border-b border-[var(--color-border)]">
      <div className="container mx-auto max-w-6xl">
        {/* Abstract + Core Contributions */}
        <div className="grid lg:grid-cols-12 gap-10 mb-20">
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-80px' }}
            transition={{ duration: 0.45 }}
            className="lg:col-span-7"
          >
            <div className="font-mono text-xs uppercase tracking-widest text-[var(--color-teal)] mb-2">
              Abstract & Motivation
            </div>
            <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-[var(--color-ink)] mb-6">
              Why Label Noise Breaks Clinical Classifiers
            </h2>
            <div className="space-y-4 text-[var(--color-ink-soft)] leading-relaxed text-[15.5px]">
              <p>
                Incorrect or noisy labels pose a major predicament in AI-based medical image
                classification, where subtle inter-class visual cues, clinician fatigue, and
                inter-observer variability make annotation errors pervasive. Deep neural networks
                readily memorize corrupted labels, learning spurious patterns that silently degrade
                clinical reliability.
              </p>
              <p>
                We propose{' '}
                <strong className="text-[var(--color-ink)] font-semibold">
                  Gradual Denoising by Contrastive Agreement-based Relabeling (GraDeCAR)
                </strong>
                , which progressively purifies noisy datasets through complementary strategies:
                identifying an initial pristine subset via early stopping, training dual models with
                distinct inductive biases under Mixup augmentation, and conservatively relabeling
                non-confident instances only when both branches reach high-confidence consensus.
              </p>
              <p>
                Because the confident pool grows monotonically across relabeling rounds while
                training epochs anneal linearly, models explore a wider, cleaner feature space
                without overfitting late ambiguous pseudo-labels — yielding an average improvement
                of up to <strong className="text-[var(--color-ink)] font-semibold">5% in macro-F1</strong>{' '}
                over competing LNL baselines.
              </p>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-80px' }}
            transition={{ duration: 0.45, delay: 0.08 }}
            className="lg:col-span-5 space-y-3.5"
          >
            <div className="font-mono text-xs uppercase tracking-widest text-[var(--color-amber)] mb-2">
              Paper Contributions
            </div>
            {CONTRIBUTIONS.map((item) => (
              <div
                key={item.num}
                className="p-4 sm:p-5 rounded-xl bg-[var(--color-paper)] border border-[var(--color-border)]"
              >
                <div className="flex items-baseline gap-2.5 mb-1.5">
                  <span className="font-mono text-xs font-semibold text-[var(--color-teal)]">
                    {item.num}
                  </span>
                  <h3 className="font-semibold text-sm sm:text-base text-[var(--color-ink)]">
                    {item.title}
                  </h3>
                </div>
                <p className="text-xs sm:text-sm text-[var(--color-ink-soft)] leading-relaxed">
                  {item.body}
                </p>
              </div>
            ))}
          </motion.div>
        </div>

        {/* Interactive Data Imbalance & Noise Transition Matrix Explorer */}
        <div id="data-noise" className="scroll-mt-24 pt-4">
          <div className="mb-8">
            <div className="font-mono text-xs uppercase tracking-widest text-[var(--color-teal)] mb-2">
              Clinical Challenge · Sections 4.1 & 4.2
            </div>
            <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-[var(--color-ink)]">
              Class Imbalance & Synthetic Label Corruption
            </h2>
          </div>

          <div className="grid lg:grid-cols-2 gap-6">
            {/* Left: Table 1 Class Imbalance Explorer */}
            <div className="rounded-2xl bg-[var(--color-paper)] border border-[var(--color-border)] p-5 sm:p-6 flex flex-col justify-between">
              <div>
                <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                  <div>
                    <h3 className="font-semibold text-base text-[var(--color-ink)]">
                      Dataset Class Distribution (Table 1)
                    </h3>
                    <p className="text-xs text-[var(--color-ink-soft)] mt-0.5">
                      Severe skew makes accuracy misleading — macro-F1 weights every class equally.
                    </p>
                  </div>
                  <div className="inline-flex rounded-lg bg-[var(--color-muted)] p-1 border border-[var(--color-border)] text-xs font-medium">
                    <button
                      type="button"
                      onClick={() => setSelectedDataset('aptos')}
                      className={`px-3 py-1 rounded-md transition-colors cursor-pointer ${
                        selectedDataset === 'aptos'
                          ? 'bg-[var(--color-surface)] text-[var(--color-teal-dark)] shadow-xs font-semibold'
                          : 'text-[var(--color-ink-soft)] hover:text-[var(--color-ink)]'
                      }`}
                    >
                      APTOS 2019
                    </button>
                    <button
                      type="button"
                      onClick={() => setSelectedDataset('ham10000')}
                      className={`px-3 py-1 rounded-md transition-colors cursor-pointer ${
                        selectedDataset === 'ham10000'
                          ? 'bg-[var(--color-surface)] text-[var(--color-teal-dark)] shadow-xs font-semibold'
                          : 'text-[var(--color-ink-soft)] hover:text-[var(--color-ink)]'
                      }`}
                    >
                      HAM10000
                    </button>
                  </div>
                </div>

                <div className="flex flex-wrap gap-3 mb-5 text-xs font-mono">
                  <span className="px-2.5 py-1 rounded-md bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-ink)]">
                    Total: <strong>{totalSamples.toLocaleString()}</strong> images
                  </span>
                  <span className="px-2.5 py-1 rounded-md bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-ink)]">
                    Classes: <strong>{activeClasses.length}</strong>{' '}
                    ({selectedDataset === 'aptos' ? 'ordinal' : 'non-ordinal'})
                  </span>
                  <span className="px-2.5 py-1 rounded-md bg-[var(--color-amber-soft)] border border-[var(--color-amber)]/30 text-[var(--color-amber)]">
                    Max/Min ratio: <strong>{imbalanceRatio}:1</strong>
                  </span>
                  <span className="px-2.5 py-1 rounded-md bg-[var(--color-teal-soft)] border border-[var(--color-teal)]/30 text-[var(--color-teal-dark)]">
                    Split:{' '}
                    <strong>
                      {selectedDataset === 'aptos'
                        ? '80/10/10 (2,929 / 367 / 366)'
                        : '80/20 (8,012 / 2,003)'}
                    </strong>
                  </span>
                </div>

                <div className="space-y-3">
                  {activeClasses.map((cls) => {
                    const widthPct = Math.max(3, (cls.count / maxCount) * 100);
                    return (
                      <div key={cls.shortLabel}>
                        <div className="flex items-baseline justify-between text-xs mb-1">
                          <span className="font-medium text-[var(--color-ink)]">{cls.label}</span>
                          <span className="font-mono text-[var(--color-ink-soft)] tabular-nums">
                            {cls.count.toLocaleString()}{' '}
                            <span className="text-[11px] opacity-75">
                              ({((cls.count / totalSamples) * 100).toFixed(1)}%)
                            </span>
                          </span>
                        </div>
                        <div className="h-2.5 w-full rounded-full bg-[var(--color-muted)] overflow-hidden">
                          <div
                            className="h-full rounded-full bg-[var(--color-teal)] transition-all duration-300"
                            style={{ width: `${widthPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <p className="mt-5 pt-4 border-t border-[var(--color-border)] text-xs text-[var(--color-ink-soft)] leading-relaxed">
                {selectedDataset === 'aptos'
                  ? 'APTOS 2019 contains retinal fundus photographs graded 0–4 by Diabetic Retinopathy severity. Because grades are ordinal, we report Quadratic Weighted Kappa (QWK) alongside Accuracy and Macro-F1.'
                  : 'HAM10000 contains 10,015 dermatoscopic RGB images across 7 diagnostic skin lesion categories. Since diagnostic categories are non-ordinal, we evaluate using Accuracy and Macro-F1.'}
              </p>
            </div>

            {/* Right: Interactive Noise Transition Matrix (Figure 5) */}
            <div className="rounded-2xl bg-[var(--color-paper)] border border-[var(--color-border)] p-5 sm:p-6 flex flex-col justify-between">
              <div>
                <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                  <div>
                    <h3 className="font-semibold text-base text-[var(--color-ink)]">
                      Noise Transition Matrix Explorer (Fig. 5)
                    </h3>
                    <p className="text-xs text-[var(--color-ink-soft)] mt-0.5">
                      Entry P[i, j] = probability true grade i is corrupted to observed label j.
                    </p>
                  </div>
                  <div className="inline-flex rounded-lg bg-[var(--color-muted)] p-1 border border-[var(--color-border)] text-xs font-medium">
                    <button
                      type="button"
                      onClick={() => setNoiseType('structured')}
                      className={`px-3 py-1 rounded-md transition-colors cursor-pointer ${
                        noiseType === 'structured'
                          ? 'bg-[var(--color-surface)] text-[var(--color-teal-dark)] shadow-xs font-semibold'
                          : 'text-[var(--color-ink-soft)] hover:text-[var(--color-ink)]'
                      }`}
                    >
                      Structured
                    </button>
                    <button
                      type="button"
                      onClick={() => setNoiseType('symmetric')}
                      className={`px-3 py-1 rounded-md transition-colors cursor-pointer ${
                        noiseType === 'symmetric'
                          ? 'bg-[var(--color-surface)] text-[var(--color-teal-dark)] shadow-xs font-semibold'
                          : 'text-[var(--color-ink-soft)] hover:text-[var(--color-ink)]'
                      }`}
                    >
                      Symmetric
                    </button>
                  </div>
                </div>

                {/* Noise Rate Selector */}
                <div className="flex items-center justify-between gap-2 mb-5">
                  <span className="text-xs font-medium text-[var(--color-ink-soft)]">
                    Noise rate (η):
                  </span>
                  <div className="flex gap-1.5">
                    {NOISE_RATES.map((rate) => (
                      <button
                        key={rate}
                        type="button"
                        onClick={() => setNoiseRate(rate)}
                        className={`px-2.5 py-1 rounded-md font-mono text-xs transition-colors cursor-pointer ${
                          noiseRate === rate
                            ? 'bg-[var(--color-teal)] text-white font-semibold'
                            : 'bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-ink-soft)] hover:border-[var(--color-teal)]'
                        }`}
                      >
                        {Math.round(rate * 100)}%
                      </button>
                    ))}
                  </div>
                </div>

                {/* 5x5 Heatmap */}
                <div className="overflow-x-auto">
                  <div className="min-w-[300px]">
                    <div className="grid grid-cols-6 gap-1.5 text-center font-mono text-[11px] text-[var(--color-ink-soft)] mb-1.5">
                      <div className="text-left pl-1">True \ Obs</div>
                      {[0, 1, 2, 3, 4].map((c) => (
                        <div key={c} className="font-semibold">
                          C{c}
                        </div>
                      ))}
                    </div>
                    <div className="space-y-1.5">
                      {matrix.map((row, i) => (
                        <div key={i} className="grid grid-cols-6 gap-1.5 items-center">
                          <div className="font-mono text-[11px] font-semibold text-[var(--color-ink-soft)] pl-1">
                            C{i}
                          </div>
                          {row.map((val, j) => {
                            const isDiag = i === j;
                            const isAdj = Math.abs(i - j) === 1;
                            const bg = isDiag
                              ? `rgba(15, 92, 110, ${Math.min(0.95, 0.28 + val * 0.75)})`
                              : isAdj && noiseType === 'structured'
                                ? `rgba(194, 101, 39, ${Math.min(0.88, 0.18 + val * 2.4)})`
                                : `rgba(15, 92, 110, ${Math.min(0.45, 0.05 + val * 1.8)})`;
                            const textColor =
                              (isDiag && val > 0.42) ||
                              (isAdj && noiseType === 'structured' && val > 0.18)
                                ? '#ffffff'
                                : 'var(--color-ink)';
                            return (
                              <div
                                key={j}
                                className="py-2.5 rounded-md text-center font-mono text-xs font-medium tabular-nums transition-all duration-200 border border-black/5"
                                style={{ backgroundColor: bg, color: textColor }}
                                title={`P(observed=${j} | true=${i}) = ${val.toFixed(3)}`}
                              >
                                {val.toFixed(2)}
                              </div>
                            );
                          })}
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              <p className="mt-5 pt-4 border-t border-[var(--color-border)] text-xs text-[var(--color-ink-soft)] leading-relaxed">
                {noiseType === 'structured'
                  ? 'Structured noise mimics real clinical grading ambiguity: adjacent DR severity grades (highlighted in amber) carry 80% of the off-diagonal corruption mass, while distant grades are rarely confused.'
                  : 'Symmetric noise redistributes label corruption uniformly across all incorrect classes (η / (C − 1) each), testing resilience against unstructured annotation errors.'}
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
