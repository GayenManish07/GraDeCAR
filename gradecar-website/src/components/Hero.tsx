import { motion } from 'motion/react';
import { ArrowDownRight, BarChart3, FileText, Github, PlayCircle, Quote } from 'lucide-react';
import { AUTHORS, PAPER_PDF_URL } from '../data/paperData';

const headlineStats = [
  {
    metric: '0.5548',
    label: 'Peak Macro-F1 (APTOS 2019)',
    detail: '20% structured noise vs. 0.4320 CleanLab',
  },
  {
    metric: '0.6769',
    label: 'Peak Macro-F1 (HAM10000)',
    detail: '10% symmetric noise vs. 0.6223 CleanLab',
  },
  {
    metric: '+5% avg',
    label: 'Macro-F1 Improvement',
    detail: 'Up to +8–10 pts under medium-to-high noise',
  },
  {
    metric: '10%–50%',
    label: 'Tested Label Corruption',
    detail: 'Both ordinal structured & uniform symmetric noise',
  },
];

export function Hero() {
  return (
    <section className="pt-14 pb-16 md:pt-20 md:pb-24 px-4 sm:px-6 border-b border-[var(--color-border)] bg-[var(--color-paper)]">
      <div className="container mx-auto max-w-5xl">
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45 }}
          className="text-center"
        >
          <div className="inline-flex flex-wrap items-center justify-center gap-2 px-3.5 py-1.5 rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] text-xs font-mono tracking-wide text-[var(--color-teal-dark)] mb-7">
            <span>IEEE/CVF WACV Workshops (WACVW) 2026</span>
            <span className="text-[var(--color-border)]">•</span>
            <span className="text-[var(--color-ink-soft)]">pp. 369–378</span>
          </div>

          <h1 className="font-serif text-3xl sm:text-5xl lg:text-[3.45rem] font-semibold tracking-tight text-[var(--color-ink)] leading-[1.12] max-w-4xl mx-auto mb-6">
            GraDeCAR: Gradual Denoising by{' '}
            <span className="text-[var(--color-teal)]">
              Contrastive Agreement-based Relabeling
            </span>{' '}
            for Tackling Label Noise in Medical Imaging
          </h1>

          <p className="text-base sm:text-lg text-[var(--color-ink-soft)] max-w-3xl mx-auto mb-9 leading-relaxed">
            A progressive, backbone-agnostic denoising framework combining early-stopping CleanLab
            filtering, dual complementary learners with Mixup regularization, conservative agreement
            relabeling, linear epoch annealing, and from-scratch retraining.
          </p>

          {/* Authors */}
          <div className="grid sm:grid-cols-3 gap-4 max-w-3xl mx-auto mb-9">
            {AUTHORS.map((author) => (
              <div
                key={author.name}
                className="px-4 py-3 rounded-xl bg-[var(--color-surface)] border border-[var(--color-border)]"
              >
                <div className="font-semibold text-[var(--color-ink)] text-sm sm:text-base">
                  {author.name}
                </div>
                <div className="text-xs text-[var(--color-ink-soft)] mt-0.5">
                  {author.affiliation}
                </div>
                <a
                  href={`mailto:${author.email}`}
                  className="inline-block font-mono text-[11px] text-[var(--color-teal)] hover:underline mt-1"
                >
                  {author.email}
                </a>
              </div>
            ))}
          </div>

          {/* Primary Actions */}
          <div className="flex flex-wrap items-center justify-center gap-3 mb-14">
            <a
              href={PAPER_PDF_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[var(--color-teal)] text-white text-sm font-medium hover:bg-[var(--color-teal-dark)] transition-colors"
            >
              <FileText className="w-4 h-4" />
              Read Paper (PDF)
            </a>
            <a
              href="#presentation"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[var(--color-amber)] text-white text-sm font-medium hover:opacity-90 transition-opacity"
            >
              <PlayCircle className="w-4 h-4" />
              Watch Oral Talk
            </a>
            <a
              href="https://github.com/GayenManish07/GraDeCAR"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[var(--color-ink)] text-[var(--color-paper)] text-sm font-medium hover:bg-[var(--color-teal)] transition-colors"
            >
              <Github className="w-4 h-4" />
              GitHub Repository
            </a>
            <a
              href="#benchmarks"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[var(--color-surface)] text-[var(--color-ink)] border border-[var(--color-border)] text-sm font-medium hover:border-[var(--color-teal)] transition-colors"
            >
              <BarChart3 className="w-4 h-4" />
              Benchmarks
            </a>
            <a
              href="#cite"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[var(--color-surface)] text-[var(--color-ink)] border border-[var(--color-border)] text-sm font-medium hover:border-[var(--color-teal)] transition-colors"
            >
              <Quote className="w-4 h-4" />
              BibTeX
            </a>
          </div>
        </motion.div>

        {/* Quantitative Summary Strip */}
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, delay: 0.1 }}
          className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4 mb-12"
        >
          {headlineStats.map((item) => (
            <div
              key={item.label}
              className="p-4 sm:p-5 rounded-xl bg-[var(--color-surface)] border border-[var(--color-border)]"
            >
              <div className="font-mono text-2xl sm:text-3xl font-semibold text-[var(--color-teal)] tabular-nums">
                {item.metric}
              </div>
              <div className="text-xs sm:text-sm font-semibold text-[var(--color-ink)] mt-1">
                {item.label}
              </div>
              <div className="text-xs text-[var(--color-ink-soft)] mt-1 leading-snug">
                {item.detail}
              </div>
            </div>
          ))}
        </motion.div>

        {/* Teaser Figure 1 */}
        <motion.figure
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.16 }}
          className="rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)] p-4 sm:p-7 shadow-xs"
        >
          <div className="flex items-center justify-between text-xs font-mono uppercase tracking-wider text-[var(--color-ink-soft)] mb-4">
            <span>Figure 1 · System Architecture</span>
            <a
              href="#methodology"
              className="inline-flex items-center gap-1 text-[var(--color-teal)] hover:underline"
            >
              Detailed walkthrough <ArrowDownRight className="w-3.5 h-3.5" />
            </a>
          </div>
          <div className="w-full bg-[var(--color-paper)] rounded-xl border border-[var(--color-border)]/70 p-4 sm:p-6 flex items-center justify-center">
            <img
              src="arch_final.png"
              alt="Overall schematic of the proposed Gradual Denoising by Contrastive Agreement-based Relabeling (GraDeCAR) framework"
              className="w-full max-h-[380px] object-contain"
            />
          </div>
          <figcaption className="mt-4 text-sm text-[var(--color-ink-soft)] leading-relaxed">
            <strong className="font-serif text-[var(--color-ink)]">Figure 1.</strong> Overall
            schematic of <strong className="text-[var(--color-ink)]">GraDeCAR</strong>. Pristine
            samples are isolated via early-stopping K-fold CleanLab, used to train a Mixup-augmented
            contrastive branch alongside a discriminative CNN branch, iteratively expanded via
            conservative dual-model agreement over 10 annealed rounds, and fused at inference by
            averaging both softmax distributions.
          </figcaption>
        </motion.figure>
      </div>
    </section>
  );
}
