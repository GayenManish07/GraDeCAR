import { motion } from 'motion/react';
import { ExternalLink, PlayCircle } from 'lucide-react';
import { YOUTUBE_EMBED_URL, YOUTUBE_WATCH_URL } from '../data/paperData';

const TALK_HIGHLIGHTS = [
  {
    label: 'Problem Setup',
    text: 'Why annotation ambiguity and severe class imbalance cause standard networks to memorize clinical label errors.',
  },
  {
    label: 'GraDeCAR Pipeline',
    text: 'Walkthrough of 3-fold CleanLab early stopping, dual inductive biases with Mixup, 90% agreement relabeling, and epoch annealing.',
  },
  {
    label: 'Key Empirical Findings',
    text: 'Comparative macro-F1 results across APTOS 2019 (structured & symmetric) and HAM10000, plus ablation insights.',
  },
];

export function Presentation() {
  return (
    <section
      id="presentation"
      className="py-16 md:py-22 px-4 sm:px-6 bg-[var(--color-muted)]/60 border-b border-[var(--color-border)] scroll-mt-16"
    >
      <div className="container mx-auto max-w-5xl">
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: '-80px' }}
          transition={{ duration: 0.45 }}
        >
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-7">
            <div>
              <div className="inline-flex items-center gap-1.5 font-mono text-xs uppercase tracking-widest text-[var(--color-amber)] mb-2">
                <PlayCircle className="w-3.5 h-3.5" />
                Oral Presentation · WACV Workshops 2026
              </div>
              <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-[var(--color-ink)]">
                Watch the Paper Talk
              </h2>
            </div>

            <a
              href={YOUTUBE_WATCH_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-xs font-mono font-medium px-3.5 py-2 rounded-full bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-ink)] hover:border-[var(--color-teal)] hover:text-[var(--color-teal-dark)] transition-colors self-start sm:self-auto"
            >
              <span>Open on YouTube</span>
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          </div>

          <div className="rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)] p-3 sm:p-5 shadow-xs">
            <div className="relative w-full aspect-video rounded-xl overflow-hidden bg-[#161922] border border-[var(--color-border)]">
              <iframe
                src={YOUTUBE_EMBED_URL}
                title="GraDeCAR — WACVW 2026 Oral Presentation"
                className="absolute inset-0 w-full h-full"
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                referrerPolicy="strict-origin-when-cross-origin"
                allowFullScreen
                loading="lazy"
              />
            </div>

            <div className="grid md:grid-cols-3 gap-4 mt-5 pt-5 border-t border-[var(--color-border)]">
              {TALK_HIGHLIGHTS.map((item) => (
                <div key={item.label} className="space-y-1">
                  <div className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-teal)] font-semibold">
                    {item.label}
                  </div>
                  <p className="text-xs text-[var(--color-ink-soft)] leading-relaxed">
                    {item.text}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
