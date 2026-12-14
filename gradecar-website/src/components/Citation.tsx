import { useState } from 'react';
import { Check, Copy, ExternalLink, Terminal } from 'lucide-react';
import { BIBTEX_STRING, PAPER_PDF_URL } from '../data/paperData';

const QUICKSTART_CMD = `git clone https://github.com/GayenManish07/GraDeCAR.git
cd GraDeCAR && pip install -r requirements.txt

python main.py \\
  --data_dir /path/to/aptos_2019 \\
  --num_classes 5 \\
  --noise_type structured \\
  --noise_rate 0.3 \\
  --batch_size 32 \\
  --n_epochs 30 \\
  --seed 7`;

export function Citation() {
  const [copiedBib, setCopiedBib] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);

  const handleCopy = async (text: string, setter: (v: boolean) => void) => {
    try {
      await navigator.clipboard.writeText(text);
      setter(true);
      setTimeout(() => setter(false), 2000);
    } catch {
      setter(false);
    }
  };

  return (
    <section id="cite" className="py-16 md:py-24 px-4 sm:px-6 bg-[var(--color-surface)] scroll-mt-16">
      <div className="container mx-auto max-w-6xl">
        <div className="mb-8">
          <div className="font-mono text-xs uppercase tracking-widest text-[var(--color-teal)] mb-2">
            Reproducibility & Citation
          </div>
          <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-[var(--color-ink)]">
            Quick Start & BibTeX
          </h2>
        </div>

        <div className="grid lg:grid-cols-2 gap-6">
          {/* Quick Start */}
          <div className="rounded-2xl bg-[var(--color-paper)] border border-[var(--color-border)] p-5 sm:p-6 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between gap-2 mb-3">
                <div className="inline-flex items-center gap-2 text-sm font-semibold text-[var(--color-ink)]">
                  <Terminal className="w-4 h-4 text-[var(--color-teal)]" />
                  Run Locally (PyTorch)
                </div>
                <button
                  type="button"
                  onClick={() => handleCopy(QUICKSTART_CMD, setCopiedCmd)}
                  className="inline-flex items-center gap-1.5 text-xs font-mono px-2.5 py-1 rounded-md bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-ink-soft)] hover:border-[var(--color-teal)] hover:text-[var(--color-teal-dark)] transition-colors cursor-pointer"
                >
                  {copiedCmd ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedCmd ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="p-4 rounded-xl bg-[#161922] text-[#e6edf3] font-mono text-xs leading-relaxed overflow-x-auto">
                <code>{QUICKSTART_CMD}</code>
              </pre>
            </div>
            <p className="text-xs text-[var(--color-ink-soft)] mt-4 leading-relaxed">
              Supports APTOS 2019, HAM10000 (<span className="font-mono">--num_classes 7 --n_epochs 50 --no_qwk</span>),
              custom CSV datasets (<span className="font-mono">--noise_type none</span>), all Table 5
              ablations, and standalone inference via <span className="font-mono">predict.py</span>.
            </p>
          </div>

          {/* BibTeX */}
          <div className="rounded-2xl bg-[var(--color-paper)] border border-[var(--color-border)] p-5 sm:p-6 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between gap-2 mb-3">
                <div className="text-sm font-semibold text-[var(--color-ink)]">
                  Citation (WACV Workshops 2026)
                </div>
                <button
                  type="button"
                  onClick={() => handleCopy(BIBTEX_STRING, setCopiedBib)}
                  className="inline-flex items-center gap-1.5 text-xs font-mono px-2.5 py-1 rounded-md bg-[var(--color-teal)] text-white hover:bg-[var(--color-teal-dark)] transition-colors cursor-pointer"
                >
                  {copiedBib ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedBib ? 'Copied BibTeX' : 'Copy BibTeX'}
                </button>
              </div>
              <pre className="p-4 rounded-xl bg-[var(--color-surface)] border border-[var(--color-border)] text-[var(--color-ink)] font-mono text-xs leading-relaxed overflow-x-auto">
                <code>{BIBTEX_STRING}</code>
              </pre>
            </div>
            <p className="text-xs text-[var(--color-ink-soft)] mt-4 leading-relaxed flex flex-wrap items-center justify-between gap-2">
              <span>
                IEEE/CVF WACV Workshops, March 2026, pp. 369–378.
              </span>
              <a
                href={PAPER_PDF_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 font-mono font-medium text-[var(--color-teal)] hover:underline"
              >
                CVF Open Access PDF <ExternalLink className="w-3 h-3" />
              </a>
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
