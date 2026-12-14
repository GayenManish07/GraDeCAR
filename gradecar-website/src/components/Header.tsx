import { FileText, Github } from 'lucide-react';
import { PAPER_PDF_URL } from '../data/paperData';

const navLinks = [
  { href: '#presentation', label: 'Oral Talk' },
  { href: '#abstract', label: 'Overview' },
  { href: '#data-noise', label: 'Data & Noise' },
  { href: '#methodology', label: 'Methodology' },
  { href: '#benchmarks', label: 'Benchmarks' },
  { href: '#ablations', label: 'Ablations' },
  { href: '#cite', label: 'Cite' },
];

export function Header() {
  return (
    <header className="sticky top-0 z-50 w-full border-b border-[var(--color-border)] bg-[var(--color-paper)]/90 backdrop-blur-md">
      <div className="container mx-auto max-w-6xl px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        <a href="#" className="flex items-center gap-2.5 group">
          <div className="w-8 h-8 rounded-md bg-[var(--color-teal)] text-[var(--color-paper)] flex items-center justify-center font-serif font-bold text-lg shadow-xs group-hover:bg-[var(--color-teal-dark)] transition-colors">
            G
          </div>
          <div className="flex items-baseline gap-2">
            <span className="font-serif font-semibold text-xl tracking-tight text-[var(--color-ink)]">
              GraDeCAR
            </span>
            <span className="hidden sm:inline font-mono text-[11px] uppercase tracking-wider px-1.5 py-0.5 rounded bg-[var(--color-teal-soft)] text-[var(--color-teal-dark)]">
              WACVW 2026
            </span>
          </div>
        </a>

        <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-[var(--color-ink-soft)]">
          {navLinks.map((link) => (
            <a
              key={link.href}
              href={link.href}
              className="hover:text-[var(--color-teal)] transition-colors"
            >
              {link.label}
            </a>
          ))}
        </nav>

        <div className="flex items-center gap-2">
          <a
            href={PAPER_PDF_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="hidden sm:inline-flex items-center gap-1.5 text-sm font-medium border border-[var(--color-border)] bg-[var(--color-surface)] text-[var(--color-ink)] px-3.5 py-2 rounded-full hover:border-[var(--color-teal)] hover:text-[var(--color-teal-dark)] transition-colors"
          >
            <FileText className="w-4 h-4" />
            <span>Paper</span>
          </a>
          <a
            href="https://github.com/GayenManish07/GraDeCAR"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 text-sm font-medium bg-[var(--color-ink)] text-[var(--color-paper)] px-4 py-2 rounded-full hover:bg-[var(--color-teal)] transition-colors"
          >
            <Github className="w-4 h-4" />
            <span>Code</span>
          </a>
        </div>
      </div>
    </header>
  );
}
