import { Github } from 'lucide-react';

export function Footer() {
  return (
    <footer className="bg-[var(--color-muted)] py-12 px-4 sm:px-6 border-t border-[var(--color-border)]">
      <div className="container mx-auto max-w-6xl flex flex-col sm:flex-row items-center justify-between gap-6">
        <div className="text-center sm:text-left">
          <div className="font-serif text-xl font-semibold text-[var(--color-ink)]">
            GraDeCAR <span className="font-mono text-xs font-normal text-[var(--color-ink-soft)]">· WACVW 2026</span>
          </div>
          <p className="text-xs text-[var(--color-ink-soft)] mt-1">
            Manish Gayen · Samiran Das (IISER Bhopal) · Shubhobrata Bhattacharya (IIT Kharagpur)
          </p>
        </div>

        <div className="flex items-center gap-5 text-xs text-[var(--color-ink-soft)]">
          <a
            href="https://github.com/GayenManish07/GraDeCAR"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 font-medium text-[var(--color-ink)] hover:text-[var(--color-teal)] transition-colors"
          >
            <Github className="w-4 h-4" />
            GitHub Repository
          </a>
          <span>·</span>
          <span>MIT License</span>
        </div>
      </div>
    </footer>
  );
}
