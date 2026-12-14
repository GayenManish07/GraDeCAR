import { useState } from 'react';
import { motion } from 'motion/react';
import { EXPERIMENTAL_SPECS } from '../data/paperData';

export function Methodology() {
  const [scheduleDataset, setScheduleDataset] = useState<'aptos' | 'ham10000'>('aptos');
  const initialEpochs = scheduleDataset === 'aptos' ? 30 : 50;
  const decay = Math.floor(0.1 * initialEpochs);
  const rounds = Array.from({ length: 10 }, (_, i) => ({
    round: i + 1,
    epochs: Math.max(1, initialEpochs - decay * i),
  }));

  return (
    <section id="methodology" className="py-16 md:py-24 px-4 sm:px-6 bg-[var(--color-paper)] border-b border-[var(--color-border)] scroll-mt-16">
      <div className="container mx-auto max-w-6xl">
        <div className="max-w-3xl mb-14">
          <div className="font-mono text-xs uppercase tracking-widest text-[var(--color-teal)] mb-2">
            Methodology · Section 3
          </div>
          <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-[var(--color-ink)] mb-4">
            Four-Stage Gradual Denoising Pipeline
          </h2>
          <p className="text-[var(--color-ink-soft)] leading-relaxed">
            Rather than correcting all noisy labels at once or relying on a single classifier's
            confidence, GraDeCAR isolates clean structure early and expands the training set
            conservatively through cross-paradigm agreement.
          </p>
        </div>

        {/* Stage 1 + Figure 2 */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: '-60px' }}
          transition={{ duration: 0.45 }}
          className="grid lg:grid-cols-12 gap-6 items-center mb-8 rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)] p-5 sm:p-7"
        >
          <div className="lg:col-span-5 space-y-3">
            <span className="inline-block font-mono text-xs font-semibold px-2.5 py-1 rounded bg-[var(--color-teal-soft)] text-[var(--color-teal-dark)]">
              STAGE 01 · PRISTINE IDENTIFICATION
            </span>
            <h3 className="font-serif text-2xl font-semibold text-[var(--color-ink)]">
              Early-Stopping K-Fold CleanLab
            </h3>
            <p className="text-sm text-[var(--color-ink-soft)] leading-relaxed">
              Deep models learn simple clean patterns in early epochs before memorizing random label
              noise. We train a separate pretrained EfficientNet-B5 for only{' '}
              <strong className="text-[var(--color-ink)]">3 epochs per fold</strong> inside{' '}
              <strong className="text-[var(--color-ink)]">3-fold cross-validation</strong> to obtain
              out-of-fold class probabilities without overfitting.
            </p>
            <p className="text-sm text-[var(--color-ink-soft)] leading-relaxed">
              CleanLab's rank pruning partitions the noisy dataset into two disjoint sets: an
              initial <strong className="text-[var(--color-ink)]">confident (pristine) pool</strong>{' '}
              for initial training and a{' '}
              <strong className="text-[var(--color-ink)]">non-confident pool</strong> held back for
              iterative relabeling.
            </p>
          </div>
          <figure className="lg:col-span-7">
            <div className="rounded-xl bg-[var(--color-paper)] border border-[var(--color-border)]/70 p-4 flex items-center justify-center">
              <img
                src="full_arch_new.png"
                alt="Figure 2: Identification of confident samples using 3-fold CleanLab"
                className="w-full max-h-[250px] object-contain"
              />
            </div>
            <figcaption className="text-xs text-[var(--color-ink-soft)] mt-2.5 text-center">
              <strong className="font-serif text-[var(--color-ink)]">Figure 2.</strong> K-fold
              early-stopping CleanLab initialization separates pristine samples from potentially
              mislabeled instances.
            </figcaption>
          </figure>
        </motion.div>

        {/* Stage 2: Mathematical Formulation */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: '-60px' }}
          transition={{ duration: 0.45 }}
          className="rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)] p-5 sm:p-7 mb-8"
        >
          <span className="inline-block font-mono text-xs font-semibold px-2.5 py-1 rounded bg-[var(--color-teal-soft)] text-[var(--color-teal-dark)] mb-3">
            STAGE 02 · DUAL INDUCTIVE BIASES
          </span>
          <h3 className="font-serif text-2xl font-semibold text-[var(--color-ink)] mb-3">
            Parallel Discriminative CNN & Mixup Contrastive Learning
          </h3>
          <p className="text-sm text-[var(--color-ink-soft)] leading-relaxed max-w-4xl mb-6">
            Two independent backbones (no shared weights) train exclusively on the current confident
            subset. The <strong className="text-[var(--color-ink)]">CNN classifier</strong> optimizes
            standard cross-entropy for sharp discriminative boundaries, while the{' '}
            <strong className="text-[var(--color-ink)]">Contrastive branch</strong> uses{' '}
            <strong className="text-[var(--color-ink)]">Mixup (α = 0.25)</strong> and a joint
            Supervised Contrastive + Cross-Entropy loss to enforce compact, noise-resistant feature
            clusters across minority and majority classes alike.
          </p>

          <div className="grid md:grid-cols-3 gap-4">
            <div className="p-4 rounded-xl bg-[var(--color-paper)] border border-[var(--color-border)]">
              <div className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-teal)] mb-2">
                Eq. (1) · Input Mixup
              </div>
              <div className="font-mono text-xs sm:text-[13px] text-[var(--color-ink)] bg-[var(--color-surface)] border border-[var(--color-border)] rounded-lg p-3 leading-relaxed">
                x̃ = λx<sub>i</sub> + (1 − λ)x<sub>j</sub>
                <br />
                ỹ = λy<sub>i</sub> + (1 − λ)y<sub>j</sub>
                <br />
                <span className="text-[var(--color-ink-soft)]">λ ~ Beta(0.25, 0.25)</span>
              </div>
              <p className="text-xs text-[var(--color-ink-soft)] mt-2.5 leading-relaxed">
                Smooths decision regions and calibrates softmax confidence in the contrastive branch.
              </p>
            </div>

            <div className="p-4 rounded-xl bg-[var(--color-paper)] border border-[var(--color-border)]">
              <div className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-teal)] mb-2">
                Eq. (2) · Supervised Contrastive Loss
              </div>
              <div className="font-mono text-xs sm:text-[13px] text-[var(--color-ink)] bg-[var(--color-surface)] border border-[var(--color-border)] rounded-lg p-3 leading-relaxed">
                L<sub>C</sub> = −(1/|P(i)|) ∑<sub>p∈P(i)</sub> log [
                <br />
                &nbsp;&nbsp;exp(z<sub>i</sub>·z<sub>p</sub> / τ) / ∑<sub>a∈A(i)</sub> exp(z
                <sub>i</sub>·z<sub>a</sub> / τ) ]
              </div>
              <p className="text-xs text-[var(--color-ink-soft)] mt-2.5 leading-relaxed">
                Pulls same-class representations together and separates outliers at temperature τ =
                0.07.
              </p>
            </div>

            <div className="p-4 rounded-xl bg-[var(--color-paper)] border border-[var(--color-border)]">
              <div className="font-mono text-[11px] uppercase tracking-wider text-[var(--color-teal)] mb-2">
                Eq. (3–4) · Mixup Joint Objective
              </div>
              <div className="font-mono text-xs sm:text-[13px] text-[var(--color-ink)] bg-[var(--color-surface)] border border-[var(--color-border)] rounded-lg p-3 leading-relaxed">
                L<sub>CL</sub> = (1 − λ<sub>CE</sub>)·[λL<sub>C</sub>(a) + (1−λ)L<sub>C</sub>(b)]
                <br />
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+ λ<sub>CE</sub>·[λL<sub>CE</sub>(a) + (1−λ)L
                <sub>CE</sub>(b)]
              </div>
              <p className="text-xs text-[var(--color-ink-soft)] mt-2.5 leading-relaxed">
                Balances representation separation and discriminative logits with λ<sub>CE</sub> =
                0.5.
              </p>
            </div>
          </div>
        </motion.div>

        {/* Stage 3 + Figure 3 + Interactive Epoch Annealing Schedule */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: '-60px' }}
          transition={{ duration: 0.45 }}
          className="grid lg:grid-cols-12 gap-6 items-start mb-8 rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)] p-5 sm:p-7"
        >
          <figure className="lg:col-span-5">
            <div className="rounded-xl bg-[var(--color-paper)] border border-[var(--color-border)]/70 p-4 flex items-center justify-center">
              <img
                src="training_relabelling.png"
                alt="Figure 3: Training and conservative agreement-based relabeling loop"
                className="w-full max-h-[290px] object-contain"
              />
            </div>
            <figcaption className="text-xs text-[var(--color-ink-soft)] mt-2.5 text-center">
              <strong className="font-serif text-[var(--color-ink)]">Figure 3.</strong> Iterative
              training and agreement-based relabeling progressively expands the confident training
              pool.
            </figcaption>
          </figure>

          <div className="lg:col-span-7 space-y-4">
            <span className="inline-block font-mono text-xs font-semibold px-2.5 py-1 rounded bg-[var(--color-teal-soft)] text-[var(--color-teal-dark)]">
              STAGE 03 · AGREEMENT RELABELING, ANNEALING & RETRAINING
            </span>
            <h3 className="font-serif text-2xl font-semibold text-[var(--color-ink)]">
              Conservative Consensus Prevents Error Amplification
            </h3>
            <p className="text-sm text-[var(--color-ink-soft)] leading-relaxed">
              After each round, both models score the remaining non-confident samples. A sample is
              relabeled and promoted into the confident set{' '}
              <strong className="text-[var(--color-ink)]">only when both models agree</strong> on
              the predicted class and their mean softmax confidence exceeds{' '}
              <strong className="text-[var(--color-ink)]">90%</strong>. Because precision naturally
              declines as remaining samples become harder (Fig. 7 of the paper), we anneal training
              epochs by <strong className="text-[var(--color-ink)]">10% per round</strong>, then{' '}
              <strong className="text-[var(--color-ink)]">reset weights and retrain from scratch</strong>{' '}
              on the largest final confident dataset.
            </p>

            {/* Interactive Annealing Schedule Visualizer */}
            <div className="p-4 rounded-xl bg-[var(--color-paper)] border border-[var(--color-border)]">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="text-xs font-semibold text-[var(--color-ink)]">
                  10-Round Epoch Annealing Schedule (−10% / round)
                </div>
                <div className="inline-flex rounded-md bg-[var(--color-muted)] p-0.5 border border-[var(--color-border)] text-[11px] font-mono">
                  <button
                    type="button"
                    onClick={() => setScheduleDataset('aptos')}
                    className={`px-2.5 py-0.5 rounded cursor-pointer transition-colors ${
                      scheduleDataset === 'aptos'
                        ? 'bg-[var(--color-surface)] text-[var(--color-teal-dark)] font-semibold'
                        : 'text-[var(--color-ink-soft)]'
                    }`}
                  >
                    APTOS (30 → 3)
                  </button>
                  <button
                    type="button"
                    onClick={() => setScheduleDataset('ham10000')}
                    className={`px-2.5 py-0.5 rounded cursor-pointer transition-colors ${
                      scheduleDataset === 'ham10000'
                        ? 'bg-[var(--color-surface)] text-[var(--color-teal-dark)] font-semibold'
                        : 'text-[var(--color-ink-soft)]'
                    }`}
                  >
                    HAM10000 (50 → 5)
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-10 gap-1.5 items-end h-28 pt-2">
                {rounds.map((r) => {
                  const pct = (r.epochs / initialEpochs) * 100;
                  return (
                    <div key={r.round} className="flex flex-col items-center h-full justify-end">
                      <span className="font-mono text-[10px] text-[var(--color-ink-soft)] mb-1 tabular-nums">
                        {r.epochs}
                      </span>
                      <div
                        className="w-full rounded-t-md bg-[var(--color-teal)]/85 transition-all duration-300"
                        style={{ height: `${Math.max(10, pct * 0.72)}%` }}
                      />
                      <span className="font-mono text-[10px] text-[var(--color-ink-soft)] mt-1">
                        R{r.round}
                      </span>
                    </div>
                  );
                })}
              </div>
              <div className="mt-3 pt-2.5 border-t border-[var(--color-border)] flex items-center justify-between text-xs text-[var(--color-ink-soft)]">
                <span>
                  After R10: <strong className="text-[var(--color-amber)]">Weight Reset</strong> +
                  final retraining ({initialEpochs} epochs) on full denoised pool
                </span>
              </div>
            </div>
          </div>
        </motion.div>

        {/* Stage 4 + Experimental Specs */}
        <div className="grid lg:grid-cols-12 gap-6">
          <div className="lg:col-span-5 rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)] p-5 sm:p-6">
            <span className="inline-block font-mono text-xs font-semibold px-2.5 py-1 rounded bg-[var(--color-teal-soft)] text-[var(--color-teal-dark)] mb-3">
              STAGE 04 · LATE-FUSION INFERENCE
            </span>
            <h3 className="font-serif text-2xl font-semibold text-[var(--color-ink)] mb-3">
              Probability Averaging & Evaluation
            </h3>
            <p className="text-sm text-[var(--color-ink-soft)] leading-relaxed mb-4">
              At test time, both trained branches output class probability vectors which are fused
              element-wise, maintaining interpretability while reducing single-model variance:
            </p>
            <div className="font-mono text-sm text-[var(--color-ink)] bg-[var(--color-paper)] border border-[var(--color-border)] rounded-lg p-3.5 text-center mb-4">
              p<sub>final</sub> = ½ ( p<sub>CNN</sub> + p<sub>CL</sub> ), &nbsp; ŷ = argmax p
              <sub>final</sub>
            </div>
            <p className="text-xs text-[var(--color-ink-soft)] leading-relaxed">
              Evaluated with <strong>Accuracy</strong>, <strong>Macro-Averaged F1</strong> (unbiased
              under class imbalance), and <strong>Quadratic Weighted Kappa (QWK)</strong> on ordinal
              DR grades where disagreement penalty scales quadratically as{' '}
              <span className="font-mono">w<sub>ij</sub> = (i − j)² / (C − 1)²</span>.
            </p>
          </div>

          <div className="lg:col-span-7 rounded-2xl bg-[var(--color-surface)] border border-[var(--color-border)] p-5 sm:p-6">
            <div className="font-mono text-xs uppercase tracking-widest text-[var(--color-teal)] mb-3">
              Experimental Configuration · Section 4.4
            </div>
            <dl className="divide-y divide-[var(--color-border)] text-sm">
              {EXPERIMENTAL_SPECS.map((spec) => (
                <div
                  key={spec.label}
                  className="py-2.5 grid sm:grid-cols-12 gap-1 sm:gap-4 items-baseline"
                >
                  <dt className="sm:col-span-4 font-medium text-[var(--color-ink)]">
                    {spec.label}
                  </dt>
                  <dd className="sm:col-span-8 text-[var(--color-ink-soft)] font-mono text-xs sm:text-[13px]">
                    {spec.value}
                  </dd>
                </div>
              ))}
            </dl>
          </div>
        </div>
      </div>
    </section>
  );
}
