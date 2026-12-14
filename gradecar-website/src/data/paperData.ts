export interface ClassCount {
  label: string;
  shortLabel: string;
  count: number;
  clinicalNote: string;
}

export interface BenchmarkRow {
  noiseRate: number;
  method: string;
  accuracy: number;
  f1: number;
  qwk?: number;
}

export interface AblationEntry {
  configuration: string;
  description: string;
  f1: [number, number, number];
  accuracy: [number, number, number];
  qwk: [number, number, number];
  isFull?: boolean;
}

export const AUTHORS = [
  {
    name: 'Manish Gayen',
    affiliation: 'Data Science & Engineering, IISER Bhopal',
    email: 'manishg21@iiserb.ac.in',
  },
  {
    name: 'Samiran Das',
    affiliation: 'Data Science & Engineering, IISER Bhopal',
    email: 'samiran@iiserb.ac.in',
  },
  {
    name: 'Shubhobrata Bhattacharya',
    affiliation: 'IIT Kharagpur, India',
    email: 'emailshubho@gmail.com',
  },
];

export const APTOS_CLASSES: ClassCount[] = [
  { label: 'Grade 0 — No DR', shortLabel: 'Grade 0', count: 1805, clinicalNote: 'Majority healthy class (49.3%)' },
  { label: 'Grade 1 — Mild', shortLabel: 'Grade 1', count: 370, clinicalNote: 'Microaneurysms only (10.1%)' },
  { label: 'Grade 2 — Moderate', shortLabel: 'Grade 2', count: 999, clinicalNote: 'Intermediate severity (27.3%)' },
  { label: 'Grade 3 — Severe', shortLabel: 'Grade 3', count: 193, clinicalNote: 'Rarest non-proliferative grade (5.3%)' },
  { label: 'Grade 4 — Proliferative DR', shortLabel: 'Grade 4', count: 295, clinicalNote: 'Sight-threatening stage (8.1%)' },
];

export const HAM10000_CLASSES: ClassCount[] = [
  { label: 'Melanocytic Nevi (NV)', shortLabel: 'NV', count: 6705, clinicalNote: 'Dominant benign class (66.9%)' },
  { label: 'Melanoma (MEL)', shortLabel: 'MEL', count: 1113, clinicalNote: 'High-risk malignant lesion (11.1%)' },
  { label: 'Benign Keratosis (BKL)', shortLabel: 'BKL', count: 1099, clinicalNote: 'Common benign mimic (11.0%)' },
  { label: 'Basal Cell Carcinoma (BCC)', shortLabel: 'BCC', count: 514, clinicalNote: 'Malignant epithelial tumor (5.1%)' },
  { label: 'Actinic Keratosis (AKIEC)', shortLabel: 'AKIEC', count: 327, clinicalNote: 'Pre-malignant lesion (3.3%)' },
  { label: 'Vascular Lesions (VASC)', shortLabel: 'VASC', count: 142, clinicalNote: 'Rare minority class (1.4%)' },
  { label: 'Dermatofibroma (DF)', shortLabel: 'DF', count: 115, clinicalNote: '58.3x smaller than NV (1.1%)' },
];

export const APTOS_STRUCTURED: BenchmarkRow[] = [
  // 0.1
  { noiseRate: 0.1, method: 'ActiveNegLoss', accuracy: 0.6967, f1: 0.3090, qwk: 0.7151 },
  { noiseRate: 0.1, method: 'Co-teaching', accuracy: 0.6903, f1: 0.3458, qwk: 0.6724 },
  { noiseRate: 0.1, method: 'Co-correcting', accuracy: 0.7466, f1: 0.3310, qwk: 0.7790 },
  { noiseRate: 0.1, method: 'PSSCL', accuracy: 0.6284, f1: 0.4491, qwk: 0.3849 },
  { noiseRate: 0.1, method: 'CleanLab', accuracy: 0.7459, f1: 0.4658, qwk: 0.7154 },
  { noiseRate: 0.1, method: 'GraDeCAR (Ours)', accuracy: 0.7705, f1: 0.4931, qwk: 0.7807 },
  // 0.2
  { noiseRate: 0.2, method: 'ActiveNegLoss', accuracy: 0.6775, f1: 0.3668, qwk: 0.6253 },
  { noiseRate: 0.2, method: 'Co-teaching', accuracy: 0.6903, f1: 0.3349, qwk: 0.6705 },
  { noiseRate: 0.2, method: 'Co-correcting', accuracy: 0.7575, f1: 0.3460, qwk: 0.7960 },
  { noiseRate: 0.2, method: 'PSSCL', accuracy: 0.6913, f1: 0.4123, qwk: 0.6385 },
  { noiseRate: 0.2, method: 'CleanLab', accuracy: 0.7295, f1: 0.4320, qwk: 0.6862 },
  { noiseRate: 0.2, method: 'GraDeCAR (Ours)', accuracy: 0.7705, f1: 0.5548, qwk: 0.8068 },
  // 0.3
  { noiseRate: 0.3, method: 'ActiveNegLoss', accuracy: 0.5300, f1: 0.2879, qwk: 0.4423 },
  { noiseRate: 0.3, method: 'Co-teaching', accuracy: 0.6903, f1: 0.3424, qwk: 0.6697 },
  { noiseRate: 0.3, method: 'Co-correcting', accuracy: 0.7493, f1: 0.3320, qwk: 0.7830 },
  { noiseRate: 0.3, method: 'PSSCL', accuracy: 0.7131, f1: 0.4524, qwk: 0.6850 },
  { noiseRate: 0.3, method: 'CleanLab', accuracy: 0.7514, f1: 0.4715, qwk: 0.7590 },
  { noiseRate: 0.3, method: 'GraDeCAR (Ours)', accuracy: 0.7650, f1: 0.5456, qwk: 0.7552 },
  // 0.4
  { noiseRate: 0.4, method: 'ActiveNegLoss', accuracy: 0.6803, f1: 0.3927, qwk: 0.6441 },
  { noiseRate: 0.4, method: 'Co-teaching', accuracy: 0.6761, f1: 0.3026, qwk: 0.6670 },
  { noiseRate: 0.4, method: 'Co-correcting', accuracy: 0.7548, f1: 0.3330, qwk: 0.7870 },
  { noiseRate: 0.4, method: 'PSSCL', accuracy: 0.7104, f1: 0.3890, qwk: 0.6742 },
  { noiseRate: 0.4, method: 'CleanLab', accuracy: 0.7322, f1: 0.4485, qwk: 0.7446 },
  { noiseRate: 0.4, method: 'GraDeCAR (Ours)', accuracy: 0.7623, f1: 0.4946, qwk: 0.7959 },
  // 0.5
  { noiseRate: 0.5, method: 'ActiveNegLoss', accuracy: 0.6639, f1: 0.3226, qwk: 0.6468 },
  { noiseRate: 0.5, method: 'Co-teaching', accuracy: 0.6818, f1: 0.3160, qwk: 0.6757 },
  { noiseRate: 0.5, method: 'Co-correcting', accuracy: 0.7547, f1: 0.3350, qwk: 0.7950 },
  { noiseRate: 0.5, method: 'PSSCL', accuracy: 0.6831, f1: 0.3662, qwk: 0.6846 },
  { noiseRate: 0.5, method: 'CleanLab', accuracy: 0.6612, f1: 0.4438, qwk: 0.6632 },
  { noiseRate: 0.5, method: 'GraDeCAR (Ours)', accuracy: 0.7240, f1: 0.4479, qwk: 0.7518 },
];

export const APTOS_SYMMETRIC: BenchmarkRow[] = [
  // 0.1
  { noiseRate: 0.1, method: 'ActiveNegLoss', accuracy: 0.7276, f1: 0.4134, qwk: 0.7468 },
  { noiseRate: 0.1, method: 'Co-teaching', accuracy: 0.6903, f1: 0.3396, qwk: 0.6693 },
  { noiseRate: 0.1, method: 'Co-correcting', accuracy: 0.7650, f1: 0.4140, qwk: 0.7990 },
  { noiseRate: 0.1, method: 'PSSCL', accuracy: 0.7112, f1: 0.4484, qwk: 0.6858 },
  { noiseRate: 0.1, method: 'CleanLab', accuracy: 0.7550, f1: 0.4595, qwk: 0.7721 },
  { noiseRate: 0.1, method: 'GraDeCAR (Ours)', accuracy: 0.7705, f1: 0.4931, qwk: 0.7886 },
  // 0.2
  { noiseRate: 0.2, method: 'ActiveNegLoss', accuracy: 0.6471, f1: 0.2777, qwk: 0.6472 },
  { noiseRate: 0.2, method: 'Co-teaching', accuracy: 0.6903, f1: 0.3405, qwk: 0.6737 },
  { noiseRate: 0.2, method: 'Co-correcting', accuracy: 0.7611, f1: 0.3950, qwk: 0.7940 },
  { noiseRate: 0.2, method: 'PSSCL', accuracy: 0.7231, f1: 0.4344, qwk: 0.6915 },
  { noiseRate: 0.2, method: 'CleanLab', accuracy: 0.7432, f1: 0.4803, qwk: 0.7523 },
  { noiseRate: 0.2, method: 'GraDeCAR (Ours)', accuracy: 0.7650, f1: 0.5012, qwk: 0.7876 },
  // 0.3
  { noiseRate: 0.3, method: 'ActiveNegLoss', accuracy: 0.6816, f1: 0.3652, qwk: 0.6836 },
  { noiseRate: 0.3, method: 'Co-teaching', accuracy: 0.6903, f1: 0.3421, qwk: 0.6726 },
  { noiseRate: 0.3, method: 'Co-correcting', accuracy: 0.7484, f1: 0.3720, qwk: 0.7810 },
  { noiseRate: 0.3, method: 'PSSCL', accuracy: 0.7167, f1: 0.4421, qwk: 0.6682 },
  { noiseRate: 0.3, method: 'CleanLab', accuracy: 0.7167, f1: 0.4604, qwk: 0.7076 },
  { noiseRate: 0.3, method: 'GraDeCAR (Ours)', accuracy: 0.7577, f1: 0.4768, qwk: 0.7845 },
  // 0.4
  { noiseRate: 0.4, method: 'ActiveNegLoss', accuracy: 0.6818, f1: 0.3714, qwk: 0.6774 },
  { noiseRate: 0.4, method: 'Co-teaching', accuracy: 0.6903, f1: 0.3392, qwk: 0.6740 },
  { noiseRate: 0.4, method: 'Co-correcting', accuracy: 0.7436, f1: 0.3540, qwk: 0.7770 },
  { noiseRate: 0.4, method: 'PSSCL', accuracy: 0.6885, f1: 0.4115, qwk: 0.6677 },
  { noiseRate: 0.4, method: 'CleanLab', accuracy: 0.7267, f1: 0.4607, qwk: 0.7196 },
  { noiseRate: 0.4, method: 'GraDeCAR (Ours)', accuracy: 0.7495, f1: 0.4641, qwk: 0.7722 },
  // 0.5
  { noiseRate: 0.5, method: 'ActiveNegLoss', accuracy: 0.6825, f1: 0.3622, qwk: 0.6884 },
  { noiseRate: 0.5, method: 'Co-teaching', accuracy: 0.6903, f1: 0.3447, qwk: 0.6748 },
  { noiseRate: 0.5, method: 'Co-correcting', accuracy: 0.7491, f1: 0.3610, qwk: 0.7790 },
  { noiseRate: 0.5, method: 'PSSCL', accuracy: 0.6776, f1: 0.3935, qwk: 0.6566 },
  { noiseRate: 0.5, method: 'CleanLab', accuracy: 0.6958, f1: 0.4413, qwk: 0.7128 },
  { noiseRate: 0.5, method: 'GraDeCAR (Ours)', accuracy: 0.7240, f1: 0.4564, qwk: 0.7512 },
];

export const HAM10000_SYMMETRIC: BenchmarkRow[] = [
  // 0.1
  { noiseRate: 0.1, method: 'ActiveNegLoss', accuracy: 0.7368, f1: 0.3882 },
  { noiseRate: 0.1, method: 'Co-teaching', accuracy: 0.7303, f1: 0.3413 },
  { noiseRate: 0.1, method: 'Co-correcting', accuracy: 0.7305, f1: 0.2020 },
  { noiseRate: 0.1, method: 'PSSCL', accuracy: 0.6321, f1: 0.2903 },
  { noiseRate: 0.1, method: 'CleanLab', accuracy: 0.8163, f1: 0.6223 },
  { noiseRate: 0.1, method: 'GraDeCAR (Ours)', accuracy: 0.8263, f1: 0.6769 },
  // 0.2
  { noiseRate: 0.2, method: 'ActiveNegLoss', accuracy: 0.7259, f1: 0.3221 },
  { noiseRate: 0.2, method: 'Co-teaching', accuracy: 0.7233, f1: 0.3325 },
  { noiseRate: 0.2, method: 'Co-correcting', accuracy: 0.7125, f1: 0.1860 },
  { noiseRate: 0.2, method: 'PSSCL', accuracy: 0.6061, f1: 0.2522 },
  { noiseRate: 0.2, method: 'CleanLab', accuracy: 0.8023, f1: 0.6137 },
  { noiseRate: 0.2, method: 'GraDeCAR (Ours)', accuracy: 0.8193, f1: 0.6517 },
  // 0.3
  { noiseRate: 0.3, method: 'ActiveNegLoss', accuracy: 0.7259, f1: 0.3993 },
  { noiseRate: 0.3, method: 'Co-teaching', accuracy: 0.7223, f1: 0.3294 },
  { noiseRate: 0.3, method: 'Co-correcting', accuracy: 0.7060, f1: 0.1710 },
  { noiseRate: 0.3, method: 'PSSCL', accuracy: 0.6850, f1: 0.2321 },
  { noiseRate: 0.3, method: 'CleanLab', accuracy: 0.7928, f1: 0.5126 },
  { noiseRate: 0.3, method: 'GraDeCAR (Ours)', accuracy: 0.7963, f1: 0.5562 },
  // 0.4
  { noiseRate: 0.4, method: 'ActiveNegLoss', accuracy: 0.7458, f1: 0.4463 },
  { noiseRate: 0.4, method: 'Co-teaching', accuracy: 0.7001, f1: 0.2460 },
  { noiseRate: 0.4, method: 'Co-correcting', accuracy: 0.6846, f1: 0.1430 },
  { noiseRate: 0.4, method: 'PSSCL', accuracy: 0.7064, f1: 0.2433 },
  { noiseRate: 0.4, method: 'CleanLab', accuracy: 0.7649, f1: 0.4538 },
  { noiseRate: 0.4, method: 'GraDeCAR (Ours)', accuracy: 0.8003, f1: 0.5617 },
  // 0.5
  { noiseRate: 0.5, method: 'ActiveNegLoss', accuracy: 0.7523, f1: 0.4563 },
  { noiseRate: 0.5, method: 'Co-teaching', accuracy: 0.6941, f1: 0.2267 },
  { noiseRate: 0.5, method: 'Co-correcting', accuracy: 0.6726, f1: 0.1170 },
  { noiseRate: 0.5, method: 'PSSCL', accuracy: 0.7089, f1: 0.2435 },
  { noiseRate: 0.5, method: 'CleanLab', accuracy: 0.7419, f1: 0.3563 },
  { noiseRate: 0.5, method: 'GraDeCAR (Ours)', accuracy: 0.7803, f1: 0.4769 },
];

export const ABLATION_RESULTS: AblationEntry[] = [
  {
    configuration: 'GraDeCAR (Full)',
    description: 'Dual inductive biases + Mixup + conservative agreement + 10% annealing + weight-reset retraining',
    f1: [0.4931, 0.4768, 0.4564],
    accuracy: [0.7705, 0.7577, 0.7240],
    qwk: [0.7886, 0.7845, 0.7512],
    isFull: true,
  },
  {
    configuration: 'Only CNN',
    description: 'Removes contrastive branch; unilateral CNN self-relabeling suffers confirmation bias (-0.082 F1 at 50%)',
    f1: [0.4802, 0.4413, 0.3743],
    accuracy: [0.7514, 0.7650, 0.6913],
    qwk: [0.7543, 0.7902, 0.6093],
  },
  {
    configuration: 'Only Contrastive',
    description: 'Removes CNN classifier; unilateral contrastive relabeling weakens precision under severe noise',
    f1: [0.4255, 0.4459, 0.4046],
    accuracy: [0.7568, 0.7432, 0.7404],
    qwk: [0.7822, 0.7506, 0.7470],
  },
  {
    configuration: 'Both CNNs',
    description: 'Replaces contrastive learner with a second CNN; loses representation-level outlier separation',
    f1: [0.4824, 0.4821, 0.4147],
    accuracy: [0.7705, 0.7568, 0.7240],
    qwk: [0.8025, 0.7889, 0.7131],
  },
  {
    configuration: 'No Annealing',
    description: 'Constant epoch count across rounds; overfits increasingly ambiguous late-round pseudo-labels',
    f1: [0.5031, 0.4887, 0.3893],
    accuracy: [0.7732, 0.7623, 0.7350],
    qwk: [0.7668, 0.7663, 0.7505],
  },
  {
    configuration: 'No Retraining',
    description: 'Skips final from-scratch retraining; retains early noisy-round optimization bias (-0.062 F1 at 50%)',
    f1: [0.4953, 0.4546, 0.3943],
    accuracy: [0.7842, 0.7514, 0.7213],
    qwk: [0.7986, 0.7707, 0.7206],
  },
  {
    configuration: 'No MixUp',
    description: 'Disables Mixup in contrastive branch; largest drop at 50% noise (-0.094 F1) due to poor calibration',
    f1: [0.4859, 0.4106, 0.3622],
    accuracy: [0.7705, 0.7377, 0.7213],
    qwk: [0.7847, 0.7712, 0.7313],
  },
];

export const EXPERIMENTAL_SPECS = [
  { label: 'Dataset Splits', value: 'APTOS 2019: 80/10/10 stratified (2,929 / 367 / 366) · HAM10000: 80/20 (8,012 / 2,003)' },
  { label: 'Initialization Backbone', value: 'EfficientNet-B5 (ImageNet, 3-fold CV, 3 epochs/fold)' },
  { label: 'Dual Ensemble Backbones', value: 'EfficientNet-B5 & ResNet-152 (no shared weights; backbone-agnostic)' },
  { label: 'Optimization', value: 'Adam, learning rate 1e-4, batch size 32' },
  { label: 'Input Resolution', value: '224 x 224 RGB' },
  { label: 'Training Schedule', value: '30 epochs (APTOS 2019) / 50 epochs (HAM10000), 10 relabeling rounds' },
  { label: 'Regularization & Policy', value: 'Mixup alpha = 0.25, agreement threshold = 90%, 10% epoch annealing' },
  { label: 'Reproducibility & Hardware', value: 'Fixed seed = 7, NVIDIA H100 (94 GB VRAM)' },
];

export const PAPER_PDF_URL =
  'https://openaccess.thecvf.com/content/WACV2026W/P2P/papers/Gayen_GraDeCAR-_Gradual_Denoising_by_Contrastive_Agreement-based_Relabeling_for_Tackling_Label_WACVW_2026_paper.pdf';

export const YOUTUBE_VIDEO_ID = 'i6tUAJTw1lI';
export const YOUTUBE_WATCH_URL = `https://youtu.be/${YOUTUBE_VIDEO_ID}`;
export const YOUTUBE_EMBED_URL = `https://www.youtube-nocookie.com/embed/${YOUTUBE_VIDEO_ID}?rel=0`;

export const BIBTEX_STRING = `@InProceedings{Gayen_2026_WACVW,
    author    = {Gayen, Manish and Das, Samiran and Bhattacharya, Shubhobrata},
    title     = {{GraDeCAR}- Gradual Denoising by Contrastive Agreement-based Relabeling for Tackling Label Noise in Medical Imaging},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
    month     = {March},
    year      = {2026},
    pages     = {369--378}
}`;

export function computeNoiseMatrix(
  noiseType: 'symmetric' | 'structured',
  noiseRate: number,
  numClasses = 5,
): number[][] {
  const P: number[][] = Array.from({ length: numClasses }, () =>
    Array.from({ length: numClasses }, () => 0),
  );

  if (noiseType === 'symmetric') {
    const offDiag = noiseRate / (numClasses - 1);
    for (let i = 0; i < numClasses; i++) {
      for (let j = 0; j < numClasses; j++) {
        P[i][j] = i === j ? 1 - noiseRate : offDiag;
      }
    }
    return P;
  }

  const nAdj = noiseRate * 0.8;
  const nOther = numClasses > 2 ? (noiseRate * 0.2) / (numClasses - 2) : 0;

  for (let i = 0; i < numClasses; i++) {
    P[i][i] = 1 - noiseRate;
    if (i > 0) P[i][i - 1] = nAdj / 2;
    if (i < numClasses - 1) P[i][i + 1] = nAdj / 2;
    for (let j = 0; j < numClasses; j++) {
      if (j !== i && Math.abs(i - j) > 1) {
        P[i][j] = nOther;
      }
    }
    const rowSum = P[i].reduce((acc, v) => acc + v, 0);
    for (let j = 0; j < numClasses; j++) {
      P[i][j] = P[i][j] / rowSum;
    }
  }
  return P;
}
