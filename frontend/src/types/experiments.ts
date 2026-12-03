import { SplitType } from './dataset';

export type ModelType = 'YOLOv8' | 'YOLO11';
// The project evaluates the nano checkpoints for the two selected architectures only.
export type ModelVariant = 'n';

export interface ProposedConfig {
  model: ModelType;
  variant: ModelVariant;
  epochs: number;
  imgsz: number;
  batch: number;
  seed: number;
  optimizer: 'SGD' | 'AdamW' | 'auto';
  lr0: number;
  lrf: number;
  momentum: number;
  weight_decay: number;
  warmup_epochs: number;
  box: number;
  cls: number;
  dfl: number;
  notes?: string;
}

export interface MetricValues {
  precision: number | null;
  recall: number | null;
  map50: number | null;
  map5095: number | null;
  fps: number | null;
  latencyMs: number | null;
}

export interface PerClassMetrics {
  hat?: {
    precision: number | null;
    recall: number | null;
    map50: number | null;
    map5095: number | null;
  };
  person?: {
    precision: number | null;
    recall: number | null;
    map50: number | null;
    map5095: number | null;
  };
}

export interface EpochPoint {
  epoch: number;
  trainLoss?: number | null;
  valLoss?: number | null;
  map50?: number | null;
}

export interface ImportedRun {
  id: string;
  model: ModelType;
  variant: ModelVariant;
  split: SplitType;
  imgsz: number;
  hardware: string;
  batch: number;
  timingMethod: string;
  metrics: MetricValues;
  perClass?: PerClassMetrics;
  history?: EpochPoint[];
  importedAt?: string;
}

export interface ImportPayload {
  version: number;
  runs: ImportedRun[];
}

export interface ValidationSuccess {
  isValid: true;
  runs: ImportedRun[];
  message: string;
}

export interface ValidationFailure {
  isValid: false;
  errors: string[];
}

export type ValidationResult = ValidationSuccess | ValidationFailure;
