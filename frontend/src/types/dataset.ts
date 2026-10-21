export type SplitType = 'train' | 'val' | 'test';

export interface SplitStatistic {
  split: SplitType;
  images: number;
  hat_objects: number;
  person_objects: number;
  total_objects: number;
  images_with_hat: number;
  images_with_person: number;
  empty_images: number;
}

export interface DatasetMetadata {
  source: string;
  statistics: SplitStatistic[];
  mapping: Record<string, string>;
  seed: number;
  splitMode: string;
  notes: string[];
}

export interface SampleImage {
  id: string;
  split: SplitType;
  width: number;
  height: number;
  src: string;
  // Box format: [classId, xc, yc, w, h] normalized
  boxes: [number, number, number, number, number][];
}

export interface BoxAnnotation {
  classId: number;
  label: 'hat' | 'person';
  xc: number;
  yc: number;
  w: number;
  h: number;
  // Scaled coordinates
  x: number;
  y: number;
  bw: number;
  bh: number;
}
