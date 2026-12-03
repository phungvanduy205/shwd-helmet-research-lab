import sourceDataset from '../../public/data/dataset.json';
import { DatasetMetadata, SplitStatistic } from '../types/dataset';

interface SourceDatasetShape {
  duplicatesExcluded?: number;
  source?: string;
  splitMode?: string;
  notes?: string[];
  statistics?: SplitStatistic[];
}

const rawDataset = sourceDataset as unknown as SourceDatasetShape;
const rawDuplicatesExcluded = rawDataset?.duplicatesExcluded;
const duplicatesExcluded = typeof rawDuplicatesExcluded === 'number' && Number.isFinite(rawDuplicatesExcluded)
  ? rawDuplicatesExcluded
  : 0;

export const DATASET_STATS = sourceDataset.statistics.filter(
  split => ['train', 'val', 'test'].includes(split.split),
) as SplitStatistic[];
const images = DATASET_STATS.reduce((sum, split) => sum + split.images, 0);
const hatObjects = DATASET_STATS.reduce((sum, split) => sum + split.hat_objects, 0);
const personObjects = DATASET_STATS.reduce((sum, split) => sum + split.person_objects, 0);
const totalObjects = hatObjects + personObjects;
const percent = (count: number, total: number) => total ? Number((count * 100 / total).toFixed(2)) : 0;

export const DATASET_TOTALS = {
  images,
  hatObjects,
  personObjects,
  totalObjects,
  duplicatesExcluded,
  trainPct: percent(DATASET_STATS.find(s => s.split === 'train')?.images ?? 0, images),
  valPct: percent(DATASET_STATS.find(s => s.split === 'val')?.images ?? 0, images),
  testPct: percent(DATASET_STATS.find(s => s.split === 'test')?.images ?? 0, images),
  hatPct: percent(hatObjects, totalObjects),
  personPct: percent(personObjects, totalObjects),
  imbalanceRatio: hatObjects ? Number((personObjects / hatObjects).toFixed(2)) : 0,
};

export const DATASET_METADATA: DatasetMetadata = {
  source: sourceDataset.source,
  statistics: DATASET_STATS,
  mapping: {
    '0': 'hat',
    '1': 'person',
  },
  seed: 42,
  splitMode: sourceDataset.splitMode,
  notes: sourceDataset.notes,
};

export const CAVEATS_LIST = [
  {
    tag: 'Định nghĩa nhãn',
    title: 'Khoanh vùng đầu, không phải toàn thân',
    desc: 'hat = đầu có mũ bảo hộ; person = đầu không đội mũ. Chỉ định vị vùng đầu.',
    level: 'info',
  },
  {
    tag: 'Mất cân bằng lớp',
    title: `Tỷ lệ hộp nhãn 1 : ${DATASET_TOTALS.imbalanceRatio.toLocaleString('vi-VN')}`,
    desc: `${personObjects.toLocaleString('vi-VN')} person và ${hatObjects.toLocaleString('vi-VN')} hat. Cần theo dõi P/R riêng từng lớp.`,
    level: 'critical',
  },
  {
    tag: 'Đánh giá & Bối cảnh',
    title: `Phân chia ${DATASET_TOTALS.trainPct}% / ${DATASET_TOTALS.valPct}% / ${DATASET_TOTALS.testPct}%`,
    desc: 'Gom nhóm cảnh và pHash theo từng tập; đối chiếu thêm trên ảnh hiện trường độc lập.',
    level: 'warning',
  },
];
