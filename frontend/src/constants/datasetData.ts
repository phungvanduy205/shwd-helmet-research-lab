import sourceDataset from '../../public/data/dataset.json';
import { DatasetMetadata,SplitStatistic } from '../types/dataset';

export const DATASET_STATS = sourceDataset.statistics as SplitStatistic[];

export const DATASET_TOTALS = {
  images: 7542,
  hatObjects: 8998,
  personObjects: 111284,
  totalObjects: 120282,
  duplicatesExcluded: 39,
  trainPct: 63.95,
  valPct: 15.98,
  testPct: 20.07,
  hatPct: 7.48,
  personPct: 92.52,
  imbalanceRatio: 12.37, // 1 hat for every 12.37 person heads
};

export const DATASET_METADATA: DatasetMetadata = {
  source: 'shwd_yolo_v1.zip',
  statistics: DATASET_STATS,
  mapping: {
    '0': 'hat',
    '1': 'person',
  },
  seed: 42,
  splitMode: 'official_repartitioned',
  notes: [
    'Nhãn person là đầu không đội mũ bảo hộ (head without safety helmet), KHÔNG PHẢI toàn thân.',
    'Nhãn hat là đầu đội mũ bảo hộ theo nhãn dữ liệu.',
    'Tập test gốc được giữ nguyên (1,514 ảnh); tập trainval gốc được phân chia lại với val = 20%, seed = 42.',
    'Tỷ lệ phân chia thực tế tổng thể xấp xỉ 64% / 16% / 20%, không phải tỷ lệ 70 / 15 / 15 thường thấy.',
    'Đã loại bỏ 39 bản sao trùng lặp hoàn toàn khỏi tập dữ liệu.',
    'Chưa tự động tách các ảnh cùng góc chụp / camera grouping; một số bối cảnh có thể cùng xuất hiện giữa train và val.',
    'Không có dữ liệu augmentation nhân tạo tại bước trích xuất ban đầu.',
    'Trọng số và số liệu huấn luyện được hiển thị theo trạng thái thực tế tại máy trong mục Thực nghiệm.'
  ],
};

export const CAVEATS_LIST = [
  {
    tag: 'Định nghĩa nhãn',
    title: 'Phân loại vùng đầu, không phải cơ thể',
    desc: 'Lớp "person" chỉ khoanh vùng phần đầu của người không đội mũ bảo hộ, không bao gồm thân hay toàn bộ dáng người. Lớp "hat" bao bọc mũ bảo hộ đang được đội trên đầu.',
    level: 'info',
  },
  {
    tag: 'Tỷ lệ phân chia',
    title: 'Tỷ lệ 64% Train / 16% Val / 20% Test',
    desc: 'Test gốc được cố định giữ nguyên (1,514 ảnh = 20.07%). Tập trainval được phân tách lại với 20% cho validation (seed 42). Tỷ lệ tổng thể thực tế là 63.95% : 15.98% : 20.07%.',
    level: 'warning',
  },
  {
    tag: 'Mất cân bằng lớp',
    title: 'Chênh lệch số hộp nhãn 1 : 12,37',
    desc: 'Tổng cộng có 111,284 hộp "person" (92.52%) so với chỉ 8,998 hộp "hat" (7.48%). Cần báo cáo chỉ số riêng từng lớp và theo dõi lỗi ở lớp ít mẫu. DFL phục vụ hồi quy hộp, không tự giải quyết mất cân bằng lớp.',
    level: 'critical',
  },
  {
    tag: 'Rò rỉ bối cảnh tiềm ẩn',
    title: 'Cùng camera / bối cảnh qua các split',
    desc: 'Do phân chia ngẫu nhiên trên trainval theo seed mà chưa nhóm theo video/chuỗi camera (grouped splitting), các khung hình liên tiếp có thể xuất hiện cả ở train và val.',
    level: 'warning',
  },
  {
    tag: 'Tiền xử lý',
    title: '39 bản sao trùng lặp đã loại bỏ',
    desc: 'Các bản sao hoàn toàn (exact duplicates) đã được lọc bỏ. Chưa áp dụng kỹ thuật data augmentation ở khâu chuẩn bị tĩnh.',
    level: 'info',
  },
];
