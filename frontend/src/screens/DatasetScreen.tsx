import { useSessionState } from '../utils/useSessionState';
import React, { useState, useEffect, useRef } from 'react';
import {
  Search,
  HardHat,
  UserX,
  ChevronLeft,
  ChevronRight,
  LayoutGrid,
  List,
  RefreshCw,
  RotateCcw,
} from 'lucide-react';
import { SampleViewerModal } from '../components/SampleViewerModal';
import { SampleImage } from '../types/dataset';
import './dataset-screen.css';

type SplitType = 'all' | 'train' | 'val' | 'test';

interface DatasetApiResponse {
  items: SampleImage[];
  total: number;
  totalDataset: number;
  page: number;
  pageSize: number;
  totalPages: number;
}

const SPLIT_OPTIONS: { id: SplitType; label: string }[] = [
  { id: 'all', label: 'Tất cả' },
  { id: 'train', label: 'Train' },
  { id: 'val', label: 'Val' },
  { id: 'test', label: 'Test' },
];

const getThumbnailUrl = (src: string): string => {
  if (!src) return '';
  return src.includes('?') ? `${src}&thumbnail=true` : `${src}?thumbnail=true`;
};

export const DatasetScreen: React.FC = () => {
  const [items, setItems] = useState<SampleImage[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [totalDataset, setTotalDataset] = useState<number>(0);
  const [page, setPage] = useSessionState<number>('dataset.page', 1);
  const [pageSize, setPageSize] = useSessionState<number>('dataset.size', 24, [24, 48]);
  const [totalPages, setTotalPages] = useState<number>(1);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [split, setSplit] = useSessionState<SplitType>('dataset.split', 'all', ['all', 'train', 'val', 'test']);
  const [classFilter, setClassFilter] = useSessionState<string>('dataset.class', 'all', ['all', 'hat', 'person', 'both']);
  const [search, setSearch] = useSessionState<string>('dataset.search', '');
  const [debouncedSearch, setDebouncedSearch] = useState(search.trim());

  const [viewMode, setViewMode] = useSessionState<'grid' | 'list'>('dataset.view', 'grid', ['grid', 'list']);
  const [selectedSampleIndex, setSelectedSampleIndex] = useState<number | null>(null);
  const [reloadToken, setReloadToken] = useState<number>(0);

  const sequenceRef = useRef<number>(0);

  // Debounce search input by 250ms
  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(search.trim());
    }, 250);
    return () => clearTimeout(timer);
  }, [search]);

  // Close modal whenever page or active filter criteria change
  useEffect(() => {
    setSelectedSampleIndex(null);
  }, [page, split, classFilter, debouncedSearch]);

  // Fetch page data with AbortController and sequence protection against stale responses
  useEffect(() => {
    const seq = ++sequenceRef.current;
    const controller = new AbortController();

    setLoading(true);
    setError(null);
    setItems([]);

    const params = new URLSearchParams({
      page: String(page),
      pageSize: String(pageSize),
      split,
      classFilter,
      search: debouncedSearch,
    });

    fetch(`/api/dataset?${params.toString()}`, { signal: controller.signal })
      .then((res) => {
        if (!res.ok) {
          throw new Error(`Lỗi máy chủ: ${res.status} ${res.statusText}`);
        }
        return res.json() as Promise<DatasetApiResponse>;
      })
      .then((data) => {
        if (seq !== sequenceRef.current) return;
        setItems(Array.isArray(data.items) ? data.items : []);
        setTotal(typeof data.total === 'number' ? data.total : 0);
        setTotalDataset(typeof data.totalDataset === 'number' ? data.totalDataset : 0);
        setTotalPages(typeof data.totalPages === 'number' ? data.totalPages : 1);
        if (typeof data.page === 'number') setPage(data.page);
        setLoading(false);
      })
      .catch((err: Error) => {
        if (err.name === 'AbortError') return;
        if (seq !== sequenceRef.current) return;
        setError(err.message || 'Không thể tải dữ liệu ảnh từ máy chủ');
        setLoading(false);
      });

    return () => {
      controller.abort();
    };
  }, [page, pageSize, split, classFilter, debouncedSearch, reloadToken]);

  const isFiltered = search !== '' || split !== 'all' || classFilter !== 'all';

  const handleResetFilters = () => {
    setSearch('');
    setDebouncedSearch('');
    setSplit('all');
    setClassFilter('all');
    setPage(1);
    setSelectedSampleIndex(null);
  };

  const renderBoundingBoxes = (sample: SampleImage) => (
    <svg
      className="ds-card-svg"
      viewBox={`0 0 ${sample.width} ${sample.height}`}
      preserveAspectRatio="xMidYMid meet"
      aria-hidden="true"
    >
      {sample.boxes?.map((box, bIdx) => {
        const [cls, xc, yc, bw, bh] = box;
        const x = (xc - bw / 2) * sample.width;
        const y = (yc - bh / 2) * sample.height;
        const width = bw * sample.width;
        const height = bh * sample.height;
        const isHat = cls === 0;
        return (
          <rect
            key={bIdx}
            x={x}
            y={y}
            width={width}
            height={height}
            fill={isHat ? 'rgba(245, 158, 11, 0.18)' : 'rgba(98, 101, 92, 0.18)'}
            stroke={isHat ? '#f59e0b' : '#62655c'}
            strokeWidth={Math.max(1.5, sample.width / 320)}
          />
        );
      })}
    </svg>
  );

  const renderBadges = (sample: SampleImage) => {
    const hatCount = sample.boxes ? sample.boxes.filter((b) => b[0] === 0).length : 0;
    const noHatCount = sample.boxes ? sample.boxes.filter((b) => b[0] !== 0).length : 0;
    return (
      <div className="ds-card-badges">
        <span
          className="ds-badge-tag ds-badge-hat"
          title={`Có mũ: ${hatCount}`}
        >
          <HardHat size={12} aria-hidden="true" />
          <span>{hatCount}</span>
        </span>
        <span
          className="ds-badge-tag ds-badge-head"
          title={`Không mũ: ${noHatCount}`}
        >
          <UserX size={12} aria-hidden="true" />
          <span>{noHatCount}</span>
        </span>
      </div>
    );
  };

  const startIdx = total === 0 ? 0 : (page - 1) * pageSize + 1;
  const endIdx = total === 0 ? 0 : Math.min(page * pageSize, total);
  const rangeText = `${startIdx.toLocaleString('vi-VN')}–${endIdx.toLocaleString('vi-VN')} / ${total.toLocaleString('vi-VN')} ảnh`;

  return (
    <div className="dataset-browser rs-container">
      {/* Left-aligned compact header */}
      <header className="ds-header">
        <h1 className="ds-title">Dữ liệu SHWD</h1>
        <p className="ds-subtitle">
          {totalDataset > 0 ? `${totalDataset.toLocaleString('vi-VN')} ảnh · ` : ''}Train / Val / Test kèm nhãn gốc
        </p>
      </header>

      {/* Filter surface */}
      <section className="ds-filter-card" aria-label="Bộ lọc dữ liệu">
        {/* Row 1: Search flexible + Split 4 compact buttons */}
        <div className="ds-filter-row ds-filter-row-top">
          <div className="ds-field ds-field-search">
            <label htmlFor="ds-search-input" className="ds-label">
              Tìm ảnh
            </label>
            <div className="ds-search">
              <span className="ds-search-icon" aria-hidden="true">
                <Search size={18} />
              </span>
              <input
                id="ds-search-input"
                type="text"
                className="ds-search-input"
                placeholder="Nhập ID ảnh..."
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
                aria-label="Tìm ID ảnh"
              />
            </div>
          </div>

          <div className="ds-field ds-field-split">
            <span className="ds-label" id="ds-split-label">
              Tập dữ liệu
            </span>
            <div
              className="ds-split-group"
              role="group"
              aria-labelledby="ds-split-label"
            >
              {SPLIT_OPTIONS.map((opt) => {
                const active = split === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    className={`ds-button ds-split-btn ${active ? 'is-active' : ''}`}
                    aria-pressed={active}
                    onClick={() => {
                      setSplit(opt.id);
                      setPage(1);
                    }}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Row 2: Label dropdown + Reset when filtered, right page size + View toggle */}
        <div className="ds-filter-row ds-filter-row-bottom">
          <div className="ds-filter-row-left">
            <div className="ds-field ds-field-class">
              <label htmlFor="ds-class-select" className="ds-label">
                Nhãn đối tượng
              </label>
              <select
                id="ds-class-select"
                className="ds-select"
                value={classFilter}
                onChange={(e) => {
                  setClassFilter(e.target.value);
                  setPage(1);
                }}
                aria-label="Lọc theo nhãn đối tượng"
              >
                <option value="all">Tất cả nhãn</option>
                <option value="hat">Có mũ (Helmet)</option>
                <option value="person">Không mũ (Head)</option>
                <option value="both">Cả hai nhãn</option>
              </select>
            </div>


          </div>

          <div className="ds-filter-row-right">
            <div className="ds-field ds-field-pagesize">
              <label htmlFor="ds-pagesize-select" className="ds-label">
                Số ảnh
              </label>
              <select
                id="ds-pagesize-select"
                className="ds-select"
                value={pageSize}
                onChange={(e) => {
                  setPageSize(Number(e.target.value));
                  setPage(1);
                }}
                aria-label="Số ảnh mỗi trang"
              >
                <option value={24}>24 / trang</option>
                <option value={48}>48 / trang</option>
              </select>
            </div>

            {isFiltered && (
              <div className="ds-field ds-field-reset">
                <span className="ds-label-spacer" aria-hidden="true">
                  &nbsp;
                </span>
                <button
                  type="button"
                  className="ds-button ds-reset-btn"
                  onClick={handleResetFilters}
                  title="Đặt lại bộ lọc về mặc định"
                  aria-label="Đặt lại bộ lọc"
                >
                  <RotateCcw size={15} aria-hidden="true" />
                  <span>Đặt lại</span>
                </button>
              </div>
            )}

            <div className="ds-field ds-field-view">
              <span className="ds-label" id="ds-view-label">
                Kiểu xem
              </span>
              <div
                className="ds-view-group"
                role="group"
                aria-labelledby="ds-view-label"
              >
                <button
                  type="button"
                  className={`ds-button ds-view-btn ${viewMode === 'grid' ? 'is-active' : ''}`}
                  aria-pressed={viewMode === 'grid'}
                  aria-label="Kiểu xem lưới"
                  title="Chế độ lưới"
                  onClick={() => setViewMode('grid')}
                >
                  <LayoutGrid size={18} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className={`ds-button ds-view-btn ${viewMode === 'list' ? 'is-active' : ''}`}
                  aria-pressed={viewMode === 'list'}
                  aria-label="Kiểu xem danh sách"
                  title="Chế độ danh sách"
                  onClick={() => setViewMode('list')}
                >
                  <List size={18} aria-hidden="true" />
                </button>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Error state */}
      {error && (
        <div className="ds-error-banner" role="alert">
          <div className="ds-error-text">
            <strong>Lỗi tải dữ liệu:</strong> {error}
          </div>
          <button
            type="button"
            className="ds-button ds-error-retry"
            onClick={() => setReloadToken((t) => t + 1)}
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>Thử lại</span>
          </button>
        </div>
      )}

      {/* Results Bar (Top count, GT legend & quick pagination) */}
      {!error && (loading || items.length > 0) && (
        <div className="ds-results-bar">
          <div className="ds-results-left">
            <span className="ds-results-count" role="status">
              {loading ? (
                <span className="ds-loading-text">
                  <RefreshCw size={14} className="ds-spin" aria-hidden="true" />
                  <span>Đang tải dữ liệu ảnh SHWD...</span>
                </span>
              ) : (
                <span>
                  <strong>{rangeText}</strong>
                  {total !== totalDataset && totalDataset > 0 && (
                    <span className="ds-total-caption">
                      {' '}
                      (trong tổng {totalDataset.toLocaleString('vi-VN')})
                    </span>
                  )}
                </span>
              )}
            </span>

            <div className="ds-gt-legend" aria-label="Chú thích nhãn">
              <span className="ds-legend-item" title="Nhãn 0: Có mũ bảo hộ">
                <span className="ds-legend-dot ds-legend-hat" />
                <span>Có mũ</span>
              </span>
              <span className="ds-legend-item" title="Nhãn 1: Không mũ bảo hộ">
                <span className="ds-legend-dot ds-legend-head" />
                <span>Không mũ</span>
              </span>
            </div>
          </div>

          {!loading && totalPages > 1 && (
            <div className="ds-pagination-controls">
              <button
                type="button"
                className="ds-button ds-page-btn"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                aria-label="Trang trước"
              >
                <ChevronLeft size={16} aria-hidden="true" />
                <span>Trước</span>
              </button>

              <span className="ds-page-info">
                {page} / {totalPages}
              </span>

              <button
                type="button"
                className="ds-button ds-page-btn"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => p + 1)}
                aria-label="Trang sau"
              >
                <span>Sau</span>
                <ChevronRight size={16} aria-hidden="true" />
              </button>
            </div>
          )}
        </div>
      )}

      {/* Loading Skeleton Grid (Reserves space, prevents layout jump) */}
      {loading && (
        <div className="ds-grid ds-grid-skeleton" aria-hidden="true">
          {Array.from({ length: 8 }).map((_, i) => (
            <div key={i} className="ds-skeleton-card">
              <div className="ds-skeleton-media" />
              <div className="ds-skeleton-body">
                <div className="ds-skeleton-line ds-skeleton-line-title" />
                <div className="ds-skeleton-line ds-skeleton-line-sub" />
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Empty results */}
      {!loading && !error && items.length === 0 && (
        <div className="ds-empty-state">
          <p className="ds-empty-title">
            Không tìm thấy ảnh phù hợp với tiêu chí lọc
          </p>
          <p className="ds-empty-desc">
            Vui lòng thử lại với ID ảnh khác hoặc đặt lại bộ lọc.
          </p>
          <button
            type="button"
            className="ds-button ds-empty-reset-btn"
            onClick={handleResetFilters}
          >
            <RotateCcw size={15} aria-hidden="true" />
            <span>Thiết lập lại bộ lọc</span>
          </button>
        </div>
      )}

      {/* Grid View with Real Native Button Cards */}
      {!loading && !error && items.length > 0 && viewMode === 'grid' && (
        <div className="ds-grid">
          {items.map((sample, idx) => (
            <button
              key={`${sample.split}:${sample.id}`}
              type="button"
              className="ds-card"
              onClick={() => setSelectedSampleIndex(idx)}
              aria-label={`Xem chi tiết ảnh ${sample.id}, tập ${sample.split}`}
            >
              <div className="ds-card-media">
                <img
                  src={getThumbnailUrl(sample.src)}
                  alt={`Ảnh ${sample.id}`}
                  loading="lazy"
                  className="ds-card-img"
                />
                {renderBoundingBoxes(sample)}
              </div>
              <div className="ds-card-body">
                <div className="ds-card-row-top">
                  <span className="ds-card-filename mono" title={sample.id}>
                    {sample.id.endsWith('.jpg') ? sample.id : `${sample.id}.jpg`}
                  </span>
                  <span className={`ds-badge-split ds-badge-split-${sample.split}`}>
                    {sample.split}
                  </span>
                </div>
                <div className="ds-card-row-bottom">
                  <span className="ds-card-dim mono">
                    {sample.width} × {sample.height}
                  </span>
                  {renderBadges(sample)}
                </div>
              </div>
            </button>
          ))}
        </div>
      )}

      {/* List View with Native Details Button Per Row */}
      {!loading && !error && items.length > 0 && viewMode === 'list' && (
        <div className="ds-table-container">
          <table className="ds-table">
            <thead>
              <tr>
                <th style={{ width: 75 }}>Ảnh</th>
                <th>Tên tệp</th>
                <th>Tập chia</th>
                <th>Kích thước</th>
                <th>Nhãn GT</th>
                <th style={{ textAlign: 'right' }}>Thao tác</th>
              </tr>
            </thead>
            <tbody>
              {items.map((sample, idx) => (
                <tr
                  key={`${sample.split}:${sample.id}`}
                  onClick={() => setSelectedSampleIndex(idx)}
                >
                  <td>
                    <div className="ds-table-thumb">
                      <img
                        src={getThumbnailUrl(sample.src)}
                        alt={sample.id}
                        loading="lazy"
                      />
                    </div>
                  </td>
                  <td className="mono" style={{ fontWeight: 500 }}>
                    {sample.id.endsWith('.jpg') ? sample.id : `${sample.id}.jpg`}
                  </td>
                  <td>
                    <span
                      className={`ds-badge-split ds-badge-split-${sample.split}`}
                    >
                      {sample.split}
                    </span>
                  </td>
                  <td
                    className="mono"
                    style={{ color: '#62655c', fontSize: 12 }}
                  >
                    {sample.width} × {sample.height}
                  </td>
                  <td>{renderBadges(sample)}</td>
                  <td style={{ textAlign: 'right' }}>
                    <button
                      type="button"
                      className="ds-button ds-table-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedSampleIndex(idx);
                      }}
                      aria-label={`Xem chi tiết ${sample.id}`}
                    >
                      Xem chi tiết
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Bottom Pagination Bar */}
      {!loading && !error && items.length > 0 && (
        <div className="ds-pagination-bottom">
          <div className="ds-results-count">
            Đang hiển thị <strong>{rangeText}</strong>
          </div>

          <div className="ds-pagination-controls">
            <button
              type="button"
              className="ds-button ds-page-btn"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              aria-label="Trang trước"
            >
              <ChevronLeft size={16} aria-hidden="true" />
              <span>Trước</span>
            </button>

            <span className="ds-page-info">
              Trang <strong>{page}</strong> / {totalPages || 1}
            </span>

            <button
              type="button"
              className="ds-button ds-page-btn"
              disabled={page >= totalPages || totalPages === 0}
              onClick={() => setPage((p) => p + 1)}
              aria-label="Trang sau"
            >
              <span>Sau</span>
              <ChevronRight size={16} aria-hidden="true" />
            </button>
          </div>
        </div>
      )}

      {/* Modal with in-page navigation context */}
      {selectedSampleIndex !== null && items[selectedSampleIndex] && (
        <>
          <SampleViewerModal
            sample={items[selectedSampleIndex]}
            onClose={() => setSelectedSampleIndex(null)}
            onSelectNext={() => {
              setSelectedSampleIndex((prev) =>
                prev !== null && prev < items.length - 1 ? prev + 1 : prev
              );
            }}
            onSelectPrev={() => {
              setSelectedSampleIndex((prev) =>
                prev !== null && prev > 0 ? prev - 1 : prev
              );
            }}
            totalCount={items.length}
            currentIndex={selectedSampleIndex}
          />
        </>
      )}
    </div>
  );
};
