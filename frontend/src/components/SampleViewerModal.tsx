import {
  CheckSquare,
  ChevronLeft,
  ChevronRight,
  HardHat,
  Info,
  RotateCcw,
  Square,
  UserX,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import React, {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from 'react';
import { createPortal } from 'react-dom';
import { SampleImage } from '../types/dataset';
import './sample-viewer-modal.css';

export interface SampleViewerModalProps {
  sample: SampleImage | null;
  onClose: () => void;
  onSelectNext?: () => void;
  onSelectPrev?: () => void;
  totalCount?: number;
  currentIndex?: number;
}

/**
 * Safely format file name to avoid accidental double extension (e.g., id.jpg.jpg).
 */
const formatFileName = (id: string | number, src: string): string => {
  const sourceName = src.split(/[?#]/)[0].split('/').pop();
  if (sourceName && /\.(jpe?g|png|webp|bmp)$/i.test(sourceName)) {
    return sourceName;
  }
  const str = String(id);
  if (/\.(jpe?g|png|webp|bmp)$/i.test(str)) {
    return str;
  }
  return `${str}.jpg`;
};

/**
 * Vietnamese human-readable split label (Warm neutral tone, no purple/blue).
 */
const formatSplitLabel = (split?: string): string => {
  if (!split) return 'Không phân lớp';
  const lower = split.toLowerCase();
  if (lower === 'train') return 'Tập train';
  if (lower === 'val' || lower === 'validation' || lower === 'valid') return 'Tập val';
  if (lower === 'test') return 'Tập test';
  return `Tập ${split}`;
};

export const SampleViewerModal: React.FC<SampleViewerModalProps> = ({
  sample,
  onClose,
  onSelectNext,
  onSelectPrev,
  totalCount,
  currentIndex,
}) => {
  const titleId = useId();
  const descId = useId();

  // Layer preferences (preserved across sample switches)
  const [showHat, setShowHat] = useState(true);
  const [showPerson, setShowPerson] = useState(true);
  const [showLabels, setShowLabels] = useState(true);

  // View & inspection states
  const [zoomLevel, setZoomLevel] = useState(1);
  const [hoveredBoxIndex, setHoveredBoxIndex] = useState<number | null>(null);

  // Image load & error states
  const [, setImageLoaded] = useState(false);
  const [imageError, setImageError] = useState(false);
  const [retryCount, setRetryCount] = useState(0);

  // References
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const stageViewportRef = useRef<HTMLDivElement>(null);
  const openerRef = useRef<HTMLElement | null>(null);

  // Keep latest callbacks AND currentIndex/totalCount in refs to prevent stale navigation bounds
  const navRef = useRef({
    onClose,
    onSelectNext,
    onSelectPrev,
    currentIndex,
    totalCount,
  });
  useEffect(() => {
    navRef.current = {
      onClose,
      onSelectNext,
      onSelectPrev,
      currentIndex,
      totalCount,
    };
  });

  // Image identity resets: use sample.src + sample.split + sample.id (same id can exist in another split)
  // Layer preferences are strictly preserved.
  const sampleIdentity = sample ? `${sample.src}_${sample.split ?? ''}_${sample.id}` : '';

  useEffect(() => {
    if (sampleIdentity) {
      setZoomLevel(1);
      setHoveredBoxIndex(null);
      setImageLoaded(false);
      setImageError(false);
      setRetryCount(0);
    }
  }, [sampleIdentity]);

  // Modal focus lifecycle: depends ONLY on Boolean(sample)
  // Capture opener once when modal opens, and restore it only when modal closes (even after next/previous navigation)
  const isOpen = Boolean(sample);

  useEffect(() => {
    if (!isOpen) return;

    // Capture element previously focused before modal opened once
    openerRef.current = document.activeElement as HTMLElement | null;

    // Place initial focus on the accessible close button
    const focusTimer = setTimeout(() => {
      if (closeButtonRef.current) {
        closeButtonRef.current.focus();
      } else if (dialogRef.current) {
        dialogRef.current.focus();
      }
    }, 20);

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        navRef.current.onClose();
        return;
      }

      // Ignore Ctrl/Meta/Alt modified shortcuts so native browser zoom (Ctrl+/Ctrl-/Ctrl0) still works
      if (e.ctrlKey || e.metaKey || e.altKey) {
        return;
      }

      // Check whether user is currently focused on an input/form control
      const target = document.activeElement;
      const isInput =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        target?.getAttribute('contenteditable') === 'true';

      if (!isInput) {
        const { onSelectPrev: doPrev, onSelectNext: doNext, currentIndex: curIdx, totalCount: total } =
          navRef.current;
        const canPrev = Boolean(doPrev && (curIdx === undefined || curIdx > 0));
        const canNext = Boolean(
          doNext && (curIdx === undefined || total === undefined || curIdx < total - 1)
        );

        if (e.key === 'ArrowLeft' && canPrev) {
          e.preventDefault();
          doPrev?.();
        } else if (e.key === 'ArrowRight' && canNext) {
          e.preventDefault();
          doNext?.();
        } else if (e.key === '+' || e.key === '=') {
          e.preventDefault();
          setZoomLevel((z) => Math.min(2.5, +(z + 0.2).toFixed(1)));
        } else if (e.key === '-' || e.key === '_') {
          e.preventDefault();
          setZoomLevel((z) => Math.max(0.6, +(z - 0.2).toFixed(1)));
        } else if (e.key === '0') {
          e.preventDefault();
          setZoomLevel(1);
        }
      }

      // Robust focus trap preserving checkbox, details summary, and buttons
      if (e.key === 'Tab' && dialogRef.current) {
        const focusableSelector = [
          'button:not([disabled])',
          'input:not([disabled])',
          'select:not([disabled])',
          'textarea:not([disabled])',
          'a[href]',
          '[tabindex]:not([tabindex="-1"])',
          'summary',
        ].join(', ');

        const focusable = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(focusableSelector)
        ).filter((el) => {
          return el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0;
        });

        if (focusable.length === 0) {
          e.preventDefault();
          return;
        }

        const first = focusable[0];
        const last = focusable[focusable.length - 1];

        if (e.shiftKey) {
          if (document.activeElement === first || document.activeElement === dialogRef.current) {
            e.preventDefault();
            last.focus();
          }
        } else {
          if (document.activeElement === last) {
            e.preventDefault();
            first.focus();
          }
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);

    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      clearTimeout(focusTimer);
      document.body.style.overflow = prevOverflow;
      if (openerRef.current && typeof openerRef.current.focus === 'function') {
        openerRef.current.focus();
      }
      openerRef.current = null;
    };
  }, [isOpen]); // Depend ONLY on Boolean(sample)

  // Measure actual scroll viewport using computed padding, avoiding ResizeObserver loops
  const [viewportSize, setViewportSize] = useState<{ width: number; height: number } | null>(null);

  useEffect(() => {
    const el = stageViewportRef.current;
    if (!el || !sample) return;

    const measure = () => {
      const computed = window.getComputedStyle(el);
      const paddingLeft = parseFloat(computed.paddingLeft) || 0;
      const paddingRight = parseFloat(computed.paddingRight) || 0;
      const paddingTop = parseFloat(computed.paddingTop) || 0;
      const paddingBottom = parseFloat(computed.paddingBottom) || 0;
      const availW = Math.max(40, el.clientWidth - paddingLeft - paddingRight);
      const availH = Math.max(40, el.clientHeight - paddingTop - paddingBottom);

      setViewportSize((prev) => {
        if (prev && Math.abs(prev.width - availW) < 1 && Math.abs(prev.height - availH) < 1) {
          return prev;
        }
        return { width: availW, height: availH };
      });
    };

    measure();

    let rafId: number | null = null;
    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(() => {
        if (rafId !== null) cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(() => {
          measure();
        });
      });
      observer.observe(el);
    }

    const onWinResize = () => {
      if (rafId !== null) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        measure();
      });
    };
    window.addEventListener('resize', onWinResize);

    return () => {
      window.removeEventListener('resize', onWinResize);
      if (rafId !== null) cancelAnimationFrame(rafId);
      observer?.disconnect();
    };
  }, [isOpen]);

  // Compute shared image/canvas/SVG rectangle with exact floating aspect dimensions (no independent rounding)
  const canvasDimensions = useMemo(() => {
    if (!sample || !sample.width || !sample.height || !viewportSize) return null;
    const aspect = sample.width / sample.height;
    const availW = viewportSize.width;
    const availH = viewportSize.height;

    let baseW = availW;
    let baseH = baseW / aspect;

    if (baseH > availH) {
      baseH = availH;
      baseW = baseH * aspect;
    }

    return {
      width: baseW * zoomLevel,
      height: baseH * zoomLevel,
    };
  }, [sample?.width, sample?.height, viewportSize, zoomLevel]);

  // Zoom toolbar handlers
  const handleZoomIn = useCallback(() => {
    setZoomLevel((z) => Math.min(2.5, +(z + 0.2).toFixed(1)));
  }, []);

  const handleZoomOut = useCallback(() => {
    setZoomLevel((z) => Math.max(0.6, +(z - 0.2).toFixed(1)));
  }, []);

  const handleZoomReset = useCallback(() => {
    setZoomLevel(1);
  }, []);

  if (!sample) return null;

  const fileName = formatFileName(sample.id, sample.src);
  const splitLabel = formatSplitLabel(sample.split);
  const splitClass = sample.split ? `svm-split-${sample.split.toLowerCase()}` : 'svm-split-default';

  const hatBoxes = sample.boxes.filter((b) => b[0] === 0);
  const personBoxes = sample.boxes.filter((b) => b[0] === 1);

  const canGoPrev = Boolean(onSelectPrev && (currentIndex === undefined || currentIndex > 0));
  const canGoNext = Boolean(
    onSelectNext &&
      (currentIndex === undefined || totalCount === undefined || currentIndex < totalCount - 1)
  );

  return createPortal(
    <div
      className="svm-overlay"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={descId}
        tabIndex={-1}
        className="svm-dialog"
      >
        {/* ================================================================
            Modal Header (Light warm neutral research UI)
            ================================================================ */}
        <header className="svm-header">
          <div className="svm-header-row">
            {/* Title & Metadata Group */}
            <div className="svm-title-group">
              <span className={`svm-split-badge ${splitClass}`}>
                {splitLabel}
              </span>
              {currentIndex !== undefined && totalCount !== undefined && (
                <span
                  className="svm-counter-pill"
                  aria-label={`Mẫu số ${currentIndex + 1} trên tổng số ${totalCount} ảnh`}
                >
                  {currentIndex + 1} / {totalCount}
                </span>
              )}
              <h2 id={titleId} className="svm-modal-title" title={fileName}>
                {fileName}
              </h2>
            </div>

            {/* Actions: Navigation & Close (All >= 44x44px) */}
            <div className="svm-header-actions">
              <div className="svm-nav-group" role="group" aria-label="Điều hướng ảnh mẫu">
                <button
                  type="button"
                  className="svm-btn svm-btn-nav"
                  onClick={onSelectPrev}
                  disabled={!canGoPrev}
                  aria-label="Xem ảnh trước (Phím mũi tên trái)"
                  title="Ảnh trước (←)"
                >
                  <ChevronLeft size={18} aria-hidden="true" />
                  <span className="svm-nav-label">Trước</span>
                </button>
                <button
                  type="button"
                  className="svm-btn svm-btn-nav"
                  onClick={onSelectNext}
                  disabled={!canGoNext}
                  aria-label="Xem ảnh tiếp theo (Phím mũi tên phải)"
                  title="Ảnh tiếp theo (→)"
                >
                  <span className="svm-nav-label">Sau</span>
                  <ChevronRight size={18} aria-hidden="true" />
                </button>
              </div>

              {/* Accessible Close Button (>= 44x44px) */}
              <button
                ref={closeButtonRef}
                type="button"
                className="svm-btn-close"
                onClick={onClose}
                aria-label="Đóng cửa sổ chi tiết ảnh (Phím Escape)"
                title="Đóng cửa sổ (Esc)"
              >
                <X size={20} aria-hidden="true" />
              </button>
            </div>
          </div>
        </header>

        {/* ================================================================
            Modal Body: Image Stage (Left) & Inspection Sidebar (Right)
            ================================================================ */}
        <div className="svm-body">
          {/* Stage Container: Holds scrollable viewport + dedicated zoom toolbar sibling */}
          <div className="svm-stage-container">
            {/* Scrollable Viewport Stage (Only dark region) */}
            <div
              ref={stageViewportRef}
              className={`svm-stage-viewport ${zoomLevel > 1 ? 'is-zoomed' : 'is-default-zoom'}`}
              role="region"
              aria-label="Khung hiển thị hình ảnh và nhãn đối chứng"
              tabIndex={0}
            >
              {imageError ? (
                <div className="svm-stage-message" role="alert">
                  <Info size={36} className="svm-error-icon" aria-hidden="true" />
                  <div className="svm-message-desc">
                    Không tải được ảnh. Kiểm tra kết nối và thử lại.
                  </div>
                  <button
                    type="button"
                    className="svm-btn svm-btn-retry"
                    onClick={() => {
                      setImageError(false);
                      setImageLoaded(false);
                      setRetryCount((c) => c + 1);
                    }}
                  >
                    <RotateCcw size={16} aria-hidden="true" />
                    <span>Thử tải lại</span>
                  </button>
                </div>
              ) : (
                <div
                  className="svm-canvas"
                  style={{
                    width: canvasDimensions ? `${canvasDimensions.width}px` : '100%',
                    height: canvasDimensions ? `${canvasDimensions.height}px` : 'auto',
                    aspectRatio: `${sample.width} / ${sample.height}`,
                  }}
                >
                  {/* Real Source Image */}
                  <img
                    key={`${sample.src}-${retryCount}`}
                    src={sample.src}
                    alt={`Mẫu ảnh kiểm định ${fileName}`}
                    className="svm-image"
                    onLoad={() => {
                      setImageLoaded(true);
                      setImageError(false);
                    }}
                    onError={() => {
                      setImageLoaded(true);
                      setImageError(true);
                    }}
                  />

                  {/* SVG Overlay: preserveAspectRatio xMidYMid meet aligned to exact same rectangle */}
                  <svg
                    viewBox={`0 0 ${sample.width} ${sample.height}`}
                    preserveAspectRatio="xMidYMid meet"
                    className="svm-svg"
                    aria-hidden="true"
                  >
                    {sample.boxes.map((box, idx) => {
                      const [classId, xc, yc, w, h] = box;
                      const isHat = classId === 0;

                      // Respect user layer toggles
                      if (isHat && !showHat) return null;
                      if (!isHat && !showPerson) return null;

                      // Normalized YOLO to SVG viewBox pixel coordinates
                      const boxX = (xc - w / 2) * sample.width;
                      const boxY = (yc - h / 2) * sample.height;
                      const boxW = Math.max(1, w * sample.width);
                      const boxH = Math.max(1, h * sample.height);

                      const isHovered = hoveredBoxIndex === idx;

                      // Consistent warm palette: Amber (#f59e0b) for hat, Warm grey (#62655c) for person
                      const strokeColor = isHat ? '#f59e0b' : '#62655c';
                      const fillColor = isHat
                        ? isHovered
                          ? 'rgba(245, 158, 11, 0.42)'
                          : 'rgba(245, 158, 11, 0.18)'
                        : isHovered
                        ? 'rgba(98, 101, 92, 0.44)'
                        : 'rgba(98, 101, 92, 0.20)';

                      const baseStrokeWidth = Math.max(
                        2,
                        Math.min(sample.width, sample.height) * 0.0035
                      );
                      const strokeWidth = isHovered ? baseStrokeWidth * 1.5 : baseStrokeWidth;

                      const labelText = isHat ? 'Có mũ' : 'Không mũ';
                      const tagW = isHat ? 62 : 78;
                      const tagH = 20;
                      const tagY = boxY >= tagH + 4 ? boxY - tagH - 2 : boxY + 2;

                      return (
                        <g
                          key={idx}
                          className={`svm-box-group ${isHovered ? 'is-hovered' : ''}`}
                          onMouseEnter={() => setHoveredBoxIndex(idx)}
                          onMouseLeave={() => setHoveredBoxIndex(null)}
                        >
                          <rect
                            x={boxX}
                            y={boxY}
                            width={boxW}
                            height={boxH}
                            fill={fillColor}
                            stroke={strokeColor}
                            strokeWidth={strokeWidth}
                            rx="2"
                            className="svm-box-rect"
                          />

                          {showLabels && (
                            <g className="svm-box-label-group">
                              <rect
                                x={boxX}
                                y={tagY}
                                width={tagW}
                                height={tagH}
                                fill={isHat ? '#92400e' : '#62655c'}
                                rx="3"
                                className="svm-box-label-bg"
                              />
                              <text
                                x={boxX + 6}
                                y={tagY + 14}
                                fill="#ffffff"
                                fontSize="12"
                                fontFamily="var(--svm-font-sans)"
                                fontWeight="700"
                                className="svm-box-label-text"
                              >
                                {labelText}
                              </text>
                            </g>
                          )}
                        </g>
                      );
                    })}
                  </svg>
                </div>
              )}
            </div>

            {/* Dedicated Zoom Toolbar Sibling (Outside scrollable viewport, always reachable) */}
            <div
              className="svm-zoom-toolbar"
              role="toolbar"
              aria-label="Công cụ thu phóng hình ảnh"
            >
              <button
                type="button"
                className="svm-btn svm-btn-zoom"
                onClick={handleZoomOut}
                disabled={zoomLevel <= 0.6}
                aria-label="Thu nhỏ ảnh (Phím -)"
                title="Thu nhỏ (-)"
              >
                <ZoomOut size={18} aria-hidden="true" />
              </button>

              <span
                className="svm-zoom-text"
                aria-live="polite"
                aria-atomic="true"
                title="Tỷ lệ phóng hiện tại"
              >
                {Math.round(zoomLevel * 100)}%
              </span>

              <button
                type="button"
                className="svm-btn svm-btn-zoom"
                onClick={handleZoomIn}
                disabled={zoomLevel >= 2.5}
                aria-label="Phóng to ảnh (Phím +)"
                title="Phóng to (+)"
              >
                <ZoomIn size={18} aria-hidden="true" />
              </button>

              <button
                type="button"
                className="svm-btn svm-btn-zoom"
                onClick={handleZoomReset}
                disabled={zoomLevel === 1}
                aria-label="Khôi phục kích thước chuẩn 100% (Phím 0)"
                title="Đặt lại 100% (0)"
              >
                <RotateCcw size={16} aria-hidden="true" />
              </button>
            </div>
          </div>

          {/* Inspection & Metadata Sidebar (Light warm neutral, dark warm text) */}
          <aside className="svm-sidebar" aria-label="Bảng thông tin chi tiết và nhãn gán">
            {/* Plain Explanation of Ground Truth */}
            <div className="svm-sidebar-section">
              <div id={descId} className="svm-callout">
                <Info size={18} className="svm-callout-icon" aria-hidden="true" />
                <div className="svm-callout-content">
                  <div className="svm-callout-title">Nhãn đối chứng</div>
                  <p className="svm-callout-text">
                    Nhãn đối chứng từ dataset, không phải dự đoán YOLO.
                  </p>
                </div>
              </div>
            </div>

            {/* Layer Visibility Toggles */}
            <div className="svm-sidebar-section">
              <h3 className="svm-section-title">Lớp đối tượng</h3>
              <div className="svm-layer-toggles">
                {/* Class 0 Toggle */}
                <button
                  type="button"
                  aria-pressed={showHat}
                  onClick={() => setShowHat((prev) => !prev)}
                  className={`svm-toggle-btn ${showHat ? 'is-active-class0' : ''}`}
                >
                  <div className="svm-toggle-left">
                    {showHat ? (
                      <CheckSquare size={18} color="var(--svm-class0-color)" aria-hidden="true" />
                    ) : (
                      <Square size={18} color="var(--svm-text-muted)" aria-hidden="true" />
                    )}
                    <HardHat size={18} color="var(--svm-class0-color)" aria-hidden="true" />
                    <div className="svm-toggle-text">
                      <span className="svm-toggle-name">Có mũ</span>
                      <span className="svm-toggle-sub">hat • Lớp 0</span>
                    </div>
                  </div>
                  <span className="svm-toggle-badge svm-toggle-badge-0">
                    {hatBoxes.length} hộp
                  </span>
                </button>

                {/* Class 1 Toggle */}
                <button
                  type="button"
                  aria-pressed={showPerson}
                  onClick={() => setShowPerson((prev) => !prev)}
                  className={`svm-toggle-btn ${showPerson ? 'is-active-class1' : ''}`}
                >
                  <div className="svm-toggle-left">
                    {showPerson ? (
                      <CheckSquare size={18} color="var(--svm-class1-color)" aria-hidden="true" />
                    ) : (
                      <Square size={18} color="var(--svm-text-muted)" aria-hidden="true" />
                    )}
                    <UserX size={18} color="var(--svm-class1-color)" aria-hidden="true" />
                    <div className="svm-toggle-text">
                      <span className="svm-toggle-name">Không mũ</span>
                      <span className="svm-toggle-sub">person • Lớp 1</span>
                    </div>
                  </div>
                  <span className="svm-toggle-badge svm-toggle-badge-1">
                    {personBoxes.length} hộp
                  </span>
                </button>

                {/* Text Label Checkbox: Concise functional Vietnamese 'Hiện tên lớp' */}
                <label className="svm-checkbox-row">
                  <input
                    type="checkbox"
                    checked={showLabels}
                    onChange={(e) => setShowLabels(e.target.checked)}
                    className="svm-checkbox-input"
                  />
                  <span>Hiện tên lớp</span>
                </label>
              </div>
            </div>

            {/* Essential Image Specs */}
            <div className="svm-sidebar-section">
              <h3 className="svm-section-title">Thông số ảnh</h3>
              <div className="svm-specs-list">
                <div className="svm-spec-item">
                  <span className="svm-spec-label">Tên tệp:</span>
                  <span className="svm-spec-value svm-spec-mono">{fileName}</span>
                </div>
                <div className="svm-spec-item">
                  <span className="svm-spec-label">Phân tập:</span>
                  <span className="svm-spec-value">{splitLabel}</span>
                </div>
                <div className="svm-spec-item">
                  <span className="svm-spec-label">Kích thước ảnh:</span>
                  <span className="svm-spec-value svm-spec-mono">
                    {sample.width} &times; {sample.height} px
                  </span>
                </div>
                <div className="svm-spec-item">
                  <span className="svm-spec-label">Tỷ lệ khung hình:</span>
                  <span className="svm-spec-value svm-spec-mono">
                    {(sample.width / sample.height).toFixed(2)} : 1
                  </span>
                </div>
                <div className="svm-spec-item">
                  <span className="svm-spec-label">Tổng số vật thể:</span>
                  <span className="svm-spec-value svm-spec-mono">
                    {sample.boxes.length} bounding box
                  </span>
                </div>
              </div>
            </div>

            {/* Collapsed Coordinates Disclosure */}
            <div className="svm-sidebar-section">
              <details className="svm-coords-disclosure">
                <summary className="svm-coords-summary">
                  <div className="svm-coords-summary-left">
                    <span>Tọa độ chuẩn hóa [xc, yc, w, h]</span>
                    <span className="svm-coords-count">{sample.boxes.length}</span>
                  </div>
                  <span aria-hidden="true" style={{ fontSize: 12, color: 'var(--svm-text-muted)' }}>
                    &#9662;
                  </span>
                </summary>

                <div className="svm-coords-list" role="list">
                  {sample.boxes.map((box, i) => {
                    const isHat = box[0] === 0;
                    const isHovered = hoveredBoxIndex === i;
                    return (
                      <div
                        key={i}
                        role="listitem"
                        onMouseEnter={() => setHoveredBoxIndex(i)}
                        onMouseLeave={() => setHoveredBoxIndex(null)}
                        className={`svm-coords-item ${isHovered ? 'is-hovered' : ''}`}
                      >
                        <span className={isHat ? 'svm-coords-tag-0' : 'svm-coords-tag-1'}>
                          #{i + 1} {isHat ? 'Có mũ' : 'Không mũ'}
                        </span>
                        <span className="svm-coords-mono">
                          [{box[1].toFixed(2)}, {box[2].toFixed(2)}, {box[3].toFixed(2)}, {box[4].toFixed(2)}]
                        </span>
                      </div>
                    );
                  })}
                </div>
              </details>
            </div>
          </aside>
        </div>
      </div>
    </div>,
    document.body
  );
};

