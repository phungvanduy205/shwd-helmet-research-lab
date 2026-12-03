import {
  AlertTriangle,
  Clock,
  Film,
  Pause,
  Play,
  Upload,
  X,
} from 'lucide-react';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import './video-workspace.css';
import type { DetectionBox, PredictResponse } from './CameraScreen';

export interface VideoScreenProps {
  onSourceChange?: (mode: 'camera' | 'image' | 'video') => void;
}

const VIDEO_CONFIDENCE = 0.35;

export const VideoScreen: React.FC<VideoScreenProps> = ({ onSourceChange }) => {
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState('');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [filterClass, setFilterClass] = useState<'all' | 'hat' | 'person'>('all');
  const [frame, setFrame] = useState<{
    url: string;
    time: number;
    v8: PredictResponse;
    v11: PredictResponse | null;
  } | null>(null);

  const frameUrl = useRef('');
  const video = useRef<HTMLVideoElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!file) {
      setUrl('');
      return;
    }
    const objectUrl = URL.createObjectURL(file);
    setUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  useEffect(() => () => {
    if (frameUrl.current) URL.revokeObjectURL(frameUrl.current);
  }, []);

  useEffect(() => {
    setFrame(null);
    if (frameUrl.current) {
      URL.revokeObjectURL(frameUrl.current);
      frameUrl.current = '';
    }
  }, [url]);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    let controller: AbortController | undefined;
    let requestTimeout: ReturnType<typeof setTimeout> | undefined;
    if (!running || !url) return;

    const capture = async () => {
      const element = video.current;
      if (cancelled || !element || element.paused || element.ended) return;
      if (element.seeking || element.readyState < 2) {
        timer = setTimeout(capture, 200);
        return;
      }

      const at = element.currentTime;
      const canvas = document.createElement('canvas');
      const scale = Math.min(1, 640 / element.videoWidth);
      canvas.width = Math.round(element.videoWidth * scale);
      canvas.height = Math.round(element.videoHeight * scale);

      try {
        canvas.getContext('2d')!.drawImage(element, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise<Blob | null>((resolve) =>
          canvas.toBlob(resolve, 'image/jpeg', 0.8)
        );
        if (cancelled || !blob) return;

        controller = new AbortController();
        requestTimeout = setTimeout(() => controller?.abort(), 20000);

        const v8Form = new FormData();
        v8Form.append('file', blob, 'video-frame.jpg');
        const v8Res = await fetch(
          `/api/predict?model=yolov8&confidence=${VIDEO_CONFIDENCE}&pipeline=camera_fast`,
          { method: 'POST', body: v8Form, signal: controller.signal }
        );
        if (cancelled) return;
        if (v8Res.status === 429) {
          timer = setTimeout(capture, 400);
          return;
        }
        if (!v8Res.ok) {
          const detail = await v8Res.json().catch(() => null);
          throw new Error(
            typeof detail?.detail === 'string' ? detail.detail : `Backend trả lỗi ${v8Res.status}`
          );
        }
        const v8Data = (await v8Res.json()) as PredictResponse;
        if (cancelled) return;

        let v11Data: PredictResponse | null = null;
        try {
          const v11Form = new FormData();
          v11Form.append('file', blob, 'video-frame.jpg');
          const v11Res = await fetch(
            `/api/predict?model=yolo11&confidence=${VIDEO_CONFIDENCE}&pipeline=camera_fast`,
            { method: 'POST', body: v11Form, signal: controller.signal }
          );
          if (!cancelled && v11Res.ok) {
            v11Data = (await v11Res.json()) as PredictResponse;
          }
        } catch {
          // Keep v8 frame even if v11 secondary pass fails
        }
        if (cancelled) return;

        const next = URL.createObjectURL(blob);
        if (frameUrl.current) URL.revokeObjectURL(frameUrl.current);
        frameUrl.current = next;
        setFrame({ url: next, time: at, v8: v8Data, v11: v11Data });
        setError('');
        timer = setTimeout(capture, 120);
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error && err.name !== 'AbortError'
              ? err.message
              : 'Backend phản hồi quá chậm. Bấm Phân tích video để thử lại.'
          );
          setRunning(false);
        }
      } finally {
        clearTimeout(requestTimeout);
      }
    };

    void capture();
    return () => {
      cancelled = true;
      clearTimeout(timer);
      clearTimeout(requestTimeout);
      controller?.abort();
    };
  }, [url, running]);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const selected = event.target.files?.[0];
    event.target.value = '';
    if (!selected) return;
    if (selected.size > 250 * 1024 * 1024) {
      setError('Chọn video tối đa 250 MB.');
      return;
    }
    setRunning(false);
    setError('');
    setFile(selected);
  };

  const handleToggleRunning = () => {
    if (running) {
      setRunning(false);
      video.current?.pause();
    } else {
      setRunning(true);
      void video.current?.play().catch(() => setError('Bấm nút phát trên video để bắt đầu.'));
    }
  };

  const filterDetections = useCallback(
    (pred: PredictResponse | null): DetectionBox[] => {
      if (!pred?.detections) return [];
      const valid = pred.detections.filter((d) => d.confidence >= VIDEO_CONFIDENCE);
      if (filterClass === 'hat') return valid.filter((d) => d.classId === 0);
      if (filterClass === 'person') return valid.filter((d) => d.classId === 1);
      return valid;
    },
    [filterClass]
  );

  const countDetections = (pred: PredictResponse | null) => {
    if (!pred?.detections) return { hat: 0, person: 0 };
    const valid = pred.detections.filter((d) => d.confidence >= VIDEO_CONFIDENCE);
    return {
      hat: valid.filter((d) => d.classId === 0).length,
      person: valid.filter((d) => d.classId === 1).length,
    };
  };

  const renderSvgBoxes = (pred: PredictResponse) => {
    const boxes = filterDetections(pred);
    return (
      <svg
        viewBox={`0 0 ${pred.width} ${pred.height}`}
        className="analyzed-svg-overlay"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {boxes.map((box, index) => {
          const isHat = box.classId === 0;
          const strokeColor = isHat ? '#059669' : '#dc2626';
          const fillColor = isHat ? 'rgba(5, 150, 105, 0.16)' : 'rgba(220, 38, 38, 0.16)';
          const [x1, y1, x2, y2] = box.box;
          const textY = Math.max(14, y1 - 4);
          const label = isHat
            ? `Mũ bảo hộ · ${Math.round(box.confidence * 100)}%`
            : `Không mũ · ${Math.round(box.confidence * 100)}%`;

          return (
            <g key={index}>
              <rect
                x={x1}
                y={y1}
                width={Math.max(0, x2 - x1)}
                height={Math.max(0, y2 - y1)}
                fill={fillColor}
                stroke={strokeColor}
                strokeWidth="2.5"
                rx="2"
              />
              <text
                x={x1 + 2}
                y={textY}
                fill="#ffffff"
                fontSize="13"
                fontWeight="600"
                fontFamily="system-ui, -apple-system, sans-serif"
                stroke={strokeColor}
                strokeWidth="3.2"
                strokeLinejoin="round"
                paintOrder="stroke fill"
              >
                {label}
              </text>
            </g>
          );
        })}
      </svg>
    );
  };

  const v8Counts = countDetections(frame?.v8 ?? null);
  const v11Counts = countDetections(frame?.v11 ?? null);

  return (
    <div className="vws-root ws-camera-root">
      <div className="ws-header-compact">
        <h1 className="ws-header-title">Nhận diện mũ bảo hộ</h1>
        <div className="ws-health-dock">
          <div className={`ws-health-pill ${running ? 'ws-pill-ready' : 'ws-pill-idle'}`}>
            <span className={`ws-status-dot ${running ? 'dot-ready' : 'dot-idle'}`} aria-hidden="true" />
            <span>{running ? 'Đang phân tích · YOLOv8 & YOLO11' : 'Sẵn sàng · YOLOv8 & YOLO11'}</span>
          </div>
        </div>
      </div>

      {/* Unified Toolbar matching Camera & Ảnh */}
      <div className="ws-toolbar">
        <div className="ws-toolbar-left">
          <div className="ws-source-segmented" role="group" aria-label="Chọn nguồn nhận diện">
            <button
              type="button"
              className="ws-seg-btn"
              aria-pressed={false}
              onClick={() => onSourceChange?.('camera')}
            >
              Camera
            </button>
            <button
              type="button"
              className="ws-seg-btn"
              aria-pressed={false}
              onClick={() => onSourceChange?.('image')}
            >
              Ảnh
            </button>
            <button
              type="button"
              className="ws-seg-btn is-active"
              aria-pressed={true}
            >
              Video
            </button>
          </div>

          <input
            ref={fileInputRef}
            id="vws-file-input"
            type="file"
            accept="video/mp4,video/webm,video/quicktime"
            style={{ display: 'none' }}
            aria-label="Chọn tệp video MP4, WebM hoặc QuickTime tối đa 250 MB"
            onChange={handleFileChange}
          />
          <button
            type="button"
            className={`ws-btn ${url ? 'ws-btn-outline' : 'ws-btn-primary'}`}
            onClick={() => fileInputRef.current?.click()}
            title={file ? file.name : 'Chọn video'}
          >
            <Upload size={14} aria-hidden="true" />
            <span>{file ? 'Đổi video' : 'Chọn video'}</span>
          </button>

          {url && (
            <button
              type="button"
              className={`ws-btn ${running ? 'ws-btn-danger' : 'ws-btn-primary'}`}
              onClick={handleToggleRunning}
              aria-label={running ? 'Tạm dừng phân tích' : 'Bắt đầu phân tích video'}
            >
              {running ? (
                <>
                  <Pause size={14} aria-hidden="true" />
                  <span>Tạm dừng</span>
                </>
              ) : (
                <>
                  <Play size={14} fill="currentColor" aria-hidden="true" />
                  <span>Phân tích video</span>
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {error && (
        <div role="alert" className="ws-alert ws-alert-danger">
          <div className="ws-alert-body">
            <AlertTriangle size={15} className="ws-alert-icon" aria-hidden="true" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            className="ws-btn ws-btn-sm ws-btn-ghost"
            onClick={() => setError('')}
            aria-label="Đóng thông báo lỗi"
          >
            <X size={14} aria-hidden="true" />
          </button>
        </div>
      )}

      {!url ? (
        <div className="ws-stage-container">
          <div
            className="ws-viewport ws-upload-viewport"
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
            }}
          >
            <div className="ws-stage-empty ws-dropzone-empty">
              <div className="ws-stage-empty-icon">
                <Film size={28} aria-hidden="true" />
              </div>
              <div className="ws-stage-empty-title">Chưa có tệp video</div>
              <div className="ws-stage-empty-sub">
                Chọn tệp MP4, WebM hoặc QuickTime (tối đa 250 MB) để so sánh YOLOv8 &amp; YOLO11.
              </div>
              <button
                type="button"
                className="ws-btn ws-btn-primary ws-btn-sm"
                style={{ marginTop: 12 }}
                onClick={(e) => {
                  e.stopPropagation();
                  fileInputRef.current?.click();
                }}
              >
                <Upload size={14} aria-hidden="true" />
                <span>Chọn video từ máy</span>
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="ws-dual-camera-grid is-triple">
          {/* Panel 1: Video gốc */}
          <section className="ws-dual-panel ws-dual-panel-live" aria-label="Video gốc">
            <header className="ws-dual-panel-header">
              <div className="ws-dual-panel-title-group">
                <span className="ws-model-dot is-source" aria-hidden="true" />
                <h2 className="ws-dual-panel-title">1. Video gốc</h2>
              </div>
              <div className="ws-dual-panel-status">
                <span className={`ws-status-tag ${running ? 'is-live' : 'is-idle'}`}>
                  <span>{running ? 'LIVE' : 'Tạm dừng'}</span>
                </span>
              </div>
            </header>
            <div className="ws-viewport ws-dual-viewport">
              <video
                ref={video}
                src={url}
                controls
                muted
                playsInline
                preload="metadata"
                className="ws-dual-live-video"
                aria-label="Trình phát video nguồn"
                onPlay={() => setRunning(true)}
                onPause={() => setRunning(false)}
                onEnded={() => setRunning(false)}
                onSeeking={() => setRunning(false)}
                onSeeked={() => {
                  if (video.current && !video.current.paused) setRunning(true);
                }}
                onError={() => {
                  setRunning(false);
                  setError('Trình duyệt không giải mã được video. Thử MP4 H.264 hoặc WebM.');
                }}
              />
            </div>
          </section>

          {/* Panel 2: YOLOv8 */}
          <section className="ws-dual-panel ws-dual-panel-result" aria-label="Kết quả YOLOv8">
            <header className="ws-dual-panel-header">
              <div className="ws-dual-panel-title-group">
                <span className="ws-model-dot is-v8" aria-hidden="true" />
                <h2 className="ws-dual-panel-title">2. YOLOv8</h2>
                {frame?.v8 && (
                  <span className="ws-dual-latency-badge">
                    <Clock size={11} aria-hidden="true" />
                    <span>{frame.v8.latencyMs.toFixed(1)} ms</span>
                  </span>
                )}
              </div>
              <div className="ws-dual-panel-status">
                {frame?.v8 ? (
                  <div className="ws-panel-counts">
                    <span className="ws-count-chip is-hat">{v8Counts.hat} mũ</span>
                    <span className="ws-count-chip is-person">{v8Counts.person} không mũ</span>
                  </div>
                ) : (
                  <span className="ws-status-tag is-idle">
                    <span>{running ? 'Đang chạy' : 'Sẵn sàng'}</span>
                  </span>
                )}
              </div>
            </header>
            <div className="ws-viewport ws-dual-viewport">
              {frame ? (
                <div className="analyzed-frame-box">
                  <div
                    className="analyzed-stage-inner"
                    style={{ aspectRatio: `${frame.v8.width} / ${frame.v8.height}` }}
                  >
                    <img
                      src={frame.url}
                      alt={`YOLOv8 tại ${frame.time.toFixed(2)}s`}
                      className="analyzed-img"
                    />
                    {renderSvgBoxes(frame.v8)}
                  </div>
                </div>
              ) : (
                <div className={`ws-stage-empty ${running ? 'is-loading' : ''}`}>
                  {running ? <div className="ws-pulse-loader" aria-hidden="true" /> : <Play size={26} />}
                  <div className="ws-stage-empty-title">
                    {running ? 'Đang trích xuất YOLOv8...' : 'Bấm Phân tích video'}
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Panel 3: YOLO11 */}
          <section className="ws-dual-panel ws-dual-panel-result" aria-label="Kết quả YOLO11">
            <header className="ws-dual-panel-header">
              <div className="ws-dual-panel-title-group">
                <span className="ws-model-dot is-v11" aria-hidden="true" />
                <h2 className="ws-dual-panel-title">3. YOLO11</h2>
                {frame?.v11 && (
                  <span className="ws-dual-latency-badge">
                    <Clock size={11} aria-hidden="true" />
                    <span>{frame.v11.latencyMs.toFixed(1)} ms</span>
                  </span>
                )}
              </div>
              <div className="ws-dual-panel-status">
                {frame?.v11 ? (
                  <div className="ws-panel-counts">
                    <span className="ws-count-chip is-hat">{v11Counts.hat} mũ</span>
                    <span className="ws-count-chip is-person">{v11Counts.person} không mũ</span>
                  </div>
                ) : (
                  <span className="ws-status-tag is-idle">
                    <span>{running ? 'Đang chạy' : 'Sẵn sàng'}</span>
                  </span>
                )}
              </div>
            </header>
            <div className="ws-viewport ws-dual-viewport">
              {frame?.v11 ? (
                <div className="analyzed-frame-box">
                  <div
                    className="analyzed-stage-inner"
                    style={{ aspectRatio: `${frame.v11.width} / ${frame.v11.height}` }}
                  >
                    <img
                      src={frame.url}
                      alt={`YOLO11 tại ${frame.time.toFixed(2)}s`}
                      className="analyzed-img"
                    />
                    {renderSvgBoxes(frame.v11)}
                  </div>
                </div>
              ) : (
                <div className={`ws-stage-empty ${running ? 'is-loading' : ''}`}>
                  {running ? <div className="ws-pulse-loader" aria-hidden="true" /> : <Play size={26} />}
                  <div className="ws-stage-empty-title">
                    {running ? 'Đang chờ YOLO11...' : 'Bấm Phân tích video'}
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>
      )}

      {/* Minimalist Filter Strip matching Camera & Ảnh */}
      <div className="ws-counts-bar">
        <div className="ws-filter-group" role="group" aria-label="Lọc lớp hiển thị">
          <span className="ws-filter-prefix">Lọc:</span>
          <button
            type="button"
            className={`ws-filter-btn ${filterClass === 'all' ? 'is-active' : ''}`}
            onClick={() => setFilterClass('all')}
          >
            Tất cả
          </button>
          <button
            type="button"
            className={`ws-filter-btn ${filterClass === 'hat' ? 'is-active' : ''}`}
            onClick={() => setFilterClass('hat')}
          >
            Mũ
          </button>
          <button
            type="button"
            className={`ws-filter-btn ${filterClass === 'person' ? 'is-active' : ''}`}
            onClick={() => setFilterClass('person')}
          >
            Không mũ
          </button>
        </div>

        {frame && (
          <div className="ws-counts-group ws-counts-summary-pair" aria-live="polite">
            <div className="ws-model-count-pill">
              <span className="ws-model-dot is-v8" aria-hidden="true" />
              <span className="ws-model-count-name">YOLOv8:</span>
              <span className="ws-count-chip is-hat">{v8Counts.hat} mũ</span>
              <span className="ws-count-chip is-person">{v8Counts.person} không mũ</span>
            </div>
            {frame.v11 && (
              <div className="ws-model-count-pill">
                <span className="ws-model-dot is-v11" aria-hidden="true" />
                <span className="ws-model-count-name">YOLO11:</span>
                <span className="ws-count-chip is-hat">{v11Counts.hat} mũ</span>
                <span className="ws-count-chip is-person">{v11Counts.person} không mũ</span>
              </div>
            )}
          </div>
        )}

        {frame && (
          <div className="ws-latency-dock">
            <div className="ws-res-item">
              <span>{frame.time.toFixed(2)}s</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default VideoScreen;
