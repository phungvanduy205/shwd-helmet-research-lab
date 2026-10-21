import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Clock,
  Cpu,
  Film,
  HardHat,
  Info,
  Pause,
  Play,
  RefreshCw,
  Upload,
  UploadCloud,
  UserX,
  Video,
  X,
} from 'lucide-react';
import React, { useEffect, useRef, useState } from 'react';
import type { DetectionModel, PredictResponse } from './CameraScreen';
export interface VideoScreenProps {
  onSourceChange?: (mode: 'camera' | 'image' | 'video') => void;
}

export const VideoScreen: React.FC<VideoScreenProps> = ({ onSourceChange }) => {
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState('');
  const [model, setModel] = useState<DetectionModel>('yolov8');
  const [confidence, setConfidence] = useState(0.35);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [frame, setFrame] = useState<{ url: string; time: number; prediction: PredictResponse } | null>(null);
  const frameUrl = useRef('');
  const video = useRef<HTMLVideoElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!file) { setUrl(''); return; }
    const objectUrl = URL.createObjectURL(file);
    setUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  useEffect(() => () => {
    if (frameUrl.current) URL.revokeObjectURL(frameUrl.current);
  }, []);

  useEffect(() => {
    setFrame(null);
    if (frameUrl.current) { URL.revokeObjectURL(frameUrl.current); frameUrl.current = ''; }
  }, [url, model, confidence]);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    let controller: AbortController | undefined;
    let requestTimeout: ReturnType<typeof setTimeout> | undefined;
    if (!running || !url) return;
    const capture = async () => {
      const element = video.current;
      if (cancelled || !element || element.paused || element.ended) return;
      if (element.seeking || element.readyState < 2) { timer = setTimeout(capture, 200); return; }
      const at = element.currentTime;
      const canvas = document.createElement('canvas');
      const scale = Math.min(1, 960 / element.videoWidth);
      canvas.width = Math.round(element.videoWidth * scale);
      canvas.height = Math.round(element.videoHeight * scale);
      try {
        canvas.getContext('2d')!.drawImage(element, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.85));
        if (cancelled || !blob) return;
        controller = new AbortController();
        requestTimeout = setTimeout(() => controller?.abort(), 15000);
        const data = new FormData();
        data.append('file', blob, 'video-frame.jpg');
        const response = await fetch(`/api/predict?model=${model}&confidence=${confidence}`, {
          method: 'POST', body: data, signal: controller.signal,
        });
        if (cancelled) return;
        if (response.status === 429) { timer = setTimeout(capture, 500); return; }
        if (!response.ok) {
          const detail = await response.json().catch(() => null);
          throw new Error(typeof detail?.detail === 'string' ? detail.detail : `Backend trả lỗi ${response.status}`);
        }
        const prediction = await response.json() as PredictResponse;
        if (cancelled) return;
        const next = URL.createObjectURL(blob);
        if (frameUrl.current) URL.revokeObjectURL(frameUrl.current);
        frameUrl.current = next;
        setFrame({ url: next, time: at, prediction });
        setError('');
        timer = setTimeout(capture, 250);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error && err.name !== 'AbortError' ? err.message : 'Backend phản hồi quá chậm. Bấm Phân tích video để thử lại.');
          setRunning(false);
        }
      } finally { clearTimeout(requestTimeout); }
    };
    void capture();
    return () => { cancelled = true; clearTimeout(timer); clearTimeout(requestTimeout); controller?.abort(); };
  }, [url, running, model, confidence]);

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

  const isVerified = Boolean(
    frame?.prediction?.verification?.method === 'clip' &&
    frame?.prediction?.verification?.ready === true
  );

  return (
    <div className="vws-root">
      {/* Header bar matching cool white & slate theme */}
      <div className="ws-header-compact">
        <h1 className="ws-header-title">Nhận diện trong video</h1>
        <div className="ws-health-dock">
          {running ? (
            <span className="ws-health-pill ws-pill-ready">
              <span className="ws-status-dot dot-ready" aria-hidden="true" />
              <span>Đang lấy mẫu khung hình</span>
            </span>
          ) : (
            <span className="ws-health-pill ws-pill-idle">
              <span className="ws-status-dot dot-idle" aria-hidden="true" />
              <span>{url ? 'Đã tải video · Tạm dừng' : 'Chờ tải tệp video'}</span>
            </span>
          )}
        </div>
      </div>

      {/* Compact Controls Toolbar (>= 40px touch targets, accessible file input) */}
      <div className="vws-toolbar-card">
        <div className="vws-toolbar-group">
          {/* Source Tabs: Camera | Ảnh | Video */}
          <div className="ws-tab-group" role="tablist" aria-label="Nguồn nhận diện">
            <button
              type="button"
              role="tab"
              aria-selected={false}
              className="ws-tab-btn"
              onClick={() => onSourceChange?.('camera')}
            >
              <Camera size={14} aria-hidden="true" />
              <span>Camera</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={false}
              className="ws-tab-btn"
              onClick={() => onSourceChange?.('image')}
            >
              <UploadCloud size={14} aria-hidden="true" />
              <span>Ảnh</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={true}
              className="ws-tab-btn is-active"
            >
              <Video size={14} aria-hidden="true" />
              <span>Video</span>
            </button>
          </div>

          {/* Keyboard-accessible File Upload */}
          <div className="vws-upload-wrapper">
            <input
              ref={fileInputRef}
              id="vws-file-input"
              type="file"
              accept="video/mp4,video/webm,video/quicktime"
              className="vws-sr-only-input"
              aria-label="Chọn tệp video MP4, WebM hoặc QuickTime tối đa 250 MB"
              onChange={handleFileChange}
            />
            <label
              htmlFor="vws-file-input"
              className="vws-file-trigger"
              title={file ? file.name : 'Chọn video'}
            >
              <Upload size={14} aria-hidden="true" />
              <span>{file ? 'Đổi video' : 'Chọn video'}</span>
            </label>
          </div>

          {/* Non-overflowing Filename Badge */}
          {file && (
            <div className="vws-file-meta" title={file.name}>
              <Film size={14} className="vws-file-meta-icon" aria-hidden="true" />
              <span className="vws-filename">{file.name}</span>
              <span className="vws-filesize">({(file.size / (1024 * 1024)).toFixed(1)} MB)</span>
            </div>
          )}

          {/* Model Selector */}
          <div className="vws-control-unit">
            <label htmlFor="vws-model-select" className="vws-control-label">
              Mô hình
            </label>
            <div className="vws-select-wrap">
              <select
                id="vws-model-select"
                aria-label="Mô hình video"
                className="vws-select"
                value={model}
                onChange={event => setModel(event.target.value as DetectionModel)}
              >
                <option value="yolov8">YOLOv8n</option>
                <option value="yolo11">YOLO11n</option>
              </select>
              <span className="vws-select-arrow" aria-hidden="true">▾</span>
            </div>
          </div>

          {/* Confidence Range Slider */}
          <div className="vws-control-unit">
            <div className="vws-conf-box">
              <label htmlFor="vws-conf-slider" className="vws-control-label">
                Ngưỡng
              </label>
              <input
                id="vws-conf-slider"
                aria-label="Ngưỡng video"
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                value={confidence}
                onChange={event => setConfidence(Number(event.target.value))}
                className="vws-slider"
              />
              <span className="vws-conf-val">{Math.round(confidence * 100)}%</span>
            </div>
          </div>
        </div>

        {/* Primary Analyze / Pause Button */}
        <div className="vws-toolbar-group">
          <button
            type="button"
            className={`vws-btn ${running ? 'vws-btn-pause' : 'vws-btn-primary'}`}
            disabled={!url}
            onClick={handleToggleRunning}
            aria-label={running ? 'Tạm dừng phân tích' : 'Bắt đầu phân tích video'}
          >
            {running ? (
              <>
                <Pause size={15} aria-hidden="true" />
                <span>Tạm dừng</span>
              </>
            ) : (
              <>
                <Play size={15} aria-hidden="true" />
                <span>Phân tích video</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Readable Error Alert Banner */}
      {error && (
        <div role="alert" className="vws-alert-banner">
          <div className="vws-alert-body">
            <AlertTriangle size={18} className="vws-alert-icon" aria-hidden="true" />
            <span className="vws-alert-text">{error}</span>
          </div>
          <button
            type="button"
            className="vws-alert-dismiss"
            onClick={() => setError('')}
            aria-label="Đóng thông báo lỗi"
          >
            <X size={14} aria-hidden="true" />
          </button>
        </div>
      )}

      {/* DOMINANT FROZEN ANALYZED FRAME STAGE (Near top, desktop max-height <= 300px) */}
      <section className="vws-dominant-stage" aria-label="Khung hình đã phân tích">
        <div className="vws-stage-viewport">
          {!url ? (
            <div className="vws-empty-stage">
              <div className="vws-empty-icon-wrap" aria-hidden="true">
                <Film size={26} />
              </div>
              <h2 className="vws-empty-title">Chưa có tệp video</h2>
              <p className="vws-empty-desc">
                Chọn tệp MP4, WebM hoặc QuickTime (tối đa 250 MB) để bắt đầu phân tích mũ bảo hộ theo từng khung hình.
              </p>
              <button
                type="button"
                className="vws-btn vws-btn-primary vws-btn-sm"
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={14} aria-hidden="true" />
                <span>Chọn video</span>
              </button>
            </div>
          ) : frame ? (
            <div className="vws-analyzed-stage-inner">
              <img
                src={frame.url}
                alt={`Khung hình video tại ${frame.time.toFixed(2)} giây`}
                className="vws-analyzed-img"
              />
              <svg
                viewBox={`0 0 ${frame.prediction.width} ${frame.prediction.height}`}
                className="vws-analyzed-svg"
                preserveAspectRatio="none"
              >
                {frame.prediction.detections.map((box, index) => {
                  const isHat = box.classId === 0;
                  const isUncertain = box.classId === 2;
                  const strokeColor = isHat
                    ? '#059669'
                    : isUncertain
                    ? '#d97706'
                    : '#dc2626';
                  const fillColor = isHat
                    ? 'rgba(5, 150, 105, 0.16)'
                    : isUncertain
                    ? 'rgba(217, 119, 6, 0.16)'
                    : 'rgba(220, 38, 38, 0.16)';
                  const x = box.box[0];
                  const y = box.box[1];
                  const w = box.box[2] - box.box[0];
                  const h = box.box[3] - box.box[1];
                  const textY = Math.max(14, y - 4);
                  const label = isUncertain
                    ? 'Không xác định'
                    : isHat
                    ? `Mũ bảo hộ · YOLO ${Math.round(box.confidence * 100)}%`
                    : `Không mũ · YOLO ${Math.round(box.confidence * 100)}%`;

                  return (
                    <g key={index} className="vws-detection-g">
                      <rect
                        x={x}
                        y={y}
                        width={w}
                        height={h}
                        fill={fillColor}
                        stroke={strokeColor}
                        strokeWidth="2.5"
                        rx="2"
                      />
                      <text
                        x={x + 2}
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

              {/* Floating metadata dock for frozen frame alignment */}
              <div className="vws-stage-meta-dock">
                <span className="vws-stage-pill">
                  <Clock size={12} aria-hidden="true" />
                  <span>{frame.time.toFixed(2)}s</span>
                </span>
                <span className="vws-stage-pill">
                  <Cpu size={12} aria-hidden="true" />
                  <span>{frame.prediction.latencyMs.toFixed(1)} ms</span>
                </span>
                {running && (
                  <span className="vws-stage-pill vws-stage-pill-live">
                    <span className="vws-live-dot" aria-hidden="true" />
                    <span>Đang lấy mẫu</span>
                  </span>
                )}
              </div>
            </div>
          ) : (
            <div className="vws-pending-stage">
              <div className="vws-pending-icon-wrap" aria-hidden="true">
                {running ? (
                  <RefreshCw size={24} className="vws-spin" />
                ) : (
                  <Play size={24} />
                )}
              </div>
              <h2 className="vws-pending-title">
                {running ? 'Đang trích xuất và phân tích khung hình...' : 'Sẵn sàng phân tích video'}
              </h2>
              <p className="vws-pending-desc">
                {running
                  ? 'Khung hình đang được trích xuất trên canvas và gửi tới API backend.'
                  : 'Bấm nút "Phân tích video" hoặc phát video bên dưới để bắt đầu nhận diện.'}
              </p>
            </div>
          )}
        </div>
      </section>

      {/* COMPACT PER-FRAME COUNTS STRIP & HONEST SAMPLING CAPTION */}
      <section className="vws-counts-strip" aria-label="Thống kê khung hình">
        <div className="vws-counts-group">
          <div className="vws-count-pill vws-count-hat" title="Số lượng phát hiện có mũ bảo hộ">
            <HardHat size={16} aria-hidden="true" />
            <span className="vws-count-label">Có mũ:</span>
            <strong className="vws-count-val">{frame ? frame.prediction.counts.hat : 0}</strong>
          </div>

          <div className="vws-count-pill vws-count-person" title="Số lượng phát hiện không đội mũ bảo hộ">
            <UserX size={16} aria-hidden="true" />
            <span className="vws-count-label">Không mũ:</span>
            <strong className="vws-count-val">{frame ? frame.prediction.counts.person : 0}</strong>
          </div>

          <div
            className="vws-count-pill vws-count-uncertain"
            style={{
              background: '#fffbeb',
              border: '1px solid #fde68a',
              color: '#b45309',
            }}
            title="Số lượng phát hiện không xác định"
          >
            <AlertTriangle size={16} aria-hidden="true" />
            <span className="vws-count-label">Không xác định:</span>
            <strong className="vws-count-val">
              {frame ? (frame.prediction.counts.uncertain ?? 0) : 0}
            </strong>
          </div>

          <div className="vws-count-pill vws-count-total" title="Tổng số đối tượng được phát hiện">
            <CheckCircle2 size={16} aria-hidden="true" />
            <span className="vws-count-label">Tổng đối tượng:</span>
            <strong className="vws-count-val">
              {frame
                ? frame.prediction.counts.hat +
                  frame.prediction.counts.person +
                  (frame.prediction.counts.uncertain ?? 0)
                : 0}
            </strong>
          </div>

          <div
            className="vws-verifier-badge"
            title={isVerified ? 'Đã chạy bộ lọc, không bảo đảm mọi dự đoán đúng.' : 'Chưa chạy bộ lọc'}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 5,
              fontSize: 12,
              padding: '4px 8px',
              borderRadius: 4,
              background: isVerified ? '#ecfdf5' : '#fffbeb',
              border: `1px solid ${isVerified ? '#a7f3d0' : '#fde68a'}`,
              color: isVerified ? '#047857' : '#92400e',
              fontWeight: 500,
            }}
          >
            <span
              style={{
                width: 6,
                height: 6,
                borderRadius: '50%',
                backgroundColor: isVerified ? '#059669' : '#d97706',
              }}
              aria-hidden="true"
            />
            <span>{isVerified ? 'Bộ lọc CLIP' : 'Chưa chạy bộ lọc'}</span>
          </div>
        </div>

        {frame && (frame.prediction.counts.uncertain ?? 0) > 0 && (
          <div
            className="vws-uncertain-hint"
            style={{
              fontSize: 12,
              color: '#92400e',
              background: '#fffbeb',
              border: '1px solid #fde68a',
              borderRadius: 4,
              padding: '4px 10px',
              marginTop: 6,
              display: 'flex',
              alignItems: 'center',
              gap: 6,
            }}
          >
            <AlertTriangle size={14} aria-hidden="true" style={{ flexShrink: 0 }} />
            <span>Không xác định: chưa đủ bằng chứng để kết luận có hoặc không có mũ.</span>
          </div>
        )}

        <p className="vws-sampled-caption">
          Kết quả theo từng khung hình được lấy mẫu; không đếm người duy nhất hay đánh giá mọi frame của video. Âm thanh tắt.
        </p>
      </section>

      {/* SMALLER COMPANION INPUT PLAYBACK (Native controls fully usable, <video ref> ALWAYS MOUNTED) */}
      <section className="vws-companion-section" aria-label="Video nguồn phát">
        <div className="vws-companion-card">
          <div className="vws-companion-header">
            <div className="vws-companion-title-group">
              <Video size={16} className="vws-companion-icon" aria-hidden="true" />
              <h2 className="vws-companion-title">Video nguồn phát</h2>
              {file && (
                <span className="vws-companion-filename" title={file.name}>
                  · {file.name}
                </span>
              )}
            </div>
            {url && (
              <span className="vws-companion-hint">Trình phát có sẵn điều khiển tua & tạm dừng</span>
            )}
          </div>

          <div className="vws-companion-player-wrap">
            <video
              ref={video}
              src={url || undefined}
              controls
              muted
              playsInline
              preload="metadata"
              className={`vws-companion-video ${!url ? 'vws-video-unloaded' : ''}`}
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

            {!url && (
              <div className="vws-companion-empty-placeholder">
                <Film size={18} aria-hidden="true" />
                <span>Chưa tải video nguồn. Sử dụng nút "Chọn video" ở thanh điều khiển để tải tệp.</span>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Technical & Sampling Principles Disclosure */}
      <details className="vws-disclosure-container">
        <summary className="vws-disclosure-summary">
          <Info size={14} aria-hidden="true" />
          <span>Cơ chế lấy mẫu và nguyên tắc hoạt động</span>
        </summary>
        <div className="vws-disclosure-content">
          <div className="vws-disclosure-grid">
            <div className="vws-disclosure-item">
              <strong>Tần suất lấy mẫu:</strong>
              <p>
                Khoảng 250 ms mỗi khung hình khi video đang phát. Tự động tạm dừng lấy mẫu khi người dùng tua hoặc video kết thúc.
              </p>
            </div>
            <div className="vws-disclosure-item">
              <strong>Tối ưu hóa độ trễ:</strong>
              <p>
                Khung hình được thu nhỏ tối đa chiều rộng 960px qua canvas HTML5 cục bộ trước khi nén JPEG (chất lượng 0.85) gửi tới backend API.
              </p>
            </div>
            <div className="vws-disclosure-item">
              <strong>Đếm theo khung hình:</strong>
              <p>
                Chỉ số phản ánh số vùng đầu phát hiện tại thời điểm lấy mẫu đó, không duy trì ID theo dõi xuyên suốt toàn bộ video.
              </p>
            </div>
          </div>
        </div>
      </details>
    </div>
  );
};

