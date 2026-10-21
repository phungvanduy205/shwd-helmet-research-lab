import {
  AlertCircle,
  AlertTriangle,
  CheckCircle,
  Download,
  FileCode,
  GitCompare,
  HardDrive,
  Trash2,
  Upload,
} from 'lucide-react';
import React, { useRef, useState } from 'react';
import { ImportedRun, ModelType, ModelVariant, ProposedConfig } from '../types/experiments';
import { downloadSampleSchema, exportConfigToJson } from '../utils/export';
import { clearStoredRuns, deleteStoredRun, saveStoredRuns } from '../utils/storage';
import { validateImportPayload } from '../utils/validation';

interface ExperimentScreenProps {
  importedRuns: ImportedRun[];
  serverRuns?: ImportedRun[];
  onUpdateRuns: (runs: ImportedRun[]) => void;
  onNavigateToComparison: () => void;
  localResults?: React.ReactNode;
}

export const ExperimentScreen: React.FC<ExperimentScreenProps> = ({
  importedRuns,
  serverRuns = [],
  onUpdateRuns,
  onNavigateToComparison,
  localResults,
}) => {
  // Proposed configuration state
  const [model, setModel] = useState<ModelType>('YOLOv8');
  const [variant, setVariant] = useState<ModelVariant>('n');
  const [epochs, setEpochs] = useState<number>(100);
  const [imgsz, setImgsz] = useState<number>(640);
  const [batch, setBatch] = useState<number>(8);
  const [seed, setSeed] = useState<number>(42);
  const [optimizer, setOptimizer] = useState<'SGD' | 'AdamW' | 'auto'>('AdamW');
  const [lr0, setLr0] = useState<number>(0.001);
  const [lrf, setLrf] = useState<number>(0.01);
  const [momentum, setMomentum] = useState<number>(0.937);
  const [weightDecay, setWeightDecay] = useState<number>(0.0005);
  const [warmupEpochs, setWarmupEpochs] = useState<number>(3.0);
  const [boxGain, setBoxGain] = useState<number>(7.5);
  const [clsGain, setClsGain] = useState<number>(0.5);
  const [dflGain, setDflGain] = useState<number>(1.5);
  const [configNotes, setConfigNotes] = useState<string>('Thực nghiệm đánh giá khả năng phát hiện mũ bảo hộ trên tập SHWD.');
  const [configError, setConfigError] = useState('');

  // File import state
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [importStatus, setImportStatus] = useState<{
    type: 'idle' | 'success' | 'error';
    message?: string;
    errors?: string[];
  }>({ type: 'idle' });

  // Confirmation modal for clear all runs
  const [showClearConfirm, setShowClearConfirm] = useState(false);

  // Handle export proposed config
  const handleExportConfig = () => {
    const validInteger = (value: number, minimum = 1) => Number.isSafeInteger(value) && value >= minimum;
    if (!validInteger(epochs) || !validInteger(imgsz) || imgsz % 32 !== 0 || !validInteger(batch) || !validInteger(seed, 0) ||
        !Number.isFinite(lr0) || lr0 <= 0 || !Number.isFinite(lrf) || lrf < 0 || lrf > 1 ||
        !Number.isFinite(momentum) || momentum < 0 || momentum >= 1 ||
        [weightDecay, warmupEpochs, boxGain, clsGain, dflGain].some(value => !Number.isFinite(value) || value < 0)) {
      setConfigError('Kiểm tra tham số: epochs/batch nguyên dương; imgsz chia hết cho 32; seed nguyên không âm; learning rate dương; lrf trong [0,1], momentum trong [0,1), các gain và warmup không âm.');
      return;
    }
    setConfigError('');
    const config: ProposedConfig = {
      model,
      variant,
      epochs,
      imgsz,
      batch,
      seed,
      optimizer,
      lr0,
      lrf,
      momentum,
      weight_decay: weightDecay,
      warmup_epochs: warmupEpochs,
      box: boxGain,
      cls: clsGain,
      dfl: dflGain,
      notes: configNotes,
    };
    exportConfigToJson(config);
  };

  // Handle JSON file upload
  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 5 * 1024 * 1024) {
      setImportStatus({ type: 'error', errors: ['Tệp vượt quá giới hạn 5 MB.'] });
      e.target.value = '';
      return;
    }

    const reader = new FileReader();
    reader.onload = (event) => {
      const content = event.target?.result as string;
      const result = validateImportPayload(content, [...importedRuns, ...serverRuns]);

      if (result.isValid) {
        const updated = [...importedRuns, ...result.runs];
        const saved = saveStoredRuns(updated);
        onUpdateRuns(updated);
        setImportStatus({
          type: 'success',
          message: `Nhập thành công ${result.runs.length} lượt đo.${saved ? ' Đã lưu trên trình duyệt này.' : ' Bộ nhớ trình duyệt không khả dụng; kết quả chỉ giữ trong phiên hiện tại. Hãy giữ tệp nguồn.'}`,
        });
      } else {
        setImportStatus({
          type: 'error',
          errors: result.errors,
        });
      }

      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    };

    reader.onerror = () => {
      setImportStatus({
        type: 'error',
        errors: ['Lỗi khi đọc tệp từ đĩa cục bộ.'],
      });
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    };

    reader.readAsText(file);
  };

  const handleClearRuns = () => {
    if (!clearStoredRuns()) {
      setShowClearConfirm(false);
      setImportStatus({ type: 'error', errors: ['Chưa thể xóa dữ liệu đã lưu. Hãy kiểm tra quyền lưu trữ của trình duyệt.'] });
      return;
    }
    onUpdateRuns([]);
    setShowClearConfirm(false);
    setImportStatus({ type: 'idle' });
  };

  const handleDeleteSingleRun = (id: string) => {
    const updated = deleteStoredRun(id);
    onUpdateRuns(updated);
  };

  return (
    <div className="rs-container">
      {/* 1. Unified Page Header with CTA to Comparison */}
      <header className="rs-header">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14 }}>
          <div>
            <h1 className="rs-title">Thực nghiệm mô hình</h1>
            <p className="rs-subtitle">
              Tiến trình thực nghiệm tại máy, nhập kết quả kiểm định và chuẩn bị tham số huấn luyện.
            </p>
          </div>
          <button className="btn btn-sm" onClick={onNavigateToComparison}>
            <GitCompare size={15} />
            <span>Xem bảng so sánh</span>
          </button>
        </div>
      </header>

      {/* 2. Real local progress & server runs immediately follow header */}
      {localResults}

      {/* 3. Manual Results Import Card */}
      <section className="card" aria-label="Nhập kết quả kiểm định thủ công">
        <div className="card-header">
          <div>
            <div className="card-title">
              <Upload size={18} color="var(--accent-primary)" />
              <span>Nhập kết quả kiểm định JSON</span>
            </div>
            <div className="card-subtitle">
              Nạp tệp kết quả từ phiên huấn luyện độc lập để đối chiếu chỉ số trên hệ thống.
            </div>
          </div>
          <button className="btn btn-sm" onClick={downloadSampleSchema}>
            <Download size={14} />
            <span>Tải mẫu JSON</span>
          </button>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Compact Dropzone */}
          <div
            className="exp-upload-dropzone"
            role="button"
            tabIndex={0}
            aria-label="Chọn tệp kết quả JSON để nạp"
            onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); fileInputRef.current?.click(); } }}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              type="file"
              aria-label="Nhập kết quả JSON"
              ref={fileInputRef}
              accept=".json"
              onChange={handleFileUpload}
              style={{ display: 'none' }}
            />
            <FileCode size={32} color="var(--accent-primary)" style={{ margin: '0 auto 8px' }} />
            <div style={{ fontWeight: 600, fontSize: 14, color: 'var(--text-main)', marginBottom: 2 }}>
              Chọn tệp kết quả JSON
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
              Định dạng schema version 1 · Dung lượng tối đa 5 MB
            </div>
          </div>

          {/* Success Status Banner */}
          {importStatus.type === 'success' && (
            <div className="exp-alert-success" role="status">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <CheckCircle size={18} />
                <span>{importStatus.message}</span>
              </div>
              <button className="btn btn-sm btn-primary" onClick={onNavigateToComparison}>
                Xem bảng so sánh &rarr;
              </button>
            </div>
          )}

          {/* Error Status Banner */}
          {importStatus.type === 'error' && (
            <div className="exp-alert-danger" role="alert">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, marginBottom: 6 }}>
                <AlertCircle size={18} />
                <span>Nạp tệp thất bại. Vui lòng kiểm tra các lỗi sau:</span>
              </div>
              <ul style={{ paddingLeft: 22, margin: 0, display: 'flex', flexDirection: 'column', gap: 4 }}>
                {importStatus.errors?.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Imported Runs Table */}
          <div style={{ marginTop: 4 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <HardDrive size={16} color="var(--text-muted)" />
                <span style={{ fontWeight: 600, fontSize: 13.5 }}>
                  Lượt đo đã nạp trong trình duyệt ({importedRuns.length} lượt)
                </span>
              </div>
              {importedRuns.length > 0 && (
                <button
                  className="btn btn-sm btn-danger"
                  onClick={() => setShowClearConfirm(true)}
                >
                  <Trash2 size={13} />
                  <span>Xóa toàn bộ</span>
                </button>
              )}
            </div>

            {importedRuns.length === 0 ? (
              <div className="exp-empty-table-box">
                Chưa có lượt đo nào được nạp. Chọn tệp JSON sau khi xuất từ phiên huấn luyện để lưu trữ và so sánh.
              </div>
            ) : (
              <div className="data-table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Run ID</th>
                      <th>Mô hình</th>
                      <th>Biến thể</th>
                      <th>Tập</th>
                      <th>imgsz</th>
                      <th>Batch</th>
                      <th>mAP@50</th>
                      <th>Thông lượng</th>
                      <th>Phần cứng</th>
                      <th style={{ textAlign: 'right' }}>Thao tác</th>
                    </tr>
                  </thead>
                  <tbody>
                    {importedRuns.map((r) => (
                      <tr key={r.id}>
                        <td className="mono" style={{ fontWeight: 600 }}>{r.id}</td>
                        <td>
                          <span className={`badge ${r.model === 'YOLOv8' ? 'badge-amber' : 'badge-slate'}`}>
                            {r.model}
                          </span>
                        </td>
                        <td className="mono" style={{ textTransform: 'uppercase' }}>{r.variant}</td>
                        <td>
                          <span className={`badge badge-${r.split}`} style={{ textTransform: 'uppercase' }}>
                            {r.split}
                          </span>
                        </td>
                        <td className="mono">{r.imgsz}</td>
                        <td className="mono">{r.batch}</td>
                        <td className="mono" style={{ fontWeight: 700 }}>
                          {r.metrics.map50 !== null ? (r.metrics.map50 * 100).toFixed(1) + '%' : '—'}
                        </td>
                        <td className="mono">
                          {r.metrics.fps !== null ? `${r.metrics.fps.toFixed(1)} ảnh/s` : '—'}
                        </td>
                        <td style={{ fontSize: 12, color: 'var(--text-muted)' }}>{r.hardware}</td>
                        <td style={{ textAlign: 'right' }}>
                          <button
                            className="btn btn-sm btn-danger"
                            onClick={() => handleDeleteSingleRun(r.id)}
                            title="Xóa lượt đo này"
                            aria-label={`Xóa lượt đo ${r.id}`}
                          >
                            <Trash2 size={13} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {importedRuns.length > 0 && (
              <div style={{ marginTop: 8, fontSize: 12, color: 'var(--text-faint)' }}>
                * Dữ liệu do người dùng nạp được lưu trong localStorage của trình duyệt, phục vụ đối chiếu độc lập.
              </div>
            )}
          </div>
        </div>
      </section>

      {/* 4. Format Reference Disclosure */}
      <details className="rs-collapsible">
        <summary>Quy cách định dạng tệp kết quả (JSON Schema)</summary>
        <div className="rs-collapsible-content">
          <p style={{ fontSize: 13, color: 'var(--text-muted)', lineHeight: 1.6, margin: 0 }}>
            Tệp JSON tải lên cần tuân thủ cấu trúc chuẩn: chứa khóa <code>version: 1</code>, mảng <code>runs</code> gồm
            các đối tượng có định danh duy nhất (<code>id</code>), tên mô hình (<code>YOLOv8</code> hoặc <code>YOLO11</code>),
            biến thể (<code>n, s, m, l, x</code>), tập phân chia (<code>train, val, test</code>), và trường <code>metrics</code> với
            chỉ số trong đoạn [0, 1] hoặc <code>null</code> nếu chưa đo. Tệp được kiểm tra tính hợp lệ trước khi lưu.
          </p>
        </div>
      </details>

      {/* 5. Hyperparameter Config Generator Disclosure */}
      <details className="rs-collapsible">
        <summary>Chuẩn bị cấu hình huấn luyện (Hyperparameter Config)</summary>
        <div className="rs-collapsible-content">
          <div style={{ marginBottom: 14 }}>
            <p style={{ fontSize: 13, color: 'var(--text-muted)', margin: 0 }}>
              Thiết lập siêu tham số và tải về tệp JSON để thực thi phiên huấn luyện trên máy chủ hoặc Google Colab với lệnh Ultralytics.
              Lưu ý: Tải cấu hình không tự động kích hoạt huấn luyện trên trình duyệt.
            </p>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            {/* Model & Variant selectors */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 280px), 1fr))', gap: 16 }}>
              {/* Model select */}
              <div className="form-group">
                <label className="form-label">
                  <span>Mô hình</span>
                </label>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    type="button"
                    className={`btn ${model === 'YOLOv8' ? 'btn-primary' : ''}`}
                    aria-pressed={model === 'YOLOv8'}
                    style={{ flex: 1 }}
                    onClick={() => setModel('YOLOv8')}
                  >
                    YOLOv8
                  </button>
                  <button
                    type="button"
                    className={`btn ${model === 'YOLO11' ? 'btn-primary' : ''}`}
                    aria-pressed={model === 'YOLO11'}
                    style={{ flex: 1 }}
                    onClick={() => setModel('YOLO11')}
                  >
                    YOLO11
                  </button>
                </div>
                <span className="form-hint">Chọn họ kiến trúc Ultralytics</span>
              </div>

              {/* Variant select */}
              <div className="form-group">
                <label className="form-label">
                  <span>Biến thể kích thước</span>
                </label>
                <div className="experiment-variant-options">
                  {(['n', 's', 'm', 'l', 'x'] as const).map((v) => (
                    <button
                      key={v}
                      type="button"
                      className={`btn btn-sm ${variant === v ? 'btn-primary' : ''}`}
                      aria-pressed={variant === v}
                      style={{ textTransform: 'uppercase', fontWeight: 700 }}
                      onClick={() => setVariant(v)}
                    >
                      {v}
                    </button>
                  ))}
                </div>
                <span className="form-hint">
                  {variant === 'n' && 'Nano: Nhẹ nhất, tối ưu nhúng (edge IoT)'}
                  {variant === 's' && 'Small: Cân bằng tốt giữa tốc độ và độ chính xác'}
                  {variant === 'm' && 'Medium: Khảo sát tiêu chuẩn cho máy trạm'}
                  {variant === 'l' && 'Large: Sức biểu diễn cao, cần GPU mạnh'}
                  {variant === 'x' && 'XLarge: Tối đa hóa tham số'}
                </span>
              </div>
            </div>

            {/* Core Hyperparameters Grid */}
            <div className="grid-4" style={{ gap: 14 }}>
              <div className="form-group" style={{ marginBottom: 0 }}>
                <label className="form-label">
                  <span>Epochs</span>
                  <span className="mono">{epochs}</span>
                </label>
                <input
                  type="number"
                  min="1"
                  max="500"
                  aria-label="Số epoch"
                  value={epochs}
                  onChange={(e) => setEpochs(Math.max(1, parseInt(e.target.value) || 1))}
                  className="form-control"
                />
                <span className="form-hint">Số vòng lặp (khuyên dùng 100-200)</span>
              </div>

              <div className="form-group" style={{ marginBottom: 0 }}>
                <label className="form-label">
                  <span>Độ phân giải (imgsz)</span>
                  <span className="mono">{imgsz}px</span>
                </label>
                <select
                  aria-label="Kích thước ảnh"
                  value={imgsz}
                  onChange={(e) => setImgsz(Number(e.target.value))}
                  className="form-control"
                >
                  <option value={320}>320 × 320 px</option>
                  <option value={640}>640 × 640 px (Tiêu chuẩn)</option>
                  <option value={1024}>1024 × 1024 px</option>
                  <option value={1280}>1280 × 1280 px (Vật thể nhỏ)</option>
                </select>
                <span className="form-hint">Resize letterbox giữ tỉ lệ</span>
              </div>

              <div className="form-group" style={{ marginBottom: 0 }}>
                <label className="form-label">
                  <span>Batch Size</span>
                  <span className="mono">{batch}</span>
                </label>
                <select
                  aria-label="Batch size"
                  value={batch}
                  onChange={(e) => setBatch(Number(e.target.value))}
                  className="form-control"
                >
                  <option value={4}>4 (GPU 4GB VRAM)</option>
                  <option value={8}>8 (GPU 6GB VRAM)</option>
                  <option value={16}>16 (Tiêu chuẩn 8-12GB VRAM)</option>
                  <option value={32}>32 (GPU 16-24GB VRAM)</option>
                  <option value={64}>64 (Multi-GPU)</option>
                </select>
                <span className="form-hint">Số mẫu mỗi lượt tính gradient</span>
              </div>

              <div className="form-group" style={{ marginBottom: 0 }}>
                <label className="form-label">
                  <span>Random Seed</span>
                  <span className="mono">{seed}</span>
                </label>
                <input
                  type="number"
                  aria-label="Random seed"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="form-control"
                />
                <span className="form-hint">Cố định hạt giống phân tách</span>
              </div>
            </div>

            {/* Advanced Hyperparameters Collapsible */}
            <details className="rs-collapsible" style={{ marginTop: 4 }}>
              <summary>Tham số nâng cao (Optimizer & Loss Gains)</summary>
              <div className="rs-collapsible-content">
                <div className="grid-3" style={{ gap: 14, marginBottom: 14 }}>
                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label">Optimizer</label>
                    <select
                      aria-label="Optimizer"
                      value={optimizer}
                      onChange={(e) => setOptimizer(e.target.value as any)}
                      className="form-control"
                    >
                      <option value="SGD">SGD (Nesterov Momentum)</option>
                      <option value="AdamW">AdamW (Hội tụ nhanh hơn)</option>
                      <option value="auto">auto (Ultralytics tự chọn)</option>
                    </select>
                    <span className="form-hint">Thuật toán tối ưu hóa</span>
                  </div>

                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label">
                      <span>Tốc độ học ban đầu (lr0)</span>
                      <span className="mono">{lr0}</span>
                    </label>
                    <input
                      type="number"
                      step="0.001"
                      min="0.0001"
                      max="0.1"
                      aria-label="Learning rate"
                      value={lr0}
                      onChange={(e) => setLr0(Number(e.target.value))}
                      className="form-control"
                    />
                    <span className="form-hint">Tốc độ học khởi điểm</span>
                  </div>

                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label">
                      <span>Weight Decay</span>
                      <span className="mono">{weightDecay}</span>
                    </label>
                    <input
                      type="number"
                      step="0.0001"
                      min="0"
                      max="0.01"
                      aria-label="Weight decay"
                      value={weightDecay}
                      onChange={(e) => setWeightDecay(Number(e.target.value))}
                      className="form-control"
                    />
                    <span className="form-hint">L2 regularization</span>
                  </div>
                </div>

                {/* Loss Gains */}
                <div style={{ padding: 14, background: '#ffffff', borderRadius: 8, border: '1px solid var(--border-subtle)', marginBottom: 14 }}>
                  <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 8, color: 'var(--text-main)' }}>
                    Trọng số hàm mất mát (Loss Gains)
                  </div>
                  <div className="grid-3" style={{ gap: 12 }}>
                    <div className="form-group" style={{ marginBottom: 0 }}>
                      <label className="form-label">
                        <span>Box Gain</span>
                        <span className="mono">{boxGain}</span>
                      </label>
                      <input
                        type="number"
                        step="0.5"
                        aria-label="Box loss gain"
                        value={boxGain}
                        onChange={(e) => setBoxGain(Number(e.target.value))}
                        className="form-control"
                      />
                      <span className="form-hint">Trọng số CIoU bounding box</span>
                    </div>

                    <div className="form-group" style={{ marginBottom: 0 }}>
                      <label className="form-label">
                        <span>Cls Gain</span>
                        <span className="mono">{clsGain}</span>
                      </label>
                      <input
                        type="number"
                        step="0.1"
                        aria-label="Class loss gain"
                        value={clsGain}
                        onChange={(e) => setClsGain(Number(e.target.value))}
                        className="form-control"
                      />
                      <span className="form-hint">BCE phân loại hat/person</span>
                    </div>

                    <div className="form-group" style={{ marginBottom: 0 }}>
                      <label className="form-label">
                        <span>DFL Gain</span>
                        <span className="mono">{dflGain}</span>
                      </label>
                      <input
                        type="number"
                        step="0.1"
                        aria-label="DFL gain"
                        value={dflGain}
                        onChange={(e) => setDflGain(Number(e.target.value))}
                        className="form-control"
                      />
                      <span className="form-hint">Distribution Focal Loss</span>
                    </div>
                  </div>
                </div>

                {/* Training Rates */}
                <div className="grid-3" style={{ gap: 14 }}>
                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label">
                      <span>Final LR Factor (lrf)</span>
                      <span className="mono">{lrf}</span>
                    </label>
                    <input
                      type="number"
                      step="0.001"
                      aria-label="Learning rate cuối"
                      value={lrf}
                      onChange={(e) => setLrf(Number(e.target.value))}
                      className="form-control"
                    />
                    <span className="form-hint">Hệ số LR tối thiểu Cosine</span>
                  </div>

                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label">
                      <span>Momentum</span>
                      <span className="mono">{momentum}</span>
                    </label>
                    <input
                      type="number"
                      step="0.01"
                      aria-label="Momentum"
                      value={momentum}
                      onChange={(e) => setMomentum(Number(e.target.value))}
                      className="form-control"
                    />
                    <span className="form-hint">Động lượng gradient</span>
                  </div>

                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label">
                      <span>Warmup Epochs</span>
                      <span className="mono">{warmupEpochs}</span>
                    </label>
                    <input
                      type="number"
                      step="0.5"
                      aria-label="Warmup epochs"
                      value={warmupEpochs}
                      onChange={(e) => setWarmupEpochs(Number(e.target.value))}
                      className="form-control"
                    />
                    <span className="form-hint">Vòng lặp khởi động</span>
                  </div>
                </div>
              </div>
            </details>

            {/* Config Notes */}
            <div className="form-group" style={{ marginBottom: 0 }}>
              <label className="form-label">
                <span>Ghi chú cấu hình thực nghiệm</span>
              </label>
              <input
                type="text"
                aria-label="Ghi chú cấu hình"
                value={configNotes}
                onChange={(e) => setConfigNotes(e.target.value)}
                className="form-control"
                placeholder="Ghi chú mục tiêu hoặc giả thuyết thực nghiệm..."
              />
            </div>

            {/* Export Action */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                borderTop: '1px solid var(--border-subtle)',
                paddingTop: 14,
                flexWrap: 'wrap',
                gap: 12,
              }}
            >
              <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
                Tệp xuất ra:{' '}
                <span className="mono" style={{ fontWeight: 600 }}>
                  proposed_config_{model.toLowerCase()}{variant}_{imgsz}px.json
                </span>
              </div>
              {configError && <p role="alert" style={{ color: 'var(--danger-primary)', maxWidth: 640, margin: 0, fontSize: 13 }}>{configError}</p>}
              <button className="btn btn-primary" onClick={handleExportConfig}>
                <Download size={15} />
                <span>Tải cấu hình JSON</span>
              </button>
            </div>
          </div>
        </div>
      </details>

      {/* Confirmation Modal for Clear All */}
      {showClearConfirm && (
        <div className="modal-backdrop">
          <div className="exp-confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="exp-confirm-title">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, color: 'var(--danger-primary)', marginBottom: 8 }}>
              <AlertTriangle size={22} />
              <h3 id="exp-confirm-title" style={{ fontSize: 17, fontWeight: 700, margin: 0 }}>
                Xác nhận xóa toàn bộ kết quả?
              </h3>
            </div>
            <p style={{ fontSize: 13.5, color: 'var(--text-muted)', lineHeight: 1.5, margin: '0 0 20px 0' }}>
              Hành động này sẽ xóa vĩnh viễn tất cả <strong>{importedRuns.length}</strong> lượt chạy đã nạp trong bộ nhớ trình duyệt. Dữ liệu trên đĩa gốc không bị ảnh hưởng.
            </p>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
              <button className="btn btn-sm" onClick={() => setShowClearConfirm(false)}>
                Hủy bỏ
              </button>
              <button className="btn btn-sm btn-danger" onClick={handleClearRuns}>
                Xác nhận xóa
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
