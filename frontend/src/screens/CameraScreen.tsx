import {
  AlertCircle,
  AlertTriangle,
  CameraOff,
  Clock,
  Cpu,
  Download,
  Eye,
  FlipHorizontal,
  Play,
  RefreshCw,
  RotateCcw,
  Square,
  Upload,
  X,
} from 'lucide-react';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
/* ==========================================================================
   Type Definitions (matching backend API contract)
   ========================================================================== */

export type DetectionModel = 'yolov8' | 'yolo11';

export interface ModelHealthInfo {
  ready: boolean;
  detail: string;
  device?: string;
}

export interface HealthVerificationInfo {
  method: 'clip' | 'none';
  ready: boolean;
  required?: boolean;
  error?: string;
}

export interface HealthResponse {
  models: {
    yolov8: ModelHealthInfo;
    yolo11: ModelHealthInfo;
  };
  verification?: HealthVerificationInfo;
}

export interface DetectionVerification {
  status: 'verified' | 'rejected';
  method: 'clip' | 'supervised_head' | 'none';
  margin?: number | null;
  positiveCosine?: number | null;
  negativeCosine?: number | null;
  threshold?: number;
  reason?: string;
}

export interface DetectionBox {
  classId: 0 | 1;
  label: string;
  confidence: number;
  box: [number, number, number, number]; // [x1, y1, x2, y2] in pixels
  rawClassId?: number;
  verification?: DetectionVerification;
}

export interface PredictVerificationInfo {
  method: 'clip' | 'supervised_head' | 'none';
  ready: boolean;
  threshold?: number;
  minSide?: number;
  sourceRevision?: string;
  weightsSha256?: string;
}

export interface PredictResponse {
  width: number;
  height: number;
  latencyMs: number;
  detections: DetectionBox[];
  counts: {
    hat: number;
    person: number;
  };
  rawDetections?: DetectionBox[];
  verification?: PredictVerificationInfo;
  pipeline?: 'baseline' | 'camera_fast' | 'robust';
  robustParameters?: {
    confidence?: number;
    proposalConfidence?: number;
    semanticThreshold?: number;
    minCandidateSide?: number;
    maxAdded?: number;
    preferCandidateGeometry?: boolean;
    requireConfirmation?: boolean;
  };
  cameraParameters?: {
    scanScope?: string;
    inputCoverage?: string;
    imgsz?: number;
    singlePass?: boolean;
    halfPrecision?: boolean;
    fp16OptIn?: boolean;
    geometryFilteredCount?: number;
    personHeadFilteredCount?: number;
  };
}

interface ImageDimensions {
  width: number;
  height: number;
}

/* ==========================================================================
   Utility Helpers
   ========================================================================== */

// Keep the complete camera frame. This is a resize cap for transport only;
// it never crops the source image or limits inference to a viewport region.
const MAX_FRAME_WIDTH = 640;
// Target up to 30 inference starts per second when backend latency allows it.
// The single in-flight guard still prevents request pile-ups on slower hardware.
const CAMERA_MIN_INTERVAL_MS = 33;
const MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB
const MAX_UPLOAD_MEGAPIXELS = 16; // 16 MP, covers common 4K camera frames

export const CONFIDENCE_STORAGE_KEY = 'safety_detection_confidence_v2';
// Balanced default (0.35) avoids low-confidence background false positives while
// keeping user-controlled confidence adjustment available in the workspace bar.
export const DEFAULT_CONFIDENCE = 0.35;
export const MIN_CONFIDENCE = 0.05;
export const MAX_CONFIDENCE = 0.95;

export const clampConfidence = (val: number): number => {
  if (!Number.isFinite(val)) return DEFAULT_CONFIDENCE;
  const clamped = Math.min(MAX_CONFIDENCE, Math.max(MIN_CONFIDENCE, val));
  return Math.round(clamped * 100) / 100;
};

export const getStoredConfidence = (): number => {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      const stored = window.localStorage.getItem(CONFIDENCE_STORAGE_KEY);
      if (stored !== null) {
        const parsed = parseFloat(stored);
        if (Number.isFinite(parsed) && parsed >= MIN_CONFIDENCE && parsed <= MAX_CONFIDENCE) {
          return Math.round(parsed * 100) / 100;
        }
      }
    }
  } catch {
    // LocalStorage blocked / unavailable
  }
  return DEFAULT_CONFIDENCE;
};

export const saveStoredConfidence = (val: number): void => {
  try {
    if (typeof window !== 'undefined' && window.localStorage && Number.isFinite(val)) {
      const clamped = clampConfidence(val);
      window.localStorage.setItem(CONFIDENCE_STORAGE_KEY, clamped.toFixed(2));
    }
  } catch {
    // LocalStorage write error (private browsing / quota)
  }
};

const formatLatencyVi = (ms: number | null): string => {
  if (ms === null) return '';
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(1).replace('.', ',')} s`;
  }
  return `${Math.round(ms)} ms`;
};

const getImageDimensions = (file: File): Promise<ImageDimensions> => {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve({ width: img.naturalWidth, height: img.naturalHeight });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(
        new Error(
          'Không thể giải mã tệp ảnh. Định dạng có thể bị hỏng hoặc không được hỗ trợ.'
        )
      );
    };
    img.src = url;
  });
};

const canvasToJpegBlob = (
  canvas: HTMLCanvasElement,
  quality = 0.85,
  timeoutMs = 2500
): Promise<Blob | null> => {
  return new Promise((resolve) => {
    let settled = false;
    const timer = window.setTimeout(() => {
      if (!settled) {
        settled = true;
        resolve(null);
      }
    }, timeoutMs);

    try {
      canvas.toBlob(
        (blob) => {
          if (!settled) {
            settled = true;
            window.clearTimeout(timer);
            resolve(blob);
          }
        },
        'image/jpeg',
        quality
      );
    } catch {
      if (!settled) {
        settled = true;
        window.clearTimeout(timer);
        resolve(null);
      }
    }
  });
};

export const decodeFrame = (url: string, timeoutMs = 2000): Promise<void> => {
  return new Promise<void>((resolve, reject) => {
    const img = new Image();
    let settled = false;

    const timer = window.setTimeout(() => {
      if (!settled) {
        settled = true;
        cleanup();
        reject(new Error('Khung hình giải mã quá thời gian (timeout).'));
      }
    }, timeoutMs);

    const cleanup = () => {
      window.clearTimeout(timer);
      img.onload = null;
      img.onerror = null;
    };

    const settleResolve = () => {
      if (!settled) {
        settled = true;
        cleanup();
        resolve();
      }
    };

    const settleReject = (err: Error) => {
      if (!settled) {
        settled = true;
        cleanup();
        reject(err);
      }
    };

    img.onload = () => {
      if (settled) return;
      if (typeof img.decode === 'function') {
        img.decode().then(
          () => settleResolve(),
          () => settleResolve() // Onload already succeeded; decode reject is non-fatal fallback
        );
      } else {
        settleResolve();
      }
    };

    img.onerror = () => {
      settleReject(new Error('Không thể tải khung hình để giải mã.'));
    };

    img.src = url;
  });
};

/* ==========================================================================
   Main CameraScreen Component
   ========================================================================== */

export interface CameraScreenProps {
  sourceMode?: 'camera' | 'image';
  onSourceChange?: (mode: 'camera' | 'image' | 'video') => void;
}

export const CameraScreen: React.FC<CameraScreenProps> = ({
  sourceMode,
  onSourceChange,
}) => {
  // Mode selection: Webcam stream vs Static image upload
  const [activeMode, setActiveMode] = useState<'webcam' | 'upload'>(
    sourceMode === 'image' ? 'upload' : 'webcam'
  );

  // Model & Inference hyper-parameters
  const [selectedModel] = useState<DetectionModel>('yolov8');
  // Standard automatic confidence threshold (matches backend default 0.35).
  const [confidence] = useState<number>(DEFAULT_CONFIDENCE);

  // Visualization options
  const [showLabels, setShowLabels] = useState<boolean>(true);
  const [showScores, setShowScores] = useState<boolean>(true);
  const [filterClass, setFilterClass] = useState<'all' | 'hat' | 'person'>('all');

  // Backend Health check state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isCheckingHealth, setIsCheckingHealth] = useState<boolean>(false);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [, setLastHealthCheck] = useState<Date | null>(null);

  // Webcam stream state
  const [isCameraActive, setIsCameraActive] = useState<boolean>(false);
  const [isStartingCamera, setIsStartingCamera] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [videoResolution, setVideoResolution] = useState<ImageDimensions | null>(null);
  const [isInferringWebcam, setIsInferringWebcam] = useState<boolean>(false);

  // Webcam presentation & orientation state
  // Keep the camera's natural orientation by default; users can opt into selfie mirroring.
  const [isMirrored, setIsMirrored] = useState<boolean>(false);
  const [webcamLatencyMs, setWebcamLatencyMs] = useState<number | null>(null);
  const [webcamBackendLatencyMs, setWebcamBackendLatencyMs] = useState<number | null>(null);
  const [, setWebcamTransportLatencyMs] = useState<number | null>(null);

  const [secondaryPrediction, setSecondaryPrediction] = useState<PredictResponse | null>(null);
  const [modelViewMode] = useState<'both' | DetectionModel>('both');
  const modelViewModeRef = useRef<'both' | DetectionModel>('both');
  const [secondaryUploadPrediction, setSecondaryUploadPrediction] = useState<PredictResponse | null>(null);
  const secondaryResultVideoRef = useRef<HTMLVideoElement | null>(null);
  const [latestFrameUrl, setLatestFrameUrl] = useState<string | null>(null);
  const [latestPrediction, setLatestPrediction] = useState<PredictResponse | null>(null);
  const [diagnosticMeta, setDiagnosticMeta] = useState<{
    model: DetectionModel;
    confidence: number;
  } | null>(null);
  const [webcamInferenceError, setWebcamInferenceError] = useState<string | null>(null);
  const [, setLastInferenceTime] = useState<Date | null>(null);

  // Static Image upload state
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploadedImageUrl, setUploadedImageUrl] = useState<string | null>(null);
  const [uploadDimensions, setUploadDimensions] = useState<ImageDimensions | null>(null);
  const [uploadPrediction, setUploadPrediction] = useState<PredictResponse | null>(null);
  const [isUploadInferring, setIsUploadInferring] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);

  // DOM Refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Concurrency & Lifetime Guards Refs
  const isMountedRef = useRef<boolean>(true);
  const cameraStreamRef = useRef<MediaStream | null>(null);
  const resultVideoRef = useRef<HTMLVideoElement | null>(null);
  const cameraSessionRef = useRef<number>(0);
  const webcamInferenceSessionRef = useRef<number>(0);
  const webcamConfigSessionRef = useRef<number>(0);
  const latestCommittedInferSessionRef = useRef<number>(0);
  const loopTimerRef = useRef<number | null>(null);
  const webcamAbortRef = useRef<AbortController | null>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const healthAbortRef = useRef<AbortController | null>(null);
  const uploadSessionRef = useRef(0);
  const fileSessionRef = useRef(0);
  const lastUploadInferKeyRef = useRef<string>('');
  const isInferringRef = useRef<boolean>(false);
  const isCameraActiveRef = useRef<boolean>(false);
  const activeModeRef = useRef<'webcam' | 'upload'>(activeMode);

  // Keep latest hyper-parameters in refs for recursive inference loop
  const selectedModelRef = useRef<DetectionModel>(selectedModel);
  const confidenceRef = useRef<number>(confidence);
  const latestFrameUrlRef = useRef<string | null>(null);
  const uploadedImageUrlRef = useRef<string | null>(null);
  const latestPredictionRef = useRef<PredictResponse | null>(null);
  const emptyHoldCountRef = useRef<number>(0);
  const emptyHoldStartRef = useRef<number | null>(null);

  const setLatestPredictionSafely = useCallback((pred: PredictResponse | null) => {
    latestPredictionRef.current = pred;
    setLatestPrediction(pred);
  }, []);

  useEffect(() => {
    activeModeRef.current = activeMode;
  }, [activeMode]);

  useEffect(() => {
    selectedModelRef.current = selectedModel;
  }, [selectedModel]);

  useEffect(() => {
    modelViewModeRef.current = modelViewMode;
  }, [modelViewMode]);

  useEffect(() => {
    confidenceRef.current = confidence;
  }, [confidence]);

  useEffect(() => {
    isCameraActiveRef.current = isCameraActive;
  }, [isCameraActive]);

  // The result video is mounted only after the first prediction. Reattach the
  // already-open stream when that viewport appears so it never falls back to
  // swapping preview JPEGs on every inference response.
  useEffect(() => {
    const resultVideo = resultVideoRef.current;
    const secondaryVideo = secondaryResultVideoRef.current;
    const stream = cameraStreamRef.current;
    if (!stream || !isCameraActive) return;
    if (resultVideo && resultVideo.srcObject !== stream) {
      resultVideo.srcObject = stream;
      resultVideo.play().catch(() => undefined);
    }
    if (secondaryVideo && secondaryVideo.srcObject !== stream) {
      secondaryVideo.srcObject = stream;
      secondaryVideo.play().catch(() => undefined);
    }
  }, [isCameraActive, latestPrediction, secondaryPrediction]);

  /* ------------------------------------------------------------------------
     Safe Object URL Updaters
     ------------------------------------------------------------------------ */
  const setWebcamFrameUrlSafely = useCallback((url: string | null) => {
    if (latestFrameUrlRef.current && latestFrameUrlRef.current !== url) {
      URL.revokeObjectURL(latestFrameUrlRef.current);
    }
    latestFrameUrlRef.current = url;
    setLatestFrameUrl(url);
  }, []);

  const setUploadedImageUrlSafely = useCallback((url: string | null) => {
    if (uploadedImageUrlRef.current && uploadedImageUrlRef.current !== url) {
      URL.revokeObjectURL(uploadedImageUrlRef.current);
    }
    uploadedImageUrlRef.current = url;
    setUploadedImageUrl(url);
  }, []);

  /* ------------------------------------------------------------------------
     Health Check Logic (GET /api/health)
     ------------------------------------------------------------------------ */
  const fetchHealthStatus = useCallback(async (isManual = false) => {
    if (healthAbortRef.current) return;
    const controller = new AbortController();
    healthAbortRef.current = controller;
    const timeout = window.setTimeout(() => controller.abort(), 8000);
    if (isManual) {
      setIsCheckingHealth(true);
    }
    try {
      const res = await fetch('/api/health', { signal: controller.signal });
      if (!isMountedRef.current || healthAbortRef.current !== controller) return;

      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        setHealthError(
          errorData.detail || `Máy chủ phản hồi mã lỗi HTTP ${res.status}`
        );
        setHealth(null);
        return;
      }
      const data: HealthResponse = await res.json();
      if (!isMountedRef.current || healthAbortRef.current !== controller) return;

      setHealth(data);
      setHealthError(null);
    } catch (err: unknown) {
      if (!isMountedRef.current || healthAbortRef.current !== controller) return;
      const error = err as Error;
      setHealthError(
        `Không thể kết nối đến máy chủ phụ trợ (/api/health): ${
          error.message || 'Lỗi mạng'
        }`
      );
      setHealth(null);
    } finally {
      window.clearTimeout(timeout);
      const ownsHealthRequest = healthAbortRef.current === controller;
      if (ownsHealthRequest) healthAbortRef.current = null;
      if (isMountedRef.current && ownsHealthRequest) {
        if (isManual) {
          setIsCheckingHealth(false);
        }
        setLastHealthCheck(new Date());
      }
    }
  }, []);

  // Periodic polling every 5000ms (silent background polling)
  useEffect(() => {
    fetchHealthStatus(true);
    const timer = window.setInterval(() => {
      fetchHealthStatus(false);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [fetchHealthStatus]);

  // Model readiness flags
  const selectedModelHealth = useMemo<ModelHealthInfo | null>(() => {
    if (!health?.models) return null;
    return health.models[selectedModel] || null;
  }, [health, selectedModel]);

  const isModelReady = Boolean(selectedModelHealth?.ready);
  const isModelReadyRef = useRef<boolean>(isModelReady);
  useEffect(() => {
    isModelReadyRef.current = isModelReady;
  }, [isModelReady]);

  /* ------------------------------------------------------------------------
     Webcam Lifecycle: Start, Stop, Unmount
     ------------------------------------------------------------------------ */
  const stopCamera = useCallback(() => {
    // Synchronously mark camera inactive to prevent in-flight frames or scheduling races
    isCameraActiveRef.current = false;

    // Invalidate current camera session to reject in-flight resolutions
    cameraSessionRef.current += 1;
    webcamInferenceSessionRef.current += 1;
    webcamConfigSessionRef.current += 1;
    latestCommittedInferSessionRef.current = 0;

    // Clear recursive inference timer
    if (loopTimerRef.current !== null) {
      window.clearTimeout(loopTimerRef.current);
      loopTimerRef.current = null;
    }

    // Abort pending webcam fetch
    if (webcamAbortRef.current) {
      webcamAbortRef.current.abort();
      webcamAbortRef.current = null;
    }

    // Stop all media tracks immediately
    if (cameraStreamRef.current) {
      cameraStreamRef.current.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // ignore already stopped tracks
        }
      });
      cameraStreamRef.current = null;
    }

    // Clear pending metadata listeners & detach from video element
    if (videoRef.current) {
      videoRef.current.onloadedmetadata = null;
      videoRef.current.srcObject = null;
    }
    if (resultVideoRef.current) {
      resultVideoRef.current.srcObject = null;
    }
    if (secondaryResultVideoRef.current) {
      secondaryResultVideoRef.current.srcObject = null;
    }
    setSecondaryPrediction(null);

    isInferringRef.current = false;
    emptyHoldCountRef.current = 0;
    emptyHoldStartRef.current = null;
    setIsStartingCamera(false);
    setIsCameraActive(false);
    setIsInferringWebcam(false);
    setVideoResolution(null);
    setWebcamLatencyMs(null);
    setWebcamBackendLatencyMs(null);
    setWebcamTransportLatencyMs(null);
    // Do not leave a stale analyzed frame visible after the camera is stopped.
    setWebcamFrameUrlSafely(null);
    setLatestPredictionSafely(null);
    setWebcamInferenceError(null);
    setLastInferenceTime(null);
  }, [setLatestPredictionSafely, setWebcamFrameUrlSafely]);

  const startCamera = useCallback(async () => {
    // Stop any existing stream first
    stopCamera();
    emptyHoldCountRef.current = 0;
    emptyHoldStartRef.current = null;
    setCameraError(null);
    setIsStartingCamera(true);
    setWebcamLatencyMs(null);
    setWebcamBackendLatencyMs(null);
    setWebcamTransportLatencyMs(null);

    // Guard: Insecure context check
    if (typeof window !== 'undefined' && !window.isSecureContext) {
      setCameraError(
        'Trình duyệt yêu cầu ngữ cảnh bảo mật (HTTPS hoặc localhost) để cho phép truy cập camera.'
      );
      setIsStartingCamera(false);
      return;
    }

    // Guard: getUserMedia API support
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError(
        'Trình duyệt của bạn không hỗ trợ API navigator.mediaDevices.getUserMedia.'
      );
      setIsStartingCamera(false);
      return;
    }

    // Capture token for this session
    const currentSession = ++cameraSessionRef.current;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30, max: 30 },
          facingMode: 'user',
        },
        audio: false, // Explicit: No audio requested
      });

      // Guard: Late resolution check. If user clicked Stop or navigated away, kill tracks immediately!
      if (!isMountedRef.current || cameraSessionRef.current !== currentSession) {
        stream.getTracks().forEach((t) => {
          try {
            t.stop();
          } catch {
            // ignore
          }
        });
        return;
      }

      cameraStreamRef.current = stream;

      if (resultVideoRef.current) {
        resultVideoRef.current.srcObject = stream;
        resultVideoRef.current.play().catch(() => undefined);
      }

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          if (!isMountedRef.current || cameraSessionRef.current !== currentSession) return;
          if (videoRef.current) {
            setVideoResolution({
              width: videoRef.current.videoWidth,
              height: videoRef.current.videoHeight,
            });
            videoRef.current
              .play()
              .catch((e) => console.warn('Video autoplay notice:', e));
          }
        };
      }

      // Synchronously close timing gap before React re-render
      isCameraActiveRef.current = true;
      setIsCameraActive(true);
    } catch (err: unknown) {
      if (!isMountedRef.current || cameraSessionRef.current !== currentSession) return;

      const error = err as Error;
      if (
        error.name === 'NotAllowedError' ||
        error.name === 'PermissionDeniedError'
      ) {
        setCameraError(
          'Quyền truy cập camera đã bị từ chối. Vui lòng cho phép quyền sử dụng máy ảnh trong thanh địa chỉ trình duyệt để kích hoạt.'
        );
      } else if (
        error.name === 'NotFoundError' ||
        error.name === 'DevicesNotFoundError'
      ) {
        setCameraError(
          'Không tìm thấy thiết bị camera hoặc webcam nào được kết nối với máy tính.'
        );
      } else if (
        error.name === 'NotReadableError' ||
        error.name === 'TrackStartError'
      ) {
        setCameraError(
          'Camera đang bị ứng dụng khác (Zoom, Microsoft Teams, Google Meet, v.v.) chiếm dụng hoặc phần cứng đang bận.'
        );
      } else if (error.name === 'OverconstrainedError') {
        setCameraError(
          'Thiết bị camera không đáp ứng được độ phân giải yêu cầu.'
        );
      } else {
        setCameraError(
          `Không thể kết nối máy ảnh: ${error.message || 'Lỗi không xác định'}`
        );
      }
      isCameraActiveRef.current = false;
      setIsCameraActive(false);
    } finally {
      if (isMountedRef.current && cameraSessionRef.current === currentSession) {
        setIsStartingCamera(false);
      }
    }
  }, [stopCamera]);

  /* ------------------------------------------------------------------------
     Webcam Inference Loop: Adaptive cadence (33ms start-to-start minimum)
     - Preserves MAX_FRAME_WIDTH=960 and JPEG quality 0.85 for small head detection.
     - alpha: false context and canvas size caching avoid reallocation overhead.
     - Single in-flight request guard: next frame captured only after previous finishes.
     - Bounded 500ms backoff on 429/503 or network failure.
     - Displays end-to-end capture-to-result latency without fabricating metrics.
     ------------------------------------------------------------------------ */
  const scheduleNextWebcamInference = useCallback(
    (delayMs: number = 100) => {
      if (loopTimerRef.current !== null) {
        window.clearTimeout(loopTimerRef.current);
        loopTimerRef.current = null;
      }

      if (
        activeModeRef.current !== 'webcam' ||
        !isCameraActiveRef.current ||
        !isModelReadyRef.current
      ) {
        setIsInferringWebcam(false);
        return;
      }

      loopTimerRef.current = window.setTimeout(() => {
        runWebcamInferenceFrame();
      }, delayMs);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );

  const runWebcamInferenceFrame = useCallback(async () => {
    // Guards: Concurrency, active camera, model readiness
    if (
      activeModeRef.current !== 'webcam' ||
      isInferringRef.current ||
      !isCameraActiveRef.current ||
      !isModelReadyRef.current
    ) {
      return;
    }

    const video = videoRef.current;
    if (
      !video ||
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      video.videoWidth === 0 ||
      video.videoHeight === 0
    ) {
      // Video frame not ready in buffer yet, reschedule shortly
      scheduleNextWebcamInference(CAMERA_MIN_INTERVAL_MS);
      return;
    }

    const currentCamSession = cameraSessionRef.current;
    const currentConfigSession = webcamConfigSessionRef.current;
    const currentInferSession = ++webcamInferenceSessionRef.current;
    isInferringRef.current = true;
    setIsInferringWebcam(true);

    // Track cycle start time for adaptive cadence & capture-to-result latency
    const cycleStartTime = performance.now();
    let isSuccess = false;
    let frameUrl: string | null = null;

    try {
      // 1. Calculate downscaled canvas dimensions (Max 960px width while preserving aspect ratio)
      const srcW = video.videoWidth;
      const srcH = video.videoHeight;
      let targetW = srcW;
      let targetH = srcH;

      if (targetW > MAX_FRAME_WIDTH) {
        const scale = MAX_FRAME_WIDTH / targetW;
        targetW = MAX_FRAME_WIDTH;
        targetH = Math.round(srcH * scale);
      }

      if (targetW <= 0 || targetH <= 0) {
        return;
      }

      // Reuse canvas dimensions when unchanged to avoid GPU buffer reallocation
      let canvas = canvasRef.current;
      if (!canvas) {
        canvas = document.createElement('canvas');
        canvasRef.current = canvas;
      }
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      // Context without alpha channel enables faster drawImage & JPEG pipeline
      const ctx = canvas.getContext('2d', { alpha: false });
      if (!ctx) {
        throw new Error('Không thể khởi tạo Canvas 2D context.');
      }
      ctx.drawImage(video, 0, 0, targetW, targetH);

      // 2. Capture JPEG blob from canvas (640px fast path)
      const blob: Blob | null = await canvasToJpegBlob(canvas, 0.8, 2500);

      if (!blob) {
        throw new Error('Không tạo được hình ảnh Blob từ khung hình canvas.');
      }

      // Check session validity after async blob creation
      if (
        !isMountedRef.current ||
        cameraSessionRef.current !== currentCamSession ||
        webcamConfigSessionRef.current !== currentConfigSession ||
        activeModeRef.current !== 'webcam'
      ) {
        return;
      }

      // 3. Keep local preview frame URL for matching frozen visual presentation (UNMIRRORED raw camera)
      frameUrl = URL.createObjectURL(blob);

      // Start predecoding preview blob concurrently in background without blocking the loop cadence.
      // Silently catch here so an aborted/revoked frame never triggers an unhandled promise rejection.
      const decodePromise = decodeFrame(frameUrl, 2000).catch((decodeErr: unknown) => decodeErr);

      // 4. Send inference request to backend using camera_fast full-frame pass (native imgsz=640)
      const currentModel = selectedModelRef.current;
      const currentConf = confidenceRef.current;

      const formData = new FormData();
      formData.append('file', blob, 'webcam_frame.jpg');

      const controller = new AbortController();
      webcamAbortRef.current = controller;

      const queryParams = new URLSearchParams({
        model: currentModel,
        confidence: currentConf.toString(),
        pipeline: 'camera_fast',
      });

      const response = await fetch(`/api/predict?${queryParams.toString()}`, {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });

      // Session guard after network request
      if (
        !isMountedRef.current ||
        cameraSessionRef.current !== currentCamSession ||
        webcamConfigSessionRef.current !== currentConfigSession ||
        activeModeRef.current !== 'webcam'
      ) {
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        return;
      }

      // Handle 429: Single-lock model busy; retry next frame gracefully with bounded backoff
      if (response.status === 429) {
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        return;
      }

      if (response.status === 503) {
        // Model weights not ready
        const errJson = await response.json().catch(() => ({}));
        setWebcamInferenceError(
          errJson.detail ||
            'Trọng số mô hình chưa sẵn sàng (HTTP 503). Cần cung cấp tệp best.pt.'
        );
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        return;
      }

      if (!response.ok) {
        const errJson = await response.json().catch(() => ({}));
        setWebcamInferenceError(
          errJson.detail ||
            `Lỗi suy luận từ máy chủ (HTTP ${response.status}).`
        );
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        return;
      }

      const predictionData: PredictResponse = await response.json();

      // Session guard after receiving prediction data
      if (
        !isMountedRef.current ||
        cameraSessionRef.current !== currentCamSession ||
        webcamConfigSessionRef.current !== currentConfigSession ||
        activeModeRef.current !== 'webcam'
      ) {
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        return;
      }

      // Calculate measured latencies: end-to-end vs backend vs transport/decode
      const totalMeasuredLatency = Math.round(performance.now() - cycleStartTime);
      const backendLatency = Math.round(predictionData.latencyMs);
      const transportLatency = Math.max(0, totalMeasuredLatency - backendLatency);

      // Hand off ownership of frameUrl to background resolution handler.
      // The live loop does NOT block on decoding the preview blob; the preview
      // commits atomically with its matching prediction as soon as decoding completes.
      const capturedUrl = frameUrl;
      frameUrl = null;

      void decodePromise.then((errOrVoid) => {
        if (errOrVoid instanceof Error) {
          URL.revokeObjectURL(capturedUrl);
          return;
        }

        // Recheck all stale session guards:
        if (
          !isMountedRef.current ||
          cameraSessionRef.current !== currentCamSession ||
          webcamConfigSessionRef.current !== currentConfigSession ||
          activeModeRef.current !== 'webcam' ||
          currentInferSession < latestCommittedInferSessionRef.current
        ) {
          URL.revokeObjectURL(capturedUrl);
          return;
        }

        // Bounded temporal hold for empty camera results:
        // If the new frame has 0 visible detections, but the previous committed frame
        // had visible detections, hold the previous result for up to 2 frames or 250ms
        // so a single missed frame does not make bounding boxes blink.
        const prevVisibleCount =
          latestPredictionRef.current?.detections?.filter(
            (d) => d.confidence >= currentConf
          ).length ?? 0;

        const newVisibleCount =
          predictionData.detections?.filter(
            (d) => d.confidence >= currentConf
          ).length ?? 0;

        if (prevVisibleCount > 0 && newVisibleCount === 0) {
          const now = performance.now();
          if (emptyHoldStartRef.current === null) {
            emptyHoldStartRef.current = now;
          }
          emptyHoldCountRef.current += 1;
          const elapsedHoldMs = now - emptyHoldStartRef.current;

          if (emptyHoldCountRef.current <= 2 && elapsedHoldMs <= 250) {
            // Short bounded hold: preserve existing good prediction; drop empty frame preview
            URL.revokeObjectURL(capturedUrl);
            return;
          }
        }

        // Reset temporal hold whenever a frame with detections is received or hold has expired
        emptyHoldCountRef.current = 0;
        emptyHoldStartRef.current = null;

        latestCommittedInferSessionRef.current = currentInferSession;
        setWebcamLatencyMs(totalMeasuredLatency);
        setWebcamBackendLatencyMs(backendLatency);
        setWebcamTransportLatencyMs(transportLatency);

        // Update matching frame, prediction, and diagnostic metadata together
        setWebcamFrameUrlSafely(capturedUrl);
        setLatestPredictionSafely(predictionData);
        setDiagnosticMeta({
          model: currentModel,
          confidence: currentConf,
        });
        setWebcamInferenceError(null);
        setLastInferenceTime(new Date());
      });

      // When comparing both models, run YOLO11 sequentially on the exact same frame
      if (
        modelViewModeRef.current === 'both' &&
        isMountedRef.current &&
        cameraSessionRef.current === currentCamSession &&
        webcamConfigSessionRef.current === currentConfigSession &&
        activeModeRef.current === 'webcam'
      ) {
        try {
          const v11Form = new FormData();
          v11Form.append('file', blob, 'webcam_frame.jpg');
          const v11Params = new URLSearchParams({
            model: 'yolo11',
            confidence: currentConf.toString(),
            pipeline: 'camera_fast',
          });
          const v11Controller = new AbortController();
          webcamAbortRef.current = v11Controller;
          const v11Res = await fetch(`/api/predict?${v11Params.toString()}`, {
            method: 'POST',
            body: v11Form,
            signal: v11Controller.signal,
          });
          if (
            v11Res.ok &&
            isMountedRef.current &&
            cameraSessionRef.current === currentCamSession &&
            webcamConfigSessionRef.current === currentConfigSession &&
            activeModeRef.current === 'webcam'
          ) {
            const v11Data: PredictResponse = await v11Res.json();
            if (isMountedRef.current && webcamConfigSessionRef.current === currentConfigSession) {
              setSecondaryPrediction(v11Data);
            }
          }
        } catch {
          // Secondary comparison failure shouldn't break primary camera loop
        }
      }

      isSuccess = true;
    } catch (err: unknown) {
      if (frameUrl) {
        URL.revokeObjectURL(frameUrl);
        frameUrl = null;
      }

      if (
        !isMountedRef.current ||
        cameraSessionRef.current !== currentCamSession ||
        webcamConfigSessionRef.current !== currentConfigSession
      ) {
        return;
      }

      const error = err as Error;
      if (error.name !== 'AbortError') {
        setWebcamInferenceError(
          `Lỗi xử lý khung hình: ${error.message || 'Lỗi mạng'}`
        );
      }
    } finally {
      if (
        cameraSessionRef.current === currentCamSession &&
        webcamConfigSessionRef.current === currentConfigSession
      ) {
        isInferringRef.current = false;
        if (isMountedRef.current) setIsInferringWebcam(false);
        webcamAbortRef.current = null;
      }

      // Adaptive cadence: 33ms start-to-start minimum, 0ms idle if slow, bounded 500ms backoff on failure or 429/503
      if (
        isMountedRef.current &&
        cameraSessionRef.current === currentCamSession &&
        webcamConfigSessionRef.current === currentConfigSession &&
        activeModeRef.current === 'webcam' &&
        isCameraActiveRef.current &&
        isModelReadyRef.current
      ) {
        const elapsed = performance.now() - cycleStartTime;
        const nextDelay = isSuccess
          ? Math.max(0, CAMERA_MIN_INTERVAL_MS - Math.round(elapsed))
          : 500;
        scheduleNextWebcamInference(nextDelay);
      }
    }
  }, [scheduleNextWebcamInference, setWebcamFrameUrlSafely]);

  // Trigger or halt loop whenever camera active state, model readiness or active mode changes
  useEffect(() => {
    if (activeMode === 'webcam' && isCameraActive && isModelReady) {
      scheduleNextWebcamInference(100);
    } else {
      if (loopTimerRef.current !== null) {
        window.clearTimeout(loopTimerRef.current);
        loopTimerRef.current = null;
      }
      if (webcamAbortRef.current) {
        webcamAbortRef.current.abort();
        webcamAbortRef.current = null;
      }
      isInferringRef.current = false;
      setIsInferringWebcam(false);
    }
  }, [activeMode, isCameraActive, isModelReady, scheduleNextWebcamInference]);

  /* ------------------------------------------------------------------------
     Mode Switching & Model Selection Handlers (Guards Against Stale Results)
     ------------------------------------------------------------------------ */
  const handleModeSwitch = useCallback(
    (mode: 'webcam' | 'upload') => {
      uploadSessionRef.current += 1;
      fileSessionRef.current += 1;
      setActiveMode(mode);
      activeModeRef.current = mode;
      if (mode === 'upload') {
        stopCamera();
        if (uploadedFile && !uploadPrediction && !uploadError) {
          lastUploadInferKeyRef.current = '';
        }
      } else {
        if (uploadAbortRef.current) {
          uploadAbortRef.current.abort();
          uploadAbortRef.current = null;
        }
        setIsUploadInferring(false);
      }
    },
    [stopCamera, uploadError, uploadPrediction, uploadedFile]
  );

  // Synchronize controlled sourceMode prop from parent
  useEffect(() => {
    if (sourceMode === 'image' && activeModeRef.current !== 'upload') {
      handleModeSwitch('upload');
    } else if (sourceMode === 'camera' && activeModeRef.current !== 'webcam') {
      handleModeSwitch('webcam');
    }
  }, [sourceMode, handleModeSwitch]);

  /* ------------------------------------------------------------------------
     Diagnostic Sample Download (Reproduce False Positives)
     ------------------------------------------------------------------------ */
  const handleSaveDiagnosticSample = useCallback(() => {
    const currentUrl = latestFrameUrlRef.current;
    const currentPred = latestPrediction;
    const currentMeta = diagnosticMeta;

    if (!currentUrl || !currentPred || !currentMeta) return;

    const timestamp = new Date().toISOString().replace(/[:.]/g, '-');

    // 1. Download original unannotated analysed JPEG (from blob URL, not live video, not SVG)
    const imgAnchor = document.createElement('a');
    imgAnchor.href = currentUrl;
    imgAnchor.download = `frame_${currentMeta.model}_${timestamp}.jpg`;
    document.body.appendChild(imgAnchor);
    imgAnchor.click();
    document.body.removeChild(imgAnchor);
    // Temporary anchor download does NOT revoke the active frame URL

    // 2. Download paired JSON prediction metadata
    const diagnosticPayload = {
      capturedAt: new Date().toISOString(),
      selectedModel: currentMeta.model, // Captured model at inference time
      confidence: currentMeta.confidence, // Captured confidence at inference time
      dimensions: {
        width: currentPred.width,
        height: currentPred.height,
      },
      counts: currentPred.counts,
      detections: currentPred.detections,
      rawDetections: currentPred.rawDetections ?? currentPred.detections,
      verification: currentPred.verification,
      latencyMs: currentPred.latencyMs,
      originalResponse: currentPred,
    };

    const jsonBlob = new Blob([JSON.stringify(diagnosticPayload, null, 2)], {
      type: 'application/json',
    });
    const jsonUrl = URL.createObjectURL(jsonBlob);
    const jsonAnchor = document.createElement('a');
    jsonAnchor.href = jsonUrl;
    jsonAnchor.download = `frame_${currentMeta.model}_${timestamp}.json`;
    document.body.appendChild(jsonAnchor);
    jsonAnchor.click();
    document.body.removeChild(jsonAnchor);
    window.setTimeout(() => URL.revokeObjectURL(jsonUrl), 1000);
  }, [diagnosticMeta, latestPrediction]);

  /* ------------------------------------------------------------------------
     Static Image Upload Inference
     ------------------------------------------------------------------------ */
  const runStaticImageInference = useCallback(
    async (fileToInfer: File, modelOverride?: DetectionModel) => {
      if (!isModelReadyRef.current) {
        setUploadError(
          'Không thể suy luận: Mô hình được chọn chưa sẵn sàng trọng số best.pt.'
        );
        return;
      }

      if (uploadAbortRef.current) {
        uploadAbortRef.current.abort();
        uploadAbortRef.current = null;
      }

      setIsUploadInferring(true);
      setUploadError(null);

      const controller = new AbortController();
      uploadAbortRef.current = controller;
      const uploadSession = ++uploadSessionRef.current;
      const isCurrentUpload = () =>
        isMountedRef.current &&
        !controller.signal.aborted &&
        uploadSessionRef.current === uploadSession;

      try {
        const formData = new FormData();
        formData.append('file', fileToInfer);

        const currentModel = modelOverride || selectedModelRef.current;
        selectedModelRef.current = currentModel;
        const currentConf = confidenceRef.current;

        const queryParams = new URLSearchParams({
          model: currentModel,
          confidence: currentConf.toString(),
          pipeline: 'camera_fast',
          tiling: 'true',
        });

        const response = await fetch(`/api/predict?${queryParams.toString()}`, {
          method: 'POST',
          body: formData,
          signal: controller.signal,
        });

        if (!isCurrentUpload()) return;

        if (response.status === 429) {
          setUploadError(
            'Máy chủ đang bận xử lý yêu cầu khác (HTTP 429). Vui lòng nhấn "Suy luận lại" sau giây lát.'
          );
          return;
        }

        if (response.status === 503) {
          const errJson = await response.json().catch(() => ({}));
          if (!isCurrentUpload()) return;
          setUploadError(
            errJson.detail ||
              'Trọng số mô hình chưa được nạp vào máy chủ (HTTP 503).'
          );
          setUploadPrediction(null);
          return;
        }

        if (!response.ok) {
          const errJson = await response.json().catch(() => ({}));
          if (!isCurrentUpload()) return;
          setUploadError(
            errJson.detail ||
              `Lỗi máy chủ suy luận ảnh tĩnh (HTTP ${response.status}).`
          );
          setUploadPrediction(null);
          return;
        }

        const data: PredictResponse = await response.json();
        if (!isCurrentUpload()) return;

        setUploadPrediction(data);

        // When comparing both models, run YOLO11 sequentially on the same image
        if (modelViewModeRef.current === 'both') {
          const v11Form = new FormData();
          v11Form.append('file', fileToInfer);
          const v11Params = new URLSearchParams({
            model: 'yolo11',
            confidence: currentConf.toString(),
            pipeline: 'camera_fast',
            tiling: 'true',
          });
          const v11Res = await fetch(`/api/predict?${v11Params.toString()}`, {
            method: 'POST',
            body: v11Form,
            signal: controller.signal,
          });
          if (!isCurrentUpload()) return;
          if (v11Res.ok) {
            const v11Data: PredictResponse = await v11Res.json();
            if (!isCurrentUpload()) return;
            setSecondaryUploadPrediction(v11Data);
            try {
              window.history.replaceState({
                ...window.history.state,
                shwdImageV2: { file: fileToInfer, primary: data, secondary: v11Data },
              }, '');
            } catch {
              console.warn('Trình duyệt không lưu được ảnh khi tải lại trang.');
            }
          } else {
            const errJson = await v11Res.json().catch(() => ({}));
            setUploadError(errJson.detail || `YOLO11 trả về lỗi HTTP ${v11Res.status}.`);
          }
        } else {
          setSecondaryUploadPrediction(null);
        }
      } catch (err: unknown) {
        if (!isCurrentUpload()) return;
        const error = err as Error;
        if (error.name !== 'AbortError') {
          setUploadError(
            `Không thể thực hiện suy luận ảnh: ${
              error.message || 'Lỗi kết nối'
            }`
          );
        }
      } finally {
        if (isCurrentUpload()) {
          setIsUploadInferring(false);
          uploadAbortRef.current = null;
        }
      }
    },
    []
  );

  const handleFileProcess = useCallback(
    async (file: File | null) => {
      if (window.history.state?.shwdImageV2) {
        window.history.replaceState({ ...window.history.state, shwdImageV2: null }, '');
      }
      const fileSession = ++fileSessionRef.current;
      uploadSessionRef.current += 1;
      uploadAbortRef.current?.abort();
      uploadAbortRef.current = null;
      setIsUploadInferring(false);
      setUploadPrediction(null);
      setSecondaryUploadPrediction(null);
      setUploadError(null);
      lastUploadInferKeyRef.current = '';
      setUploadedFile(null);
      setUploadDimensions(null);
      setUploadedImageUrlSafely(null);

      if (!file) return;
      // Validate file size (max 5MB)
      if (file.size > MAX_UPLOAD_SIZE_BYTES) {
        const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
        setUploadError(
          `Kích thước tệp (${sizeMb} MB) vượt quá giới hạn tối đa 5.0 MB.`
        );
        return;
      }

      // Validate image format & megapixels (max 16MP)
      try {
        const dims = await getImageDimensions(file);
        if (
          !isMountedRef.current ||
          fileSession !== fileSessionRef.current ||
          activeModeRef.current !== 'upload'
        )
          return;
        const megapixels = (dims.width * dims.height) / 1_000_000;
        if (megapixels > MAX_UPLOAD_MEGAPIXELS) {
          setUploadError(
            `Độ phân giải ảnh (${megapixels.toFixed(
              1
            )} Megapixels: ${dims.width}×${dims.height}) vượt quá giới hạn tối đa 16 Megapixels.`
          );
          return;
        }

        setUploadDimensions(dims);
        setUploadedFile(file);

        // Safe URL creation
        const url = URL.createObjectURL(file);
        setUploadedImageUrlSafely(url);
      } catch (err: unknown) {
        if (!isMountedRef.current || fileSession !== fileSessionRef.current) return;
        const error = err as Error;
        setUploadError(
          error.message || 'Tệp không phải là hình ảnh hợp lệ hoặc bị lỗi.'
        );
      }
    },
    [setUploadedImageUrlSafely]
  );

  // Restore completed results in this history entry without re-uploading a private image.
  useEffect(() => {
    const saved = window.history.state?.shwdImageV2;
    if (!(saved?.file instanceof File) || !saved.primary || !saved.secondary) return;
    const { file, primary, secondary } = saved;
    lastUploadInferKeyRef.current = `${file.name}_${file.size}_${file.lastModified}::${selectedModel}::${confidence.toFixed(2)}`;
    setUploadedFile(file);
    setUploadDimensions({ width: primary.width, height: primary.height });
    setUploadedImageUrlSafely(URL.createObjectURL(file));
    setUploadPrediction(primary);
    setSecondaryUploadPrediction(secondary);
  }, [confidence, selectedModel, setUploadedImageUrlSafely]);

  // Debounced auto-run static image inference on upload mode (~300ms)
  useEffect(() => {
    if (activeMode !== 'upload' || !uploadedFile || !isModelReady) {
      return;
    }

    const inferKey = `${uploadedFile.name}_${uploadedFile.size}_${uploadedFile.lastModified}::${selectedModel}::${confidence.toFixed(2)}`;
    if (lastUploadInferKeyRef.current === inferKey) {
      return;
    }

    const timer = window.setTimeout(() => {
      lastUploadInferKeyRef.current = inferKey;
      void runStaticImageInference(uploadedFile, selectedModel);
    }, 40);

    return () => {
      window.clearTimeout(timer);
    };
  }, [activeMode, uploadedFile, selectedModel, confidence, isModelReady, runStaticImageInference]);

  // Handle clipboard paste (Ctrl+V) for static image upload
  useEffect(() => {
    if (activeMode !== 'upload') {
      return;
    }

    const handlePaste = (e: ClipboardEvent) => {
      if (activeModeRef.current !== 'upload') {
        return;
      }

      // Do not hijack paste inside text input/textarea controls
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.isContentEditable)
      ) {
        if ((target as HTMLInputElement).type !== 'file') {
          return;
        }
      }

      const clipboardData = e.clipboardData;
      if (!clipboardData) {
        return;
      }

      let imageFile: File | null = null;
      const items = clipboardData.items;

      if (items && items.length > 0) {
        for (let i = 0; i < items.length; i++) {
          const item = items[i];
          if (item.type && item.type.startsWith('image/')) {
            const blob = item.getAsFile();
            if (blob) {
              const mimeType = blob.type || item.type || 'image/png';
              const ext =
                mimeType === 'image/jpeg'
                  ? 'jpg'
                  : mimeType === 'image/webp'
                  ? 'webp'
                  : 'png';
              imageFile = new File([blob], `pasted-image.${ext}`, {
                type: mimeType,
                lastModified: Date.now(),
              });
              break;
            }
          }
        }
      }

      if (!imageFile && clipboardData.files && clipboardData.files.length > 0) {
        for (let i = 0; i < clipboardData.files.length; i++) {
          const file = clipboardData.files[i];
          if (file.type && file.type.startsWith('image/')) {
            const mimeType = file.type || 'image/png';
            const ext =
              mimeType === 'image/jpeg'
                ? 'jpg'
                : mimeType === 'image/webp'
                ? 'webp'
                : 'png';
            imageFile = new File([file], `pasted-image.${ext}`, {
              type: mimeType,
              lastModified: Date.now(),
            });
            break;
          }
        }
      }

      if (imageFile) {
        e.preventDefault();
        void handleFileProcess(imageFile);
      } else {
        const hasContent =
          (clipboardData.types && clipboardData.types.length > 0) ||
          (items && items.length > 0) ||
          (clipboardData.files && clipboardData.files.length > 0);
        if (hasContent) {
          setUploadError(
            'Bộ nhớ tạm không chứa hình ảnh hợp lệ (chỉ hỗ trợ tệp ảnh JPG, PNG, WebP).'
          );
        }
      }
    };

    window.addEventListener('paste', handlePaste);
    return () => {
      window.removeEventListener('paste', handlePaste);
    };
  }, [activeMode, handleFileProcess]);

  const needsUploadAnalysis = Boolean(uploadedFile && !uploadPrediction && !isUploadInferring && isModelReady);

  // Clean up all resources when unmounting
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      healthAbortRef.current?.abort();
      healthAbortRef.current = null;
      uploadSessionRef.current += 1;
      fileSessionRef.current += 1;
      lastUploadInferKeyRef.current = '';

      // Invalidate stream tokens
      cameraSessionRef.current += 1;
      webcamInferenceSessionRef.current += 1;
      webcamConfigSessionRef.current += 1;
      latestCommittedInferSessionRef.current = 0;
      emptyHoldCountRef.current = 0;
      emptyHoldStartRef.current = null;
      latestPredictionRef.current = null;

      // Clear loops & abort fetches
      if (loopTimerRef.current !== null) {
        window.clearTimeout(loopTimerRef.current);
        loopTimerRef.current = null;
      }
      if (webcamAbortRef.current) {
        webcamAbortRef.current.abort();
        webcamAbortRef.current = null;
      }
      if (uploadAbortRef.current) {
        uploadAbortRef.current.abort();
        uploadAbortRef.current = null;
      }

      // Stop camera tracks
      if (cameraStreamRef.current) {
        cameraStreamRef.current.getTracks().forEach((t) => {
          try {
            t.stop();
          } catch {
            // ignore
          }
        });
        cameraStreamRef.current = null;
      }

      if (videoRef.current) {
        videoRef.current.onloadedmetadata = null;
        videoRef.current.srcObject = null;
      }

      // Revoke any created object URLs
      if (latestFrameUrlRef.current) {
        URL.revokeObjectURL(latestFrameUrlRef.current);
        latestFrameUrlRef.current = null;
      }
      if (uploadedImageUrlRef.current) {
        URL.revokeObjectURL(uploadedImageUrlRef.current);
        uploadedImageUrlRef.current = null;
      }
    };
  }, []);

  /* ------------------------------------------------------------------------
     Filtering Detections for Current View
     ------------------------------------------------------------------------ */
  const activePrediction =
    activeMode === 'webcam' ? latestPrediction : uploadPrediction;

  const filteredDetections = useMemo<DetectionBox[]>(() => {
    if (!activePrediction?.detections) return [];
    const validDetections = activePrediction.detections.filter(
      (d) => d.confidence >= confidence
    );
    if (filterClass === 'all') return validDetections;
    if (filterClass === 'hat')
      return validDetections.filter((d) => d.classId === 0);
    if (filterClass === 'person')
      return validDetections.filter((d) => d.classId === 1);
    return validDetections;
  }, [activePrediction, confidence, filterClass]);

  const filterDetectionsFor = useCallback(
    (pred: PredictResponse | null): DetectionBox[] => {
      if (!pred?.detections) return [];
      const valid = pred.detections.filter((d) => d.confidence >= confidence);
      if (filterClass === 'hat') return valid.filter((d) => d.classId === 0);
      if (filterClass === 'person') return valid.filter((d) => d.classId === 1);
      return valid;
    },
    [confidence, filterClass]
  );

  const getCountsFor = useCallback(
    (pred: PredictResponse | null) => {
      if (!pred?.detections) return { hat: 0, person: 0, total: 0 };
      const hat = pred.detections.filter((d) => d.classId === 0 && d.confidence >= confidence).length;
      const person = pred.detections.filter((d) => d.classId === 1 && d.confidence >= confidence).length;
      return { hat, person, total: hat + person };
    },
    [confidence]
  );

  const secondaryActivePrediction = activeMode === 'webcam' ? secondaryPrediction : secondaryUploadPrediction;
  const secondaryFilteredDetections = useMemo(
    () => filterDetectionsFor(secondaryActivePrediction),
    [filterDetectionsFor, secondaryActivePrediction]
  );
  const secondaryCounts = useMemo(
    () => getCountsFor(secondaryActivePrediction),
    [getCountsFor, secondaryActivePrediction]
  );

  const { hat: currentHatCount, person: currentPersonCount, total: currentTotalCount } =
    getCountsFor(activePrediction);

  /* ------------------------------------------------------------------------
     Render SVG Bounding Box Helper (Responsive Scale & No Clipping)
     Supports numerical mirroring for webcam view without flipping text.
     ------------------------------------------------------------------------ */
  const renderSvgOverlay = (
    imageW: number,
    imageH: number,
    detections: DetectionBox[],
    mirror: boolean = false
  ) => {
    if (imageW <= 0 || imageH <= 0) return null;

    // Dynamically scale stroke, font and badges based on image coordinate system
    const baseDim = Math.max(imageW, imageH);
    const scale = Math.max(0.65, Math.min(4.0, baseDim / 800));
    const strokeWidth = Math.max(1.8, Math.min(6, 2.5 * scale));
    const fontSize = Math.max(11, Math.min(28, 13 * scale));
    const badgeHeight = fontSize * 1.45;
    const badgePadX = fontSize * 0.45;

    return (
      <svg
        className="analyzed-svg-overlay"
        viewBox={`0 0 ${imageW} ${imageH}`}
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {detections.map((d, idx) => {
          const [x1, y1, x2, y2] = d.box;
          // Reflect horizontal coordinates numerically when mirrored (imageW - x)
          // Preserves unmirrored SVG text rendering while aligning with mirrored frame
          const dispX1 = mirror ? imageW - x2 : x1;
          const dispX2 = mirror ? imageW - x1 : x2;
          const boxWidth = Math.max(0, dispX2 - dispX1);
          const boxHeight = Math.max(0, y2 - y1);
          const isHat = d.classId === 0;

          const strokeColor = isHat ? '#059669' : '#dc2626';
          const fillColor = strokeColor + '29';
          const badgeBg = strokeColor;

          let fullLabel: string;
          if (isHat) {
            fullLabel = showScores
              ? `Mũ ${Math.round(d.confidence * 100)}%`
              : 'Mũ';
          } else {
            fullLabel = showScores
              ? `Không mũ ${Math.round(d.confidence * 100)}%`
              : 'Không mũ';
          }

          const charWidthEstimate = fontSize * 0.62;
          const badgeWidth =
            fullLabel.length * charWidthEstimate + badgePadX * 2;

          // Prevent label badge from clipping top and right edges
          const labelY =
            y1 >= badgeHeight + 2 ? y1 - badgeHeight : y1 + strokeWidth;
          const labelX = Math.min(
            Math.max(0, dispX1),
            Math.max(0, imageW - badgeWidth)
          );

          return (
            <g key={idx} className="detection-box-group">
              {/* Bounding box rectangle */}
              <rect
                x={dispX1}
                y={y1}
                width={boxWidth}
                height={boxHeight}
                fill={fillColor}
                stroke={strokeColor}
                strokeWidth={strokeWidth}
                rx={Math.max(2, scale * 2)}
              />

              {/* Annotation label badge */}
              {showLabels && (
                <g>
                  <rect
                    x={labelX}
                    y={labelY}
                    width={badgeWidth}
                    height={badgeHeight}
                    fill={badgeBg}
                    rx={Math.max(2, scale * 2)}
                  />
                  <text
                    x={labelX + badgePadX}
                    y={labelY + badgeHeight * 0.72}
                    fill="#FFFFFF"
                    fontSize={fontSize}
                    fontFamily="var(--font-sans)"
                    fontWeight="600"
                    letterSpacing="0.01em"
                  >
                    {fullLabel}
                  </text>
                </g>
              )}
            </g>
          );
        })}
      </svg>
    );
  };

  return (
    <div className="ws-camera-root">
      {/* Offscreen Canvas for Frame Downsampling & Capture (Always mounted) */}
      <canvas ref={canvasRef} style={{ display: 'none' }} />

      {/* --------------------------------------------------------------------
         1. Compact Header Bar
         -------------------------------------------------------------------- */}
      <div className="ws-header-compact">
        <h1 className="ws-header-title">Nhận diện mũ bảo hộ</h1>
        <div className="ws-health-dock">
          <button
            type="button"
            onClick={() => void fetchHealthStatus(true)}
            disabled={isCheckingHealth}
            title="Bấm để kiểm tra lại kết nối mô hình"
            aria-label="Kiểm tra trạng thái kết nối mô hình"
            className={`ws-health-pill ${
              healthError
                ? 'ws-pill-danger'
                : isModelReady
                ? 'ws-pill-ready'
                : 'ws-pill-warning'
            }`}
            style={{ cursor: isCheckingHealth ? 'wait' : 'pointer' }}
          >
            <span
              className={`ws-status-dot ${
                isModelReady
                  ? 'dot-ready'
                  : healthError
                  ? 'dot-error'
                  : 'dot-warning'
              }`}
              aria-hidden="true"
            />
            <span>
              {isCheckingHealth
                ? 'Đang kiểm tra...'
                : isModelReady
                ? 'Sẵn sàng · YOLOv8 & YOLO11'
                : healthError
                ? 'Mất kết nối backend'
                : 'Chưa có trọng số'}
            </span>
          </button>
        </div>
      </div>

      {/* --------------------------------------------------------------------
         2. Missing Weights or Server Connection Notice (Honest & Compact)
         -------------------------------------------------------------------- */}
      {!isModelReady && !isCheckingHealth && (
        <div
          className={`ws-notice-bar ${healthError ? 'ws-notice-danger' : 'ws-notice-warning'}`}
          role="region"
          aria-live="polite"
        >
          <div className="ws-notice-content">
            <AlertTriangle size={15} className="ws-notice-icon" aria-hidden="true" />
            <div className="ws-notice-text">
              <strong>
                {healthError
                  ? 'Chưa kết nối được dịch vụ nhận diện.'
                  : 'Mô hình này chưa sẵn sàng để nhận diện.'}
              </strong>
              <span>
                {healthError
                  ? 'Bạn vẫn có thể bật camera để xem hình ảnh trực tiếp.'
                  : 'Bạn vẫn có thể xem camera. Hãy chọn mô hình đã huấn luyện để phân tích.'}
              </span>
            </div>
          </div>
          <button
            type="button"
            className="ws-btn ws-btn-sm ws-btn-outline"
            onClick={() => void fetchHealthStatus(true)}
            disabled={isCheckingHealth}
          >
            <RefreshCw size={12} className={isCheckingHealth ? 'ws-spinner' : ''} />
            <span>Thử lại</span>
          </button>
        </div>
      )}

      {/* --------------------------------------------------------------------
         3. Unified Control Toolbar (Source, Action, Model, Confidence, Options)
         -------------------------------------------------------------------- */}
      <div className="ws-toolbar">
        {/* Left: Source switcher & Primary Start/Stop action */}
        <div className="ws-toolbar-left">
          {/* Source Segmented Switcher: Camera | Ảnh | Video */}
          <div className="ws-source-segmented" role="group" aria-label="Chọn nguồn nhận diện">
            <button
              type="button"
              className={`ws-seg-btn ${activeMode === 'webcam' ? 'is-active' : ''}`}
              aria-pressed={activeMode === 'webcam'}
              onClick={() => {
                if (activeMode !== 'webcam') handleModeSwitch('webcam');
                onSourceChange?.('camera');
              }}
            >
              Camera
            </button>
            <button
              type="button"
              className={`ws-seg-btn ${activeMode === 'upload' ? 'is-active' : ''}`}
              aria-pressed={activeMode === 'upload'}
              onClick={() => {
                if (activeMode !== 'upload') handleModeSwitch('upload');
                onSourceChange?.('image');
              }}
            >
              Ảnh
            </button>
            <button
              type="button"
              className="ws-seg-btn"
              aria-pressed={false}
              onClick={() => onSourceChange?.('video')}
            >
              Video
            </button>
          </div>

          {/* Primary Action Button */}
          {activeMode === 'webcam' ? (
            <div>
              {!isCameraActive ? (
                <button
                  type="button"
                  className="ws-btn ws-btn-primary"
                  onClick={startCamera}
                  disabled={isStartingCamera}
                  aria-label="Bật camera máy tính"
                >
                  <Play size={14} fill="currentColor" aria-hidden="true" />
                  <span>{isStartingCamera ? 'Đang mở...' : 'Bật camera'}</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="ws-btn ws-btn-danger"
                  onClick={stopCamera}
                  aria-label="Tắt camera"
                >
                  <Square size={13} fill="currentColor" aria-hidden="true" />
                  <span>Tắt camera</span>
                </button>
              )}
            </div>
          ) : (
            <div>
              <button
                type="button"
                className="ws-btn ws-btn-primary"
                onClick={() => fileInputRef.current?.click()}
                aria-label="Chọn hoặc đổi tệp ảnh"
                title="Chọn ảnh từ máy hoặc nhấn Ctrl+V để dán ảnh từ clipboard"
              >
                <Upload size={14} aria-hidden="true" />
                <span>{uploadedFile ? 'Đổi ảnh' : 'Chọn ảnh'}</span>
              </button>
              {uploadedFile && (
                <button type="button" className="ws-btn" onClick={() => void handleFileProcess(null)}>
                  Xóa ảnh
                </button>
              )}
            </div>
          )}
        </div>

        {/* Right: Disclosed Visualization Toggles */}
        <div className="ws-toolbar-right">
          {/* Disclosed Visualization Toggles */}
          <details className="ws-disclosure">
            <summary className="ws-disclosure-trigger" title="Tùy chọn hiển thị">
              <Eye size={13} aria-hidden="true" />
              <span>Hiển thị</span>
            </summary>
            <div className="ws-disclosure-panel">
              <label className="ws-check-label">
                <input
                  type="checkbox"
                  checked={showLabels}
                  onChange={(e) => setShowLabels(e.target.checked)}
                />
                <span>Hiện nhãn tên</span>
              </label>
              <label className="ws-check-label">
                <input
                  type="checkbox"
                  checked={showScores}
                  onChange={(e) => setShowScores(e.target.checked)}
                />
                <span>Hiện điểm tin cậy</span>
              </label>
            </div>
          </details>
        </div>
      </div>

      {/* --------------------------------------------------------------------
         Actionable Error Toasts
         -------------------------------------------------------------------- */}
      {cameraError && (
        <div className="ws-alert ws-alert-danger" role="alert">
          <div className="ws-alert-body">
            <AlertCircle size={15} className="ws-alert-icon" />
            <span><strong>Lỗi camera:</strong> {cameraError}</span>
          </div>
          <button
            onClick={() => setCameraError(null)}
            className="ws-alert-close"
            aria-label="Đóng thông báo"
          >
            <X size={14} />
          </button>
        </div>
      )}

      {webcamInferenceError && (
        <div className="ws-alert ws-alert-danger" role="alert">
          <div className="ws-alert-body">
            <AlertCircle size={15} className="ws-alert-icon" />
            <span><strong>Lỗi suy luận:</strong> {webcamInferenceError}</span>
          </div>
          <button
            onClick={() => setWebcamInferenceError(null)}
            className="ws-alert-close"
            aria-label="Đóng thông báo"
          >
            <X size={14} />
          </button>
        </div>
      )}

      {uploadError && (
        <div className="ws-alert ws-alert-danger" role="alert">
          <div className="ws-alert-body">
            <AlertCircle size={15} className="ws-alert-icon" />
            <span><strong>Lỗi tệp:</strong> {uploadError}</span>
          </div>
          <button
            onClick={() => setUploadError(null)}
            className="ws-alert-close"
            aria-label="Đóng thông báo"
          >
            <X size={14} />
          </button>
        </div>
      )}

      {/* Re-analyze warning for uploaded image when model or threshold changed */}
      {activeMode === 'upload' && needsUploadAnalysis && uploadedFile && (
        <div className="ws-alert ws-alert-warning" role="region">
          <div className="ws-alert-body">
            <AlertTriangle size={15} className="ws-alert-icon" />
            <span>
              {uploadError
                ? 'Yêu cầu suy luận chưa thành công. Bạn có thể nhấn suy luận lại.'
                : 'Chưa có kết quả suy luận cho ảnh hiện tại. Bạn có thể thử lại.'}
            </span>
          </div>
          <button
            className="ws-btn ws-btn-sm ws-btn-primary"
            onClick={() => {
              const inferKey = `${uploadedFile.name}_${uploadedFile.size}_${uploadedFile.lastModified}::${selectedModelRef.current}::${confidenceRef.current.toFixed(2)}`;
              lastUploadInferKeyRef.current = inferKey;
              void runStaticImageInference(uploadedFile);
            }}
            disabled={isUploadInferring || !isModelReady}
          >
            <RotateCcw size={12} />
            <span>Suy luận lại</span>
          </button>
        </div>
      )}

      {/* --------------------------------------------------------------------
         4. Main Dominant Analyzed Stage (400-480px desktop, mobile ~280px)
         -------------------------------------------------------------------- */}
      {activeMode === 'webcam' ? (
        <div className={`ws-dual-camera-grid ${modelViewMode === 'both' ? 'is-triple' : ''}`}>
          {/* Panel 1: Live Webcam Stream (Left) */}
          <section
            className="ws-dual-panel ws-dual-panel-live"
            aria-label="Luồng camera trực tiếp"
          >
            <header className="ws-dual-panel-header">
              <div className="ws-dual-panel-title-group">
                <span className="ws-model-dot is-source" aria-hidden="true" />
                <h2 className="ws-dual-panel-title">{modelViewMode === 'both' ? '1. Camera gốc' : 'Camera trực tiếp'}</h2>
                {isCameraActive && videoResolution && (
                  <span className="ws-dual-res-badge">
                    {videoResolution.width}×{videoResolution.height}
                  </span>
                )}
              </div>
              <div className="ws-dual-panel-status">
                <button
                  type="button"
                  className={`ws-mirror-toggle ${isMirrored ? 'is-active' : ''}`}
                  onClick={() => setIsMirrored((prev) => !prev)}
                  aria-pressed={isMirrored}
                  title={
                    isMirrored
                      ? 'Đang lật gương (chế độ selfie). Nhấn để xem hình tự nhiên'
                      : 'Đang xem hình tự nhiên. Nhấn để lật gương (chế độ selfie)'
                  }
                  aria-label="Lật trái-phải"
                >
                  <FlipHorizontal size={13} aria-hidden="true" />
                  <span>Lật trái-phải</span>
                </button>
                {isCameraActive ? (
                  <span className="ws-status-tag is-live">
                    <span className="ws-live-dot" />
                    <span>LIVE</span>
                  </span>
                ) : (
                  <span className="ws-status-tag is-idle">
                    <CameraOff size={11} />
                    <span>Đang tắt</span>
                  </span>
                )}
              </div>
            </header>

            <div className="ws-viewport ws-dual-viewport">
              {/* Single videoRef ALWAYS mounted in webcam mode */}
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="ws-dual-live-video"
                style={{
                  display: isCameraActive ? 'block' : 'none',
                  transform: isMirrored ? 'scaleX(-1)' : 'none',
                }}
              />

              {!isCameraActive && (
                <div className="ws-stage-empty">
                  <div className="ws-stage-empty-icon">
                    <CameraOff size={28} />
                  </div>
                  <div className="ws-stage-empty-title">Camera đang tắt</div>
                  <div className="ws-stage-empty-sub">
                    Bật camera để bắt đầu quan sát.
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Panel 2: Detection & Inference Result (Right) */}
          <section
            className="ws-dual-panel ws-dual-panel-result"
            aria-label="Kết quả nhận diện"
          >
            <header className="ws-dual-panel-header">
              <div className="ws-dual-panel-title-group">
                <span className="ws-model-dot is-v8" aria-hidden="true" />
                <h2 className="ws-dual-panel-title">2. YOLOv8</h2>
                {latestPrediction && (
                  <span
                    className="ws-dual-latency-badge"
                    title={
                      webcamLatencyMs !== null
                        ? `Toàn trình: ${formatLatencyVi(webcamLatencyMs)} · Backend: ${formatLatencyVi(webcamBackendLatencyMs)}`
                        : 'Độ trễ backend'
                    }
                  >
                    <Clock size={11} aria-hidden="true" />
                    <span>{formatLatencyVi(latestPrediction.latencyMs)}</span>
                  </span>
                )}
              </div>
              <div className="ws-dual-panel-status">
                {isCameraActive && latestPrediction ? (
                  <div className="ws-panel-counts">
                    <span className="ws-count-chip is-hat">{currentHatCount} mũ</span>
                    <span className="ws-count-chip is-person">{currentPersonCount} không mũ</span>
                  </div>
                ) : (
                  <span className="ws-status-tag is-idle">
                    <span>{isCameraActive ? (isInferringWebcam ? 'Đang chạy' : 'Đang chờ') : 'Sẵn sàng'}</span>
                  </span>
                )}
              </div>
            </header>

            <div className="ws-viewport ws-dual-viewport">
              {latestFrameUrl && latestPrediction ? (
                <div className="analyzed-frame-box">
                  <div
                    className={`analyzed-stage-inner ${latestPrediction.width >= latestPrediction.height ? 'is-landscape' : 'is-portrait'}`}
                    style={{
                      aspectRatio: `${latestPrediction.width} / ${latestPrediction.height}`,
                    }}
                  >
                    {isCameraActive ? (
                      <video
                        ref={resultVideoRef}
                        autoPlay
                        playsInline
                        muted
                        aria-label="Luồng camera đang được phủ khung nhận diện"
                        className="analyzed-img analyzed-result-video"
                        style={{ transform: isMirrored ? 'scaleX(-1)' : 'none' }}
                      />
                    ) : (
                      <img
                        src={latestFrameUrl}
                        alt="Khung hình nhận diện gần nhất"
                        className="analyzed-img"
                        style={{ transform: isMirrored ? 'scaleX(-1)' : 'none' }}
                      />
                    )}
                    {renderSvgOverlay(
                      latestPrediction.width,
                      latestPrediction.height,
                      filteredDetections,
                      isMirrored
                    )}
                  </div>
                </div>
              ) : (
                <div className="ws-stage-empty">
                  <div className="ws-stage-empty-icon">
                    <Cpu size={28} />
                  </div>
                  <div className="ws-stage-empty-title">
                    {isCameraActive
                      ? !isModelReady
                        ? 'Mô hình chưa sẵn sàng'
                        : isInferringWebcam
                        ? 'Đang gửi khung hình đến mô hình...'
                        : 'Đang kết nối luồng phân tích...'
                      : 'Chưa có kết quả nhận diện'}
                  </div>
                  <div className="ws-stage-empty-sub">
                    {isCameraActive
                      ? !isModelReady
                        ? 'Camera trực tiếp vẫn hoạt động. Chọn mô hình đã huấn luyện để nhận diện.'
                        : 'Đang phân tích người có mũ và không mũ trong khung hình.'
                      : 'Khung hình đã phân tích sẽ xuất hiện tại đây.'}
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Panel 3: YOLO11 Comparison (Webcam) */}
          {modelViewMode === 'both' && (
            <section
              className="ws-dual-panel ws-dual-panel-result"
              aria-label="Kết quả nhận diện YOLO11"
            >
              <header className="ws-dual-panel-header">
                <div className="ws-dual-panel-title-group">
                  <span className="ws-model-dot is-v11" aria-hidden="true" />
                  <h2 className="ws-dual-panel-title">3. YOLO11</h2>
                  {secondaryPrediction && (
                    <span className="ws-dual-latency-badge">
                      <Clock size={11} aria-hidden="true" />
                      <span>{formatLatencyVi(secondaryPrediction.latencyMs)}</span>
                    </span>
                  )}
                </div>
                <div className="ws-dual-panel-status">
                  {isCameraActive && secondaryPrediction ? (
                    <div className="ws-panel-counts">
                      <span className="ws-count-chip is-hat">{secondaryCounts.hat} mũ</span>
                      <span className="ws-count-chip is-person">{secondaryCounts.person} không mũ</span>
                    </div>
                  ) : (
                    <span className="ws-status-tag is-idle">
                      <span>{isCameraActive ? 'Đang chờ' : 'Sẵn sàng'}</span>
                    </span>
                  )}
                </div>
              </header>

              <div className="ws-viewport ws-dual-viewport">
                {latestFrameUrl && secondaryPrediction ? (
                  <div className="analyzed-frame-box">
                    <div
                      className={`analyzed-stage-inner ${secondaryPrediction.width >= secondaryPrediction.height ? 'is-landscape' : 'is-portrait'}`}
                      style={{
                        aspectRatio: `${secondaryPrediction.width} / ${secondaryPrediction.height}`,
                      }}
                    >
                      {isCameraActive ? (
                        <video
                          ref={secondaryResultVideoRef}
                          autoPlay
                          playsInline
                          muted
                          aria-label="Luồng camera YOLO11"
                          className="analyzed-img analyzed-result-video"
                          style={{ transform: isMirrored ? 'scaleX(-1)' : 'none' }}
                        />
                      ) : (
                        <img
                          src={latestFrameUrl}
                          alt="Khung hình YOLO11"
                          className="analyzed-img"
                          style={{ transform: isMirrored ? 'scaleX(-1)' : 'none' }}
                        />
                      )}
                      {renderSvgOverlay(
                        secondaryPrediction.width,
                        secondaryPrediction.height,
                        secondaryFilteredDetections,
                        isMirrored
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="ws-stage-empty">
                    <div className="ws-stage-empty-icon">
                      <Cpu size={28} />
                    </div>
                    <div className="ws-stage-empty-title">
                      {isCameraActive ? 'Đang chờ YOLO11...' : 'Chưa có kết quả YOLO11'}
                    </div>
                    <div className="ws-stage-empty-sub">
                      So sánh trực tiếp với YOLOv8 trên cùng khung hình.
                    </div>
                  </div>
                )}
              </div>
            </section>
          )}
        </div>
      ) : (
        /* Static Image Upload Stage (Dominant Stage 400-480px desktop) */
        <div className="ws-stage-container">
          {/* File Input Reference (Always Mounted in Upload Mode) */}
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            style={{ display: 'none' }}
            onChange={(e) => {
              if (e.target.files && e.target.files[0]) {
                handleFileProcess(e.target.files[0]);
              }
              e.target.value = '';
            }}
          />

          {uploadedImageUrl && modelViewMode === 'both' ? (
            <div className="ws-dual-camera-grid is-triple has-uploaded-image">
              {/* Panel 1: Ảnh gốc */}
              <section className="ws-dual-panel ws-dual-panel-live" aria-label="Ảnh gốc">
                <header className="ws-dual-panel-header">
                  <div className="ws-dual-panel-title-group">
                    <span className="ws-model-dot is-source" aria-hidden="true" />
                    <h2 className="ws-dual-panel-title">1. Ảnh gốc</h2>
                    {uploadDimensions && (
                      <span className="ws-dual-res-badge">
                        {uploadDimensions.width}×{uploadDimensions.height}
                      </span>
                    )}
                  </div>
                  <div className="ws-dual-panel-status">
                    <span className="ws-status-tag is-idle">
                      <span>Gốc</span>
                    </span>
                  </div>
                </header>
                <div className="ws-viewport ws-dual-viewport">
                  <div className="analyzed-frame-box">
                    <div
                      className="analyzed-stage-inner"
                      style={
                        uploadDimensions
                          ? { aspectRatio: `${uploadDimensions.width} / ${uploadDimensions.height}` }
                          : undefined
                      }
                    >
                      <img src={uploadedImageUrl} alt="Ảnh gốc" className="analyzed-img" />
                    </div>
                  </div>
                </div>
              </section>

              {/* Panel 2: YOLOv8 */}
              <section className="ws-dual-panel ws-dual-panel-result" aria-label="Kết quả YOLOv8">
                <header className="ws-dual-panel-header">
                  <div className="ws-dual-panel-title-group">
                    <span className="ws-model-dot is-v8" aria-hidden="true" />
                    <h2 className="ws-dual-panel-title">2. YOLOv8</h2>
                    {uploadPrediction && (
                      <span className="ws-dual-latency-badge">
                        <Clock size={11} aria-hidden="true" />
                        <span>{formatLatencyVi(uploadPrediction.latencyMs)}</span>
                      </span>
                    )}
                  </div>
                  <div className="ws-dual-panel-status">
                    {uploadPrediction ? (
                      <div className="ws-panel-counts">
                        <span className="ws-count-chip is-hat">{currentHatCount} mũ</span>
                        <span className="ws-count-chip is-person">{currentPersonCount} không mũ</span>
                      </div>
                    ) : (
                      <span className="ws-status-tag is-busy">
                        <span>{isUploadInferring ? 'Đang chạy...' : 'Chờ'}</span>
                      </span>
                    )}
                  </div>
                </header>
                <div className="ws-viewport ws-dual-viewport">
                  {uploadPrediction ? (
                    <div className="analyzed-frame-box">
                      <div
                        className={`analyzed-stage-inner ${uploadPrediction.width >= uploadPrediction.height ? 'is-landscape' : 'is-portrait'}`}
                        style={{ aspectRatio: `${uploadPrediction.width} / ${uploadPrediction.height}` }}
                      >
                        <img src={uploadedImageUrl} alt="Kết quả YOLOv8" className="analyzed-img" />
                        {renderSvgOverlay(uploadPrediction.width, uploadPrediction.height, filteredDetections)}
                      </div>
                    </div>
                  ) : (
                    <div className={`ws-stage-empty ${isUploadInferring ? 'is-loading' : ''}`}>
                      {isUploadInferring ? <div className="ws-pulse-loader" aria-hidden="true" /> : <Cpu size={28} />}
                      <div className="ws-stage-empty-title">
                        {isUploadInferring ? 'Đang nhận diện YOLOv8...' : 'Chờ nhận diện YOLOv8'}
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
                    {secondaryUploadPrediction && (
                      <span className="ws-dual-latency-badge">
                        <Clock size={11} aria-hidden="true" />
                        <span>{formatLatencyVi(secondaryUploadPrediction.latencyMs)}</span>
                      </span>
                    )}
                  </div>
                  <div className="ws-dual-panel-status">
                    {secondaryUploadPrediction ? (
                      <div className="ws-panel-counts">
                        <span className="ws-count-chip is-hat">{secondaryCounts.hat} mũ</span>
                        <span className="ws-count-chip is-person">{secondaryCounts.person} không mũ</span>
                      </div>
                    ) : (
                      <span className="ws-status-tag is-busy">
                        <span>{isUploadInferring ? 'Đang chạy...' : 'Chờ'}</span>
                      </span>
                    )}
                  </div>
                </header>
                <div className="ws-viewport ws-dual-viewport">
                  {secondaryUploadPrediction ? (
                    <div className="analyzed-frame-box">
                      <div
                        className={`analyzed-stage-inner ${secondaryUploadPrediction.width >= secondaryUploadPrediction.height ? 'is-landscape' : 'is-portrait'}`}
                        style={{ aspectRatio: `${secondaryUploadPrediction.width} / ${secondaryUploadPrediction.height}` }}
                      >
                        <img src={uploadedImageUrl} alt="Kết quả YOLO11" className="analyzed-img" />
                        {renderSvgOverlay(
                          secondaryUploadPrediction.width,
                          secondaryUploadPrediction.height,
                          secondaryFilteredDetections
                        )}
                      </div>
                    </div>
                  ) : (
                    <div className={`ws-stage-empty ${isUploadInferring ? 'is-loading' : ''}`}>
                      {isUploadInferring ? <div className="ws-pulse-loader" aria-hidden="true" /> : <Cpu size={28} />}
                      <div className="ws-stage-empty-title">
                        {isUploadInferring ? 'Đang nhận diện YOLO11...' : 'Chưa có kết quả YOLO11'}
                      </div>
                    </div>
                  )}
                </div>
              </section>
            </div>
          ) : (
          <div
            className={`ws-viewport ws-upload-viewport ${uploadPrediction ? 'has-analysis' : ''}`}
            style={
              uploadPrediction
                ? ({
                    '--analysis-aspect': `${uploadPrediction.width} / ${uploadPrediction.height}`,
                  } as React.CSSProperties)
                : undefined
            }
          >
            {uploadedImageUrl ? (
              uploadPrediction && uploadDimensions ? (
                <div className="analyzed-frame-box">
                  <div
                    className={`analyzed-stage-inner ${uploadPrediction.width >= uploadPrediction.height ? 'is-landscape' : 'is-portrait'}`}
                    style={{
                      aspectRatio: `${uploadPrediction.width} / ${uploadPrediction.height}`,
                    }}
                  >
                    <img
                      src={uploadedImageUrl}
                      alt="Ảnh phân tích"
                      className="analyzed-img"
                    />
                    {renderSvgOverlay(
                      uploadPrediction.width,
                      uploadPrediction.height,
                      filteredDetections
                    )}
                  </div>
                </div>
              ) : (
                <div className="analyzed-frame-box">
                  <img
                    src={uploadedImageUrl}
                    alt="Ảnh nguồn tĩnh"
                    className="analyzed-img ws-img-dimmed"
                  />
                  {isUploadInferring && (
                    <div className="ws-viewport-overlay-loading">
                      <div className="ws-pulse-loader" aria-hidden="true">
                        <span /><span /><span />
                      </div>
                      <span>Đang phân tích ảnh...</span>
                    </div>
                  )}
                </div>
              )
            ) : (
              <div
                className={`ws-stage-empty ws-dropzone-empty ${isDragOver ? 'is-dragover' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragOver(true);
                }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragOver(false);
                  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                    handleFileProcess(e.dataTransfer.files[0]);
                  }
                }}
                onClick={() => fileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    fileInputRef.current?.click();
                  }
                }}
                aria-label="Kéo thả, dán ảnh từ clipboard (Ctrl+V) hoặc nhấn để chọn ảnh kiểm tra"
              >
                <div className="ws-stage-empty-icon">
                  <Upload size={28} aria-hidden="true" />
                </div>
                <div className="ws-stage-empty-title">
                  Kéo thả hoặc chọn ảnh để kiểm tra
                </div>
                <div className="ws-stage-empty-sub">
                  Hỗ trợ JPG, PNG, WebP · Tối đa 5 MB · Dán nhanh bằng Ctrl+V
                </div>
                <div style={{ display: 'inline-flex', flexWrap: 'wrap', justifyContent: 'center', alignItems: 'center', gap: 8, marginTop: 12 }}>
                  <button
                    type="button"
                    className="ws-btn ws-btn-primary ws-btn-sm"
                    onClick={(e) => {
                      e.stopPropagation();
                      fileInputRef.current?.click();
                    }}
                  >
                    <Upload size={14} aria-hidden="true" />
                    <span>Chọn ảnh từ máy</span>
                  </button>
                </div>
              </div>
            )}

            {/* Top right status tag inside viewport */}
            {uploadedImageUrl && (
              <div className="ws-stage-tag-badge">
                {isUploadInferring ? (
                  <span className="ws-status-tag is-busy">
                    <span className="ws-status-dot dot-warning" aria-hidden="true" />
                    <span>Đang phân tích</span>
                  </span>
                ) : uploadPrediction ? (
                  <>
                    <span className="ws-status-tag is-ok">
                      <span>Hoàn tất</span>
                    </span>
                    <span className="ws-result-pipeline-badge">
                      {uploadPrediction.pipeline === 'robust' ? 'ROBUST' : 'YOLO'} · {currentTotalCount} vùng
                    </span>
                  </>
                ) : null}
              </div>
            )}
          </div>
          )}
        </div>
      )}

      {/* Minimalist Filter & Action Strip */}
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

        {(activePrediction || secondaryActivePrediction) && (
          <div className="ws-counts-group ws-counts-summary-pair" aria-live="polite">
            <div className="ws-model-count-pill">
              <span className="ws-model-dot is-v8" aria-hidden="true" />
              <span className="ws-model-count-name">YOLOv8:</span>
              <span className="ws-count-chip is-hat">{currentHatCount} mũ</span>
              <span className="ws-count-chip is-person">{currentPersonCount} không mũ</span>
            </div>
            {secondaryActivePrediction && (
              <div className="ws-model-count-pill">
                <span className="ws-model-dot is-v11" aria-hidden="true" />
                <span className="ws-model-count-name">YOLO11:</span>
                <span className="ws-count-chip is-hat">{secondaryCounts.hat} mũ</span>
                <span className="ws-count-chip is-person">{secondaryCounts.person} không mũ</span>
              </div>
            )}
          </div>
        )}

        <div className="ws-latency-dock">
          <div className="ws-res-item">
            <span>
              {activeMode === 'webcam'
                ? latestPrediction
                  ? `${latestPrediction.width}×${latestPrediction.height} px`
                  : videoResolution
                  ? `${videoResolution.width}×${videoResolution.height} px`
                  : ''
                : uploadDimensions
                ? `${uploadDimensions.width}×${uploadDimensions.height} px`
                : ''}
            </span>
          </div>

          {activeMode === 'webcam' && latestFrameUrl && latestPrediction && (
            <button
              type="button"
              className="ws-btn ws-btn-sm ws-btn-outline"
              onClick={handleSaveDiagnosticSample}
              title="Lưu mẫu lỗi: Tải ảnh gốc và siêu dữ liệu JSON"
            >
              <Download size={11} aria-hidden="true" />
              <span>Lưu mẫu</span>
            </button>
          )}

          {activeMode === 'upload' && uploadedFile && (
            <button
              className="ws-btn ws-btn-sm ws-btn-outline"
              onClick={() => runStaticImageInference(uploadedFile)}
              disabled={isUploadInferring || !isModelReady}
              title="Thực hiện lại suy luận trên ảnh này"
            >
              <RefreshCw size={11} className={isUploadInferring ? 'ws-spinner' : ''} />
              <span>Suy luận lại</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

export default CameraScreen;
