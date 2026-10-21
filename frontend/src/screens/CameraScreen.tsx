import {
  AlertCircle,
  AlertTriangle,
  Camera,
  CameraOff,
  Clock,
  Cpu,
  Download,
  Eye,
  HardHat,
  Play,
  RefreshCw,
  RotateCcw,
  Square,
  Upload,
  UploadCloud,
  UserX,
  Video,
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
  status: 'verified' | 'uncertain';
  method: 'clip' | 'none';
  margin?: number | null;
  positiveCosine?: number | null;
  negativeCosine?: number | null;
  threshold?: number;
  reason?: string;
}

export interface DetectionBox {
  classId: 0 | 1 | 2;
  label: string;
  confidence: number;
  box: [number, number, number, number]; // [x1, y1, x2, y2] in pixels
  rawClassId?: number;
  verification?: DetectionVerification;
}

export interface PredictVerificationInfo {
  method: 'clip' | 'none';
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
    uncertain?: number;
  };
  rawDetections?: DetectionBox[];
  verification?: PredictVerificationInfo;
}

interface ImageDimensions {
  width: number;
  height: number;
}

/* ==========================================================================
   Utility Helpers
   ========================================================================== */

const MAX_FRAME_WIDTH = 960;
const MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB
const MAX_UPLOAD_MEGAPIXELS = 12; // 12 MP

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

    if (typeof img.decode === 'function') {
      img.decode().then(
        () => settleResolve(),
        () => {
          // Fall through to onload/onerror/timeout
        }
      );
    }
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
  const [selectedModel, setSelectedModel] = useState<DetectionModel>('yolov8');
  const [confidence, setConfidence] = useState<number>(0.35);

  // Visualization options
  const [showLabels, setShowLabels] = useState<boolean>(true);
  const [showScores, setShowScores] = useState<boolean>(true);
  const [filterClass, setFilterClass] = useState<'all' | 'hat' | 'person' | 'uncertain'>('all');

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

  // Webcam inference results (frozen matching frame + SVG overlay)
  const [latestFrameUrl, setLatestFrameUrl] = useState<string | null>(null);
  const [latestPrediction, setLatestPrediction] = useState<PredictResponse | null>(null);
  const [diagnosticMeta, setDiagnosticMeta] = useState<{
    model: DetectionModel;
    confidence: number;
  } | null>(null);
  const [webcamInferenceError, setWebcamInferenceError] = useState<string | null>(null);
  const [lastInferenceTime, setLastInferenceTime] = useState<Date | null>(null);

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
  const cameraSessionRef = useRef<number>(0);
  const webcamInferenceSessionRef = useRef<number>(0);
  const loopTimerRef = useRef<number | null>(null);
  const webcamAbortRef = useRef<AbortController | null>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const healthAbortRef = useRef<AbortController | null>(null);
  const uploadSessionRef = useRef(0);
  const fileSessionRef = useRef(0);
  const isInferringRef = useRef<boolean>(false);
  const isCameraActiveRef = useRef<boolean>(false);
  const activeModeRef = useRef<'webcam' | 'upload'>(activeMode);

  // Keep latest hyper-parameters in refs for recursive inference loop
  const selectedModelRef = useRef<DetectionModel>(selectedModel);
  const confidenceRef = useRef<number>(confidence);
  const latestFrameUrlRef = useRef<string | null>(null);
  const uploadedImageUrlRef = useRef<string | null>(null);

  useEffect(() => {
    activeModeRef.current = activeMode;
  }, [activeMode]);

  useEffect(() => {
    selectedModelRef.current = selectedModel;
  }, [selectedModel]);

  useEffect(() => {
    confidenceRef.current = confidence;
  }, [confidence]);

  useEffect(() => {
    isCameraActiveRef.current = isCameraActive;
  }, [isCameraActive]);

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
    // Invalidate current camera session to reject in-flight resolutions
    cameraSessionRef.current += 1;
    webcamInferenceSessionRef.current += 1;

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

    // Detach from video element
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    isInferringRef.current = false;
    setIsStartingCamera(false);
    setIsCameraActive(false);
    setIsInferringWebcam(false);
    setVideoResolution(null);
  }, []);

  const startCamera = useCallback(async () => {
    // Stop any existing stream first
    stopCamera();
    setCameraError(null);
    setIsStartingCamera(true);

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
      setIsCameraActive(false);
    } finally {
      if (isMountedRef.current && cameraSessionRef.current === currentSession) {
        setIsStartingCamera(false);
      }
    }
  }, [stopCamera]);

  /* ------------------------------------------------------------------------
     Webcam Inference Loop: Recursive setTimeout (~300ms delay)
     One request in flight, max 960px width downscaled frame,
     Only runs while camera active AND selected model ready!
     ------------------------------------------------------------------------ */
  const scheduleNextWebcamInference = useCallback(
    (delayMs: number = 300) => {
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
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
      // Video not ready yet, reschedule shortly
      scheduleNextWebcamInference(200);
      return;
    }

    const currentCamSession = cameraSessionRef.current;
    const currentInferSession = ++webcamInferenceSessionRef.current;
    isInferringRef.current = true;
    setIsInferringWebcam(true);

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

      let canvas = canvasRef.current;
      if (!canvas) {
        canvas = document.createElement('canvas');
        canvasRef.current = canvas;
      }
      canvas.width = targetW;
      canvas.height = targetH;

      const ctx = canvas.getContext('2d');
      if (!ctx) {
        throw new Error('Không thể khởi tạo Canvas 2D context.');
      }
      ctx.drawImage(video, 0, 0, targetW, targetH);

      // 2. Capture JPEG blob from canvas with 2500ms safety timeout
      const blob: Blob | null = await canvasToJpegBlob(canvas, 0.85, 2500);

      if (!blob) {
        throw new Error('Không tạo được hình ảnh Blob từ khung hình canvas.');
      }

      // Check session validity after async blob creation
      if (
        !isMountedRef.current ||
        cameraSessionRef.current !== currentCamSession ||
        webcamInferenceSessionRef.current !== currentInferSession ||
        activeModeRef.current !== 'webcam'
      ) {
        return;
      }

      // 3. Keep local preview frame URL for matching frozen visual presentation
      frameUrl = URL.createObjectURL(blob);

      // 4. Send inference request to backend
      const currentModel = selectedModelRef.current;
      const currentConf = confidenceRef.current;

      const formData = new FormData();
      formData.append('file', blob, 'webcam_frame.jpg');

      const controller = new AbortController();
      webcamAbortRef.current = controller;

      const queryParams = new URLSearchParams({
        model: currentModel,
        confidence: currentConf.toString(),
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
        webcamInferenceSessionRef.current !== currentInferSession ||
        activeModeRef.current !== 'webcam'
      ) {
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        return;
      }

      // Handle 429: Single-lock model busy; retry next frame gracefully without banner error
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

      // Session guard before pre-decoding frame
      if (
        !isMountedRef.current ||
        cameraSessionRef.current !== currentCamSession ||
        webcamInferenceSessionRef.current !== currentInferSession ||
        activeModeRef.current !== 'webcam'
      ) {
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        return;
      }

      // Task 1: Predecode that EXACT response-associated blob URL before committing matching frame + prediction
      try {
        await decodeFrame(frameUrl, 2000);
      } catch {
        // On failure clear/revoke only owned URL, preserve previous pair, existing loop continues
        if (frameUrl) {
          URL.revokeObjectURL(frameUrl);
          frameUrl = null;
        }
        return;
      }

      // Recheck all existing isMounted/cameraSession/inferenceSession/mode guards AFTER await
      if (
        !isMountedRef.current ||
        cameraSessionRef.current !== currentCamSession ||
        webcamInferenceSessionRef.current !== currentInferSession ||
        activeModeRef.current !== 'webcam'
      ) {
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        return;
      }

      // Update matching frame, prediction, and diagnostic metadata
      setWebcamFrameUrlSafely(frameUrl);
      setLatestPrediction(predictionData);
      setDiagnosticMeta({
        model: currentModel,
        confidence: currentConf,
      });
      setWebcamInferenceError(null);
      setLastInferenceTime(new Date());
      frameUrl = null; // Ownership transferred to setWebcamFrameUrlSafely
    } catch (err: unknown) {
      if (frameUrl) {
        URL.revokeObjectURL(frameUrl);
        frameUrl = null;
      }

      if (
        !isMountedRef.current ||
        cameraSessionRef.current !== currentCamSession ||
        webcamInferenceSessionRef.current !== currentInferSession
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
      if (cameraSessionRef.current === currentCamSession && webcamInferenceSessionRef.current === currentInferSession) {
        isInferringRef.current = false;
        if (isMountedRef.current) setIsInferringWebcam(false);
        webcamAbortRef.current = null;
      }

      // Reschedule next frame with ~300ms pause if session still intact
      if (
        isMountedRef.current &&
        cameraSessionRef.current === currentCamSession &&
        webcamInferenceSessionRef.current === currentInferSession &&
        activeModeRef.current === 'webcam' &&
        isCameraActiveRef.current &&
        isModelReadyRef.current
      ) {
        scheduleNextWebcamInference(300);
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
      } else {
        if (uploadAbortRef.current) {
          uploadAbortRef.current.abort();
          uploadAbortRef.current = null;
        }
        setIsUploadInferring(false);
      }
    },
    [stopCamera]
  );

  // Synchronize controlled sourceMode prop from parent
  useEffect(() => {
    if (sourceMode === 'image' && activeModeRef.current !== 'upload') {
      handleModeSwitch('upload');
    } else if (sourceMode === 'camera' && activeModeRef.current !== 'webcam') {
      handleModeSwitch('webcam');
    }
  }, [sourceMode, handleModeSwitch]);

  const handleModelChange = useCallback(
    (newModel: DetectionModel) => {
      if (newModel === selectedModel) return;

      // Invalidate in-flight inference generations
      webcamInferenceSessionRef.current += 1;
      uploadSessionRef.current += 1;

      // Abort active in-flight requests
      if (webcamAbortRef.current) {
        webcamAbortRef.current.abort();
        webcamAbortRef.current = null;
      }
      if (uploadAbortRef.current) {
        uploadAbortRef.current.abort();
        uploadAbortRef.current = null;
      }

      isInferringRef.current = false;
      setIsInferringWebcam(false);
      setIsUploadInferring(false);

      // Stale results guard: Clear displayed prediction so old model's results aren't silently displayed
      setWebcamFrameUrlSafely(null);
      setLatestPrediction(null);
      setDiagnosticMeta(null);
      setWebcamInferenceError(null);

      setSelectedModel(newModel);
      selectedModelRef.current = newModel;
      setUploadPrediction(null);

      // In static upload mode, if model is not ready, clear prediction
      const isNewModelReady = Boolean(health?.models?.[newModel]?.ready);
      isModelReadyRef.current = isNewModelReady;
      if (isNewModelReady && isCameraActiveRef.current && activeModeRef.current === 'webcam') {
        scheduleNextWebcamInference(120);
      }
    },
    [health?.models, selectedModel, setWebcamFrameUrlSafely, scheduleNextWebcamInference]
  );

  const handleConfidenceChange = useCallback(
    (newConf: number) => {
      setConfidence(newConf);
      confidenceRef.current = newConf;
      setLatestPrediction(null);
      setWebcamFrameUrlSafely(null);
      setDiagnosticMeta(null);
      setUploadPrediction(null);
      uploadSessionRef.current += 1;
      uploadAbortRef.current?.abort();
      uploadAbortRef.current = null;
      setIsUploadInferring(false);

      // Cancel in-flight frame for old confidence; next scheduled frame will pick up new confidence
      webcamInferenceSessionRef.current += 1;
      if (webcamAbortRef.current) {
        webcamAbortRef.current.abort();
        webcamAbortRef.current = null;
      }
      isInferringRef.current = false;
      setIsInferringWebcam(false);

      if (isCameraActiveRef.current && isModelReadyRef.current) {
        scheduleNextWebcamInference(120);
      }
    },
    [scheduleNextWebcamInference, setWebcamFrameUrlSafely]
  );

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
    async (fileToInfer: File) => {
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
      const isCurrentUpload = () => isMountedRef.current && !controller.signal.aborted && uploadSessionRef.current === uploadSession;

      try {
        const formData = new FormData();
        formData.append('file', fileToInfer);

        const currentModel = selectedModelRef.current;
        const currentConf = confidenceRef.current;

        const queryParams = new URLSearchParams({
          model: currentModel,
          confidence: currentConf.toString(),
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
          setUploadError(
            errJson.detail ||
              'Trọng số mô hình chưa được nạp vào máy chủ (HTTP 503).'
          );
          setUploadPrediction(null);
          return;
        }

        if (!response.ok) {
          const errJson = await response.json().catch(() => ({}));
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
    async (file: File) => {
      const fileSession = ++fileSessionRef.current;
      uploadSessionRef.current += 1;
      uploadAbortRef.current?.abort();
      uploadAbortRef.current = null;
      setIsUploadInferring(false);
      setUploadPrediction(null);
      setUploadError(null);

      // Validate file size (max 5MB)
      if (file.size > MAX_UPLOAD_SIZE_BYTES) {
        const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
        setUploadError(
          `Kích thước tệp (${sizeMb} MB) vượt quá giới hạn tối đa 5.0 MB.`
        );
        return;
      }

      // Validate image format & megapixels (max 12MP)
      try {
        const dims = await getImageDimensions(file);
        if (!isMountedRef.current || fileSession !== fileSessionRef.current || activeModeRef.current !== 'upload') return;
        const megapixels = (dims.width * dims.height) / 1_000_000;
        if (megapixels > MAX_UPLOAD_MEGAPIXELS) {
          setUploadError(
            `Độ phân giải ảnh (${megapixels.toFixed(
              1
            )} Megapixels: ${dims.width}×${dims.height}) vượt quá giới hạn tối đa 12 Megapixels.`
          );
          return;
        }

        setUploadDimensions(dims);
        setUploadedFile(file);

        // Safe URL creation
        const url = URL.createObjectURL(file);
        setUploadedImageUrlSafely(url);

        // If selected model is ready, run inference immediately
        if (isModelReadyRef.current) {
          runStaticImageInference(file);
        } else {
          setUploadPrediction(null);
        }
      } catch (err: unknown) {
        if (!isMountedRef.current || fileSession !== fileSessionRef.current) return;
        const error = err as Error;
        setUploadError(
          error.message || 'Tệp không phải là hình ảnh hợp lệ hoặc bị lỗi.'
        );
      }
    },
    [runStaticImageInference, setUploadedImageUrlSafely]
  );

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

      // Invalidate stream tokens
      cameraSessionRef.current += 1;
      webcamInferenceSessionRef.current += 1;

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
    if (filterClass === 'uncertain')
      return validDetections.filter((d) => d.classId === 2);
    return validDetections;
  }, [activePrediction, confidence, filterClass]);

  const currentHatCount = useMemo(() => {
    if (!activePrediction) return 0;
    if (activePrediction.detections) {
      return activePrediction.detections.filter(
        (d) => d.classId === 0 && d.confidence >= confidence
      ).length;
    }
    return activePrediction.counts?.hat ?? 0;
  }, [activePrediction, confidence]);

  const currentPersonCount = useMemo(() => {
    if (!activePrediction) return 0;
    if (activePrediction.detections) {
      return activePrediction.detections.filter(
        (d) => d.classId === 1 && d.confidence >= confidence
      ).length;
    }
    return activePrediction.counts?.person ?? 0;
  }, [activePrediction, confidence]);

  const currentUncertainCount = useMemo(() => {
    if (!activePrediction) return 0;
    if (activePrediction.detections) {
      return activePrediction.detections.filter(
        (d) => d.classId === 2 && d.confidence >= confidence
      ).length;
    }
    return activePrediction.counts?.uncertain ?? 0;
  }, [activePrediction, confidence]);

  const currentTotalCount = currentHatCount + currentPersonCount + currentUncertainCount;
  const currentLatencyMs = activePrediction?.latencyMs ?? null;

  const isVerified = Boolean(
    activePrediction?.verification?.method === 'clip' &&
    activePrediction?.verification?.ready === true
  );

  const verifierTooltip = isVerified
    ? 'Đã chạy bộ lọc, không bảo đảm mọi dự đoán đúng.'
    : (health?.verification?.ready ? 'Bộ lọc CLIP sẵn sàng' : 'Chưa chạy bộ lọc');

  /* ------------------------------------------------------------------------
     Render SVG Bounding Box Helper (Responsive Scale & No Clipping)
     ------------------------------------------------------------------------ */
  const renderSvgOverlay = (
    imageW: number,
    imageH: number,
    detections: DetectionBox[]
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
          const boxWidth = Math.max(0, x2 - x1);
          const boxHeight = Math.max(0, y2 - y1);
          const isHat = d.classId === 0;
          const isUncertain = d.classId === 2;

          // Class 0 (hat): Forest Emerald Green | Class 1 (person - no helmet): Safety Red | Class 2 (uncertain): Amber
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
          const badgeBg = isHat
            ? '#059669'
            : isUncertain
            ? '#d97706'
            : '#dc2626';

          let fullLabel: string;
          if (isUncertain) {
            fullLabel = 'Không xác định';
          } else if (isHat) {
            fullLabel = showScores
              ? `Mũ bảo hộ · YOLO ${Math.round(d.confidence * 100)}%`
              : 'Mũ bảo hộ';
          } else {
            fullLabel = showScores
              ? `Không mũ · YOLO ${Math.round(d.confidence * 100)}%`
              : 'Không mũ';
          }

          const charWidthEstimate = fontSize * 0.62;
          const badgeWidth =
            fullLabel.length * charWidthEstimate + badgePadX * 2;

          // Prevent label badge from clipping top and right edges
          const labelY =
            y1 >= badgeHeight + 2 ? y1 - badgeHeight : y1 + strokeWidth;
          const labelX = Math.min(
            Math.max(0, x1),
            Math.max(0, imageW - badgeWidth)
          );

          return (
            <g key={idx} className="detection-box-group">
              {/* Bounding box rectangle */}
              <rect
                x={x1}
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
          <div
            className={`ws-health-pill ${
              healthError
                ? 'ws-pill-danger'
                : isModelReady
                ? 'ws-pill-ready'
                : 'ws-pill-warning'
            }`}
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
                ? `Sẵn sàng · ${selectedModel.toUpperCase()}${
                    selectedModelHealth?.device === 'cpu' ? ' (CPU)' : ''
                  }`
                : healthError
                ? 'Mất kết nối backend'
                : 'Chưa có trọng số'}
            </span>
          </div>

          <button
            type="button"
            className="ws-btn ws-btn-ghost ws-btn-icon"
            onClick={() => void fetchHealthStatus(true)}
            disabled={isCheckingHealth}
            title="Kiểm tra lại kết nối"
            aria-label="Kiểm tra lại kết nối"
          >
            <RefreshCw size={13} className={isCheckingHealth ? 'ws-spinner' : ''} />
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
          {/* Source Tabs: Camera | Ảnh | Video */}
          <div className="ws-tab-group" role="tablist" aria-label="Nguồn nhận diện">
            <button
              type="button"
              role="tab"
              aria-selected={activeMode === 'webcam'}
              className={`ws-tab-btn ${activeMode === 'webcam' ? 'is-active' : ''}`}
              onClick={() => {
                if (activeMode !== 'webcam') handleModeSwitch('webcam');
                onSourceChange?.('camera');
              }}
            >
              <Camera size={14} aria-hidden="true" />
              <span>Camera</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeMode === 'upload'}
              className={`ws-tab-btn ${activeMode === 'upload' ? 'is-active' : ''}`}
              onClick={() => {
                if (activeMode !== 'upload') handleModeSwitch('upload');
                onSourceChange?.('image');
              }}
            >
              <UploadCloud size={14} aria-hidden="true" />
              <span>Ảnh</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={false}
              className="ws-tab-btn"
              onClick={() => onSourceChange?.('video')}
            >
              <Video size={14} aria-hidden="true" />
              <span>Video</span>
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
              >
                <Upload size={14} aria-hidden="true" />
                <span>{uploadedFile ? 'Đổi ảnh' : 'Chọn ảnh'}</span>
              </button>
            </div>
          )}
        </div>

        {/* Right: Parameters & Disclosed Controls */}
        <div className="ws-toolbar-right">
          {/* Model Selector */}
          <div className="ws-control-unit">
            <label className="ws-control-label">Mô hình:</label>
            <div className="ws-pill-toggle" role="radiogroup" aria-label="Chọn mô hình">
              <button
                type="button"
                role="radio"
                aria-checked={selectedModel === 'yolov8'}
                className={`ws-pill-option ${selectedModel === 'yolov8' ? 'is-active' : ''}`}
                onClick={() => handleModelChange('yolov8')}
              >
                YOLOv8
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={selectedModel === 'yolo11'}
                className={`ws-pill-option ${selectedModel === 'yolo11' ? 'is-active' : ''}`}
                onClick={() => handleModelChange('yolo11')}
              >
                YOLO11
              </button>
            </div>
          </div>

          {/* Confidence Slider */}
          <div className="ws-control-unit">
            <div className="ws-control-label-row">
              <label htmlFor="ws-conf-slider" className="ws-control-label">
                Độ tin cậy:
              </label>
              <span className="ws-conf-val">{confidence.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.10"
              max="0.90"
              step="0.05"
              value={confidence}
              onChange={(e) => handleConfidenceChange(parseFloat(e.target.value))}
              className="ws-slider"
              id="ws-conf-slider"
              aria-label="Ngưỡng tin cậy"
              aria-valuemin={0.1}
              aria-valuemax={0.9}
              aria-valuenow={confidence}
            />
          </div>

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
            <span>Cấu hình mô hình vừa thay đổi. Hãy suy luận lại ảnh hiện tại.</span>
          </div>
          <button
            className="ws-btn ws-btn-sm ws-btn-primary"
            onClick={() => runStaticImageInference(uploadedFile)}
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
        <div className="ws-dual-camera-grid">
          {/* Panel 1: Live Webcam Stream (Left) */}
          <section
            className="ws-dual-panel ws-dual-panel-live"
            aria-label="Luồng camera trực tiếp"
          >
            <header className="ws-dual-panel-header">
              <div className="ws-dual-panel-title-group">
                <h2 className="ws-dual-panel-title">Camera trực tiếp</h2>
                {isCameraActive && videoResolution && (
                  <span className="ws-dual-res-badge">
                    {videoResolution.width}×{videoResolution.height}
                  </span>
                )}
              </div>
              <div className="ws-dual-panel-status">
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
                style={{ display: isCameraActive ? 'block' : 'none' }}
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
                <h2 className="ws-dual-panel-title">Kết quả nhận diện</h2>
                {latestFrameUrl && latestPrediction && (
                  <button
                    type="button"
                    className="ws-btn ws-btn-sm ws-btn-outline"
                    onClick={handleSaveDiagnosticSample}
                    title="Lưu mẫu lỗi: Tải ảnh gốc và siêu dữ liệu JSON"
                    aria-label="Lưu mẫu lỗi - Tải ảnh gốc và siêu dữ liệu JSON"
                  >
                    <Download size={12} aria-hidden="true" />
                    <span>Lưu mẫu lỗi</span>
                  </button>
                )}
              </div>
              <div className="ws-dual-panel-status">
                {isCameraActive ? (
                  isInferringWebcam ? (
                    <span className="ws-status-tag is-busy">
                      <RefreshCw size={11} className="ws-spinner" />
                      <span>Đang tính toán</span>
                    </span>
                  ) : latestPrediction ? (
                    <span className="ws-status-tag is-ok">
                      <span>Đã nhận diện</span>
                    </span>
                  ) : !isModelReady ? (
                    <span className="ws-status-tag is-warning">
                      <span>Mô hình chưa nạp</span>
                    </span>
                  ) : (
                    <span className="ws-status-tag is-idle">
                      <span>Chờ khung hình</span>
                    </span>
                  )
                ) : (
                  <span className="ws-status-tag is-idle">
                    <span>Sẵn sàng</span>
                  </span>
                )}
              </div>
            </header>

            <div className="ws-viewport ws-dual-viewport">
              {latestFrameUrl && latestPrediction ? (
                <div className="analyzed-frame-box">
                  <div
                    className="analyzed-stage-inner"
                    style={{
                      aspectRatio: `${latestPrediction.width} / ${latestPrediction.height}`,
                    }}
                  >
                    <img
                      src={latestFrameUrl}
                      alt="Khung hình nhận diện gần nhất"
                      className="analyzed-img"
                    />
                    {renderSvgOverlay(
                      latestPrediction.width,
                      latestPrediction.height,
                      filteredDetections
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
        </div>      ) : (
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
            }}
          />

          <div className="ws-viewport">
            {uploadedImageUrl ? (
              uploadPrediction && uploadDimensions ? (
                <div className="analyzed-frame-box">
                  <div
                    className="analyzed-stage-inner"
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
                      <RefreshCw size={24} className="ws-spinner" />
                      <span>Đang xử lý suy luận...</span>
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
                aria-label="Kéo thả hoặc nhấn để chọn ảnh thử nghiệm"
              >
                <div className="ws-stage-empty-icon">
                  <Upload size={28} aria-hidden="true" />
                </div>
                <div className="ws-stage-empty-title">
                  Kéo thả hoặc nhấn để chọn ảnh kiểm tra
                </div>
                <div className="ws-stage-empty-sub">
                  Hỗ trợ định dạng JPG, PNG, WebP · Dung lượng tối đa 5 MB · Tối đa 12 Megapixels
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
                  <span>Chọn ảnh từ máy</span>
                </button>
              </div>
            )}

            {/* Top right status tag inside viewport */}
            {uploadedImageUrl && (
              <div className="ws-stage-tag-badge">
                {isUploadInferring ? (
                  <span className="ws-status-tag is-busy">
                    <RefreshCw size={10} className="ws-spinner" />
                    <span>Đang suy luận</span>
                  </span>
                ) : uploadPrediction ? (
                  <span className="ws-status-tag is-ok">
                    <span>Hoàn tất</span>
                  </span>
                ) : null}
              </div>
            )}
          </div>
        </div>
      )}

      {/* --------------------------------------------------------------------
         5. Compact Per-Frame Counts Strip Below Canvas
         -------------------------------------------------------------------- */}
      <div className="ws-counts-bar">
        {/* Detection Class Pills */}
        <div className="ws-counts-group">
          {/* Hat (Class 0) Semantic Green */}
          <div className="ws-count-pill ws-count-hat" title="Vùng đầu có đội mũ bảo hộ">
            <HardHat size={14} className="ws-count-icon" />
            <span className="ws-count-label">Mũ bảo hộ:</span>
            <span className="ws-count-number">
              {activePrediction ? currentHatCount : '—'}
            </span>
          </div>

          {/* Person / Without Helmet (Class 1) Semantic Red */}
          <div className="ws-count-pill ws-count-person" title="Vùng đầu người không đội mũ bảo hộ">
            <UserX size={14} className="ws-count-icon" />
            <span className="ws-count-label">Không mũ:</span>
            <span className="ws-count-number">
              {activePrediction ? currentPersonCount : '—'}
            </span>
          </div>

          {/* Uncertain (Class 2) Amber */}
          <div
            className="ws-count-pill ws-count-uncertain"
            style={{
              background: 'var(--ochre-light, #fef3c7)',
              border: '1px solid var(--ochre-border, #fde68a)',
              color: 'var(--ochre-text, #92400e)',
            }}
            title="Số lượng phát hiện không xác định"
          >
            <AlertTriangle size={14} className="ws-count-icon" />
            <span className="ws-count-label">Không xác định:</span>
            <span className="ws-count-number">
              {activePrediction ? currentUncertainCount : '—'}
            </span>
          </div>

          {/* Total Detections */}
          <div className="ws-count-pill ws-count-total">
            <span className="ws-count-label">Tổng phát hiện:</span>
            <span className="ws-count-number">
              {activePrediction ? currentTotalCount : '—'}
            </span>
          </div>
        </div>

        {/* Center Class Filter Buttons */}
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
            Mũ ({currentHatCount})
          </button>
          <button
            type="button"
            className={`ws-filter-btn ${filterClass === 'person' ? 'is-active' : ''}`}
            onClick={() => setFilterClass('person')}
          >
            Không mũ ({currentPersonCount})
          </button>
          <button
            type="button"
            className={`ws-filter-btn ${filterClass === 'uncertain' ? 'is-active' : ''}`}
            onClick={() => setFilterClass('uncertain')}
          >
            Không xác định ({currentUncertainCount})
          </button>
        </div>

        {/* Right Info: Verifier Status, Real Backend Latency & Snapshot Dimensions */}
        <div className="ws-latency-dock">
          {/* Small clear verifier status */}
          <div
            className="ws-verifier-status"
            title={verifierTooltip}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 5,
              fontSize: 12,
              fontWeight: 500,
              padding: '2px 8px',
              borderRadius: 4,
              background: isVerified ? '#f0fdf4' : '#fffbeb',
              border: `1px solid ${isVerified ? '#bbf7d0' : '#fde68a'}`,
              color: isVerified ? '#166534' : '#92400e',
            }}
          >
            <span
              style={{
                width: 6,
                height: 6,
                borderRadius: '50%',
                backgroundColor: isVerified ? '#16a34a' : '#d97706',
                flexShrink: 0,
              }}
              aria-hidden="true"
            />
            <span>{isVerified ? 'Bộ lọc CLIP' : 'Chưa chạy bộ lọc'}</span>
          </div>

          <div className="ws-latency-item" title="Thời gian xử lý tại backend">
            <Clock size={12} />
            <span>{currentLatencyMs !== null ? `${currentLatencyMs} ms` : '— ms'}</span>
          </div>

          <div className="ws-res-item">
            <span>
              {activeMode === 'webcam'
                ? latestPrediction
                  ? `${latestPrediction.width}×${latestPrediction.height} px`
                  : videoResolution
                  ? `${videoResolution.width}×${videoResolution.height} px`
                  : '—'
                : uploadDimensions
                ? `${uploadDimensions.width}×${uploadDimensions.height} px`
                : '—'}
            </span>
            {lastInferenceTime && activeMode === 'webcam' && (
              <span className="ws-timestamp">
                ({lastInferenceTime.toLocaleTimeString('vi-VN')})
              </span>
            )}
          </div>

          {/* Upload re-infer action button if in upload mode */}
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

      {/* Compact visible explanation when uncertain detections exist */}
      {currentUncertainCount > 0 && (
        <div
          className="ws-uncertain-explanation"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            padding: '6px 12px',
            fontSize: 12,
            color: '#92400e',
            background: '#fffbeb',
            border: '1px solid #fde68a',
            borderRadius: 6,
            margin: '6px 0',
          }}
        >
          <AlertTriangle size={14} aria-hidden="true" style={{ flexShrink: 0 }} />
          <span>Không xác định: chưa đủ bằng chứng để kết luận có hoặc không có mũ.</span>
        </div>
      )}

      {/* --------------------------------------------------------------------
         6. Academic Caveats & Conventions (Progressive Disclosure)
         -------------------------------------------------------------------- */}
      <details className="ws-academic-disclosure">
        <summary className="ws-academic-summary">
          <span>Quy ước phân lớp SHWD & Lưu ý học thuật</span>
        </summary>
        <div className="ws-academic-content">
          <div className="ws-academic-grid">
            <div className="ws-academic-item">
              <strong>Định nghĩa lớp gán nhãn:</strong>
              <p>
                Lớp 0 (<em>hat</em>) tương ứng vùng đầu có đội mũ bảo hộ; Lớp 1 (<em>person</em>)
                tương ứng vùng đầu người <strong>không</strong> đội mũ bảo hộ. Mô hình chỉ phát hiện
                phần đầu, không định vị toàn bộ cơ thể người.
              </p>
            </div>
            <div className="ws-academic-item">
              <strong>Hiện tượng dịch chuyển miền (Domain Shift):</strong>
              <p>
                Tập dữ liệu SHWD (7.542 ảnh) được ghi hình tại hiện trường công trường xây dựng với góc
                nhìn xa hoặc từ trên cao. Khi đưa khuôn mặt lại gần webcam ở khoảng cách ngắn, đặc trưng
                hình ảnh có thể khác biệt so với phân phối dữ liệu huấn luyện.
              </p>
            </div>
            <div className="ws-academic-item">
              <strong>Số lượng tức thời:</strong>
              <p>
                Chỉ số hiển thị phản ánh số lượng đối tượng được phát hiện trong khung hình đơn lẻ hiện
                tại, không thực hiện theo dõi (tracking) hay cộng dồn định danh người qua thời gian.
              </p>
            </div>
          </div>
        </div>
      </details>
    </div>
  );
};

export default CameraScreen;
