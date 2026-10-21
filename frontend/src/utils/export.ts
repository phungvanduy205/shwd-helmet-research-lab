import { ImportedRun,ProposedConfig } from '../types/experiments';

export function downloadJsonFile(filename: string, data: unknown): void {
  const jsonStr = JSON.stringify(data, null, 2);
  const blob = new Blob([jsonStr], { type: 'application/json;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', filename);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function downloadCsvFile(filename: string, content: string): void {
  // UTF-8 BOM for Excel Vietnamese compatibility
  const blob = new Blob(['﻿' + content], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', filename);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function exportConfigToJson(config: ProposedConfig): void {
  const payload = {
    exportMetadata: {
      generatedBy: 'SHWD Helmet Research Lab',
      date: new Date().toISOString(),
      note: 'Cấu hình tham số dự kiến cho huấn luyện Ultralytics YOLO trên tập dữ liệu SHWD',
    },
    trainingConfig: {
      model: config.model,
      variant: config.variant,
      modelWeights: `${config.model.toLowerCase()}${config.variant}.pt`,
      epochs: config.epochs,
      imgsz: config.imgsz,
      batch: config.batch,
      seed: config.seed,
      optimizer: config.optimizer,
      lr0: config.lr0,
      lrf: config.lrf,
      momentum: config.momentum,
      weight_decay: config.weight_decay,
      warmup_epochs: config.warmup_epochs,
      box: config.box,
      cls: config.cls,
      dfl: config.dfl,
      data: 'shwd_yolo_v1/data.yaml',
      notes: config.notes,
    },
  };
  const filename = `proposed_config_${config.model.toLowerCase()}${config.variant}_${config.imgsz}px.json`;
  downloadJsonFile(filename, payload);
}

export function downloadSampleSchema(): void {
  const template = {
    $schemaComment: "Schema kết quả thực nghiệm chuẩn cho SHWD Helmet Research Lab. Chỉ số chưa đo ghi rõ null.",
    version: 1,
    runs: [
      {
        id: "run-yolov8s-val-example",
        model: "YOLOv8",
        variant: "s",
        split: "val",
        imgsz: 640,
        hardware: "NVIDIA GeForce RTX 3060 12GB",
        batch: 16,
        timingMethod: "PyTorch CUDA Event (Inference + NMS)",
        metrics: {
          precision: null,
          recall: null,
          map50: null,
          map5095: null,
          fps: null,
          latencyMs: null
        },
        perClass: {
          hat: {
            precision: null,
            recall: null,
            map50: null,
            map5095: null
          },
          person: {
            precision: null,
            recall: null,
            map50: null,
            map5095: null
          }
        },
        history: [
          {
            epoch: 1,
            trainLoss: null,
            valLoss: null,
            map50: null
          }
        ]
      },
      {
        id: "run-yolo11s-val-example",
        model: "YOLO11",
        variant: "s",
        split: "val",
        imgsz: 640,
        hardware: "NVIDIA GeForce RTX 3060 12GB",
        batch: 16,
        timingMethod: "PyTorch CUDA Event (Inference + NMS)",
        metrics: {
          precision: null,
          recall: null,
          map50: null,
          map5095: null,
          fps: null,
          latencyMs: null
        },
        perClass: {
          hat: {
            precision: null,
            recall: null,
            map50: null,
            map5095: null
          },
          person: {
            precision: null,
            recall: null,
            map50: null,
            map5095: null
          }
        },
        history: [
          {
            epoch: 1,
            trainLoss: null,
            valLoss: null,
            map50: null
          }
        ]
      }
    ]
  };
  downloadJsonFile("shwd_metrics_schema_template.json", template);
}

export function exportComparisonToCsv(
  yolo8Run: ImportedRun | null,
  yolo11Run: ImportedRun | null,
  split: string,
  variant: string
): void {
  const headers = [
    'Model',
    'Variant',
    'Split',
    'Image Size (px)',
    'Hardware',
    'Batch',
    'Timing Method',
    'Precision',
    'Recall',
    'mAP@0.50',
    'mAP@0.50:0.95',
    'FPS (frames/s)',
    'Latency (ms)',
    'Hat mAP50',
    'Person mAP50'
  ];

  function formatValue(v: number | null | undefined): string {
    if (v === null || v === undefined) return '';
    return typeof v === 'number' ? v.toString() : String(v);
  }

  function runToRow(modelName: string, run: ImportedRun | null): string[] {
    if (!run) {
      return [modelName, variant, split, '', '', '', '', '', '', '', '', '', '', '', ''];
    }
    return [
      `"${run.model}"`,
      `"${run.variant}"`,
      `"${run.split}"`,
      run.imgsz.toString(),
      `"${run.hardware.replace(/"/g, '""')}"`,
      run.batch.toString(),
      `"${run.timingMethod.replace(/"/g, '""')}"`,
      formatValue(run.metrics.precision),
      formatValue(run.metrics.recall),
      formatValue(run.metrics.map50),
      formatValue(run.metrics.map5095),
      formatValue(run.metrics.fps),
      formatValue(run.metrics.latencyMs),
      formatValue(run.perClass?.hat?.map50),
      formatValue(run.perClass?.person?.map50),
    ];
  }

  const csvRows = [
    headers.join(','),
    runToRow('YOLOv8', yolo8Run).join(','),
    runToRow('YOLO11', yolo11Run).join(','),
  ];

  const filename = `shwd_comparison_${split}_${variant}.csv`;
  downloadCsvFile(filename, csvRows.join('\r\n'));
}
