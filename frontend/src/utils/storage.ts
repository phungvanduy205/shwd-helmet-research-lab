import { ImportedRun } from '../types/experiments';
import { validateImportPayload } from './validation';

const STORAGE_KEY = 'shwd_imported_runs_v1';

export function loadStoredRuns(): ImportedRun[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      console.warn('Dữ liệu localStorage không phải mảng, khởi tạo lại.');
      return [];
    }
    if (parsed.length === 0) return [];
    const result = validateImportPayload(JSON.stringify({ version: 1, runs: parsed }));
    if (!result.isValid) return [];
    return result.runs.map((run, index) => ({
      ...run,
      importedAt: typeof parsed[index]?.importedAt === 'string' ? parsed[index].importedAt : run.importedAt,
    }));
  } catch (err) {
    console.warn('Không thể đọc kết quả đã lưu, bắt đầu với danh sách rỗng.', err);
    return [];
  }
}

export function saveStoredRuns(runs: ImportedRun[]): boolean {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(runs));
    return true;
  } catch (err) {
    console.error('Lỗi khi lưu vào localStorage:', err);
    return false;
  }
}

export function clearStoredRuns(): boolean {
  try {
    localStorage.removeItem(STORAGE_KEY);
    return true;
  } catch (err) {
    console.error('Lỗi khi xóa localStorage:', err);
    return false;
  }
}

export function deleteStoredRun(runId: string): ImportedRun[] {
  const current = loadStoredRuns();
  const updated = current.filter(r => r.id !== runId);
  saveStoredRuns(updated);
  return updated;
}
