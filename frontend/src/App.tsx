import React, { Suspense, useEffect, useState } from 'react';
import { Navigation, NavTab } from './components/Navigation';
import { CameraScreen } from './screens/CameraScreen';
import { ImportedRun } from './types/experiments';
import { loadStoredRuns } from './utils/storage';
import { validateImportPayload } from './utils/validation';
import { LocalExperiments, LocalExperimentState } from './components/LocalExperiments';
import { TrainingProgress } from './components/TrainingProgress';
import { InteractionFeedback } from './components/InteractionFeedback';
// Lazy load inactive research screens and VideoScreen for high app load performance
const VideoScreen = React.lazy(() =>
  import('./screens/VideoScreen').then(m => ({ default: m.VideoScreen }))
);
const ComparisonScreen = React.lazy(() =>
  import('./screens/ComparisonScreen').then(m => ({ default: m.ComparisonScreen }))
);
const DatasetScreen = React.lazy(() =>
  import('./screens/DatasetScreen').then(m => ({ default: m.DatasetScreen }))
);
const ExperimentScreen = React.lazy(() =>
  import('./screens/ExperimentScreen').then(m => ({ default: m.ExperimentScreen }))
);
const MethodologyScreen = React.lazy(() =>
  import('./screens/MethodologyScreen').then(m => ({ default: m.MethodologyScreen }))
);
const OverviewScreen = React.lazy(() =>
  import('./screens/OverviewScreen').then(m => ({ default: m.OverviewScreen }))
);

export type DetectionSource = 'camera' | 'image' | 'video';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavTab>('overview');
  const [mobileOpen, setMobileOpen] = useState(false);
  const [detectionSource, setDetectionSource] = useState<DetectionSource>('camera');
  const [importedRuns, setImportedRuns] = useState<ImportedRun[]>([]);
  const [localRuns, setLocalRuns] = useState<ImportedRun[]>([]);
  const [localState, setLocalState] = useState<LocalExperimentState | null>(null);
  const [localError, setLocalError] = useState('');
  const [initialLoading, setInitialLoading] = useState(true);
  const allRuns = [...importedRuns.filter(run => !localRuns.some(local => local.id === run.id)), ...localRuns];

  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    let controller: AbortController;
    const refresh = async () => {
      controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 8000);
      try {
        const response = await fetch('/api/experiments', { signal: controller.signal, cache: 'no-store' });
        if (!response.ok) throw new Error('Chưa đọc được tiến độ từ backend.');
        const data = await response.json();
        const validated = data.runs?.length ? validateImportPayload(JSON.stringify({ version: 1, runs: data.runs })) : null;
        if (validated && !validated.isValid) throw new Error('Tệp kết quả tại máy không đúng định dạng.');
        if (!stopped) {
          setLocalState(data);
          setLocalRuns(validated?.isValid ? validated.runs : []);
          setLocalError('');
        }
      } catch {
        if (!stopped) setLocalError('Chưa kết nối tiến độ huấn luyện. Kiểm tra backend tại cổng 8000.');
      } finally {
        window.clearTimeout(timeout);
        if (!stopped) {
          setInitialLoading(false);
          timer = setTimeout(refresh, 3000);
        }
      }
    };
    void refresh();
    return () => { stopped = true; clearTimeout(timer); controller?.abort(); };
  }, []);

  // Load persisted runs on startup
  useEffect(() => {
    const runs = loadStoredRuns();
    setImportedRuns(runs);
  }, []);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [activeTab]);

  return (
    <div className="app-container">
      <InteractionFeedback />
      {/* Compact Horizontal Top Navigation */}
      <Navigation
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        mobileOpen={mobileOpen}
        setMobileOpen={setMobileOpen}
        importedRunsCount={allRuns.length}
      />

      {/* Main Content Area */}
      <main className="main-content">
        <div
          key={activeTab}
          className="content-body screen-transition"
          data-screen={activeTab}
        >
          {activeTab === 'camera' && (
            <>
              {detectionSource === 'video' ? (
                <Suspense fallback={<div className="ws-screen-fallback">Đang nạp mô-đun Video...</div>}>
                  <VideoScreen onSourceChange={setDetectionSource} />
                </Suspense>
              ) : (
                <CameraScreen
                  sourceMode={detectionSource}
                  onSourceChange={setDetectionSource}
                />
              )}

              <LocalExperiments
                state={localState}
                runs={localRuns}
                error={localError}
                detailed={false}
                onShowDetails={() => setActiveTab('experiments')}
                initialLoading={initialLoading}
              />
            </>
          )}

          {activeTab === 'overview' && (
            <Suspense fallback={<div className="ws-screen-fallback">Đang nạp Tổng quan...</div>}>
              {initialLoading && !localState && !localError && (
                <TrainingProgress mode="placeholder" />
              )}
              {localState?.training?.available && (
                <TrainingProgress
                  training={localState.training}
                  isPollingError={Boolean(localError)}
                  mode="compact"
                  onNavigateToExperiments={() => setActiveTab('experiments')}
                />
              )}
              <OverviewScreen
                onNavigateToCamera={() => { setDetectionSource("camera"); setActiveTab("camera"); }}
                onNavigateToDataset={() => setActiveTab('dataset')}
                onNavigateToExperiments={() => setActiveTab('experiments')}
                onNavigateToMethodology={() => setActiveTab('methodology')}
              />
            </Suspense>
          )}

          {activeTab === 'dataset' && (
            <Suspense fallback={<div className="ws-screen-fallback">Đang nạp Dữ liệu...</div>}>
              <DatasetScreen />
            </Suspense>
          )}

          {activeTab === 'experiments' && (
            <Suspense fallback={<div className="ws-screen-fallback">Đang nạp Thực nghiệm...</div>}>
              <ExperimentScreen
                importedRuns={importedRuns}
                serverRuns={localRuns}
                onUpdateRuns={setImportedRuns}
                onNavigateToComparison={() => setActiveTab('comparison')}
                localResults={
                  <LocalExperiments
                    state={localState}
                    runs={localRuns}
                    error={localError}
                    detailed={true}
                    initialLoading={initialLoading}
                  />
                }
              />
            </Suspense>
          )}

          {activeTab === 'comparison' && (
            <Suspense fallback={<div className="ws-screen-fallback">Đang nạp So sánh...</div>}>
              <ComparisonScreen
                importedRuns={allRuns}
                onNavigateToExperiments={() => setActiveTab('experiments')}
              />
            </Suspense>
          )}

          {activeTab === 'methodology' && (
            <Suspense fallback={<div className="ws-screen-fallback">Đang nạp Phương pháp...</div>}>
              <MethodologyScreen />
            </Suspense>
          )}
        </div>
      </main>
    </div>
  );
};

export default App;


