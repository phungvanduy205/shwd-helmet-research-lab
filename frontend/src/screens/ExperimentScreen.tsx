import { GitCompare } from 'lucide-react';
import React from 'react';
import { ImportedRun } from '../types/experiments';

interface ExperimentScreenProps {
  importedRuns?: ImportedRun[];
  serverRuns?: ImportedRun[];
  onUpdateRuns?: (runs: ImportedRun[]) => void;
  onNavigateToComparison: () => void;
  localResults?: React.ReactNode;
}

export const ExperimentScreen: React.FC<ExperimentScreenProps> = ({
  onNavigateToComparison,
  localResults,
}) => {
  return (
    <div className="rs-container">
      <header className="rs-header">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14 }}>
          <div>
            <h1 className="rs-title">Thực nghiệm mô hình</h1>
            <p className="rs-subtitle">
              Kết quả huấn luyện 100 epoch trên tập SHWD, đường cong học và lịch sử từng epoch.
            </p>
          </div>
          <button className="btn btn-sm" onClick={onNavigateToComparison}>
            <GitCompare size={15} />
            <span>Xem bảng so sánh</span>
          </button>
        </div>
      </header>

      {localResults}
    </div>
  );
};

export default ExperimentScreen;
