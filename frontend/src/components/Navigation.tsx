import {
  BookOpen,
  Camera,
  Database,
  GitCompare,
  HardHat,
  LayoutDashboard,
  Menu,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import React, { useEffect, useRef } from 'react';
import { DATASET_TOTALS } from '../constants/datasetData';

export type NavTab = 'camera' | 'dataset' | 'experiments' | 'comparison' | 'overview' | 'methodology';

interface NavigationProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  mobileOpen: boolean;
  setMobileOpen: (open: boolean) => void;
  importedRunsCount: number;
}

export const Navigation: React.FC<NavigationProps> = ({
  activeTab,
  onSelectTab,
  mobileOpen,
  setMobileOpen,
  importedRunsCount,
}) => {
  const drawerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!mobileOpen) return;
    const previousFocus = document.activeElement as HTMLElement | null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    drawerRef.current?.querySelector<HTMLButtonElement>('button')?.focus();
    const trapFocus = (event: KeyboardEvent) => {
      if (event.key !== 'Tab') return;
      const buttons = drawerRef.current?.querySelectorAll<HTMLButtonElement>('button');
      if (!buttons?.length) return;
      const first = buttons[0];
      const last = buttons[buttons.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener('keydown', trapFocus);
    return () => {
      document.body.style.overflow = previousOverflow;
      document.removeEventListener('keydown', trapFocus);
      previousFocus?.focus();
    };
  }, [mobileOpen]);

  // Close mobile drawer on Escape
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMobileOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [setMobileOpen]);

  const handleSelect = (tab: NavTab) => {
    onSelectTab(tab);
    setMobileOpen(false);
  };

  const statusText = importedRunsCount > 0
    ? `${importedRunsCount} lượt đo cục bộ`
    : `${DATASET_TOTALS.images.toLocaleString('vi-VN')} ảnh SHWD`;

  return (
    <header className="lab-header">
      <div className="lab-header-inner">
        {/* Brand Stamp */}
        <button
          className="lab-brand"
          onClick={() => handleSelect('overview')}
          aria-label="Về màn hình tổng quan nghiên cứu SHWD"
        >
          <div className="lab-brand-icon">
            <HardHat size={18} strokeWidth={2.2} />
          </div>
          <div className="lab-brand-copy">
            <span className="lab-brand-text">SHWD LAB</span>
            <span className="lab-brand-sub">YOLOv8 &middot; YOLO11</span>
          </div>
        </button>

        {/* Desktop Direct 6-Tab Navigation (Keep classes & exact order for tests) */}
        <nav className="lab-nav" aria-label="Điều hướng chính nghiên cứu">
          <button
            className={`lab-nav-item ${activeTab === 'overview' ? 'active' : ''}`}
            onClick={() => handleSelect('overview')}
            aria-current={activeTab === 'overview' ? 'page' : undefined}
          >
            <LayoutDashboard size={16} />
            <span>Tổng quan</span>
          </button>

          <button
            className={`lab-nav-item ${activeTab === 'camera' ? 'active' : ''}`}
            onClick={() => handleSelect('camera')}
            aria-current={activeTab === 'camera' ? 'page' : undefined}
          >
            <Camera size={16} />
            <span>Nhận diện</span>
          </button>

          <button
            className={`lab-nav-item ${activeTab === 'dataset' ? 'active' : ''}`}
            onClick={() => handleSelect('dataset')}
            aria-current={activeTab === 'dataset' ? 'page' : undefined}
          >
            <Database size={16} />
            <span>Dữ liệu</span>
          </button>

          <button
            className={`lab-nav-item ${activeTab === 'experiments' ? 'active' : ''}`}
            onClick={() => handleSelect('experiments')}
            aria-current={activeTab === 'experiments' ? 'page' : undefined}
          >
            <SlidersHorizontal size={16} />
            <span>Thực nghiệm</span>
            {importedRunsCount > 0 && (
              <span className="lab-nav-badge">{importedRunsCount}</span>
            )}
          </button>

          <button
            className={`lab-nav-item ${activeTab === 'comparison' ? 'active' : ''}`}
            onClick={() => handleSelect('comparison')}
            aria-current={activeTab === 'comparison' ? 'page' : undefined}
          >
            <GitCompare size={16} />
            <span>So sánh</span>
          </button>

          <button
            className={`lab-nav-item ${activeTab === 'methodology' ? 'active' : ''}`}
            onClick={() => handleSelect('methodology')}
            aria-current={activeTab === 'methodology' ? 'page' : undefined}
          >
            <BookOpen size={16} />
            <span>Phương pháp</span>
          </button>
        </nav>

        {/* Header Utilities Right */}
        <div className="lab-header-right">
          <span className="header-status-pill" title="Trạng thái tập dữ liệu và thực nghiệm">
            <span>{statusText}</span>
          </span>

          {/* Mobile Hamburger Button */}
          <button
            className="mobile-menu-btn"
            onClick={() => setMobileOpen(!mobileOpen)}
            aria-label={mobileOpen ? 'Đóng menu' : 'Mở menu điều hướng'}
            aria-expanded={mobileOpen}
          >
            {mobileOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <>
          <div className="mobile-drawer-overlay" onClick={() => setMobileOpen(false)} />
          <div ref={drawerRef} className="mobile-drawer" role="dialog" aria-modal="true" aria-label="Menu điều hướng phòng nghiên cứu">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <HardHat size={18} color="var(--accent-primary)" />
                <span style={{ fontWeight: 700, fontSize: 14, color: 'var(--text-main)', letterSpacing: '0.02em' }}>
                  SHWD LAB
                </span>
              </div>
              <button className="btn btn-sm" onClick={() => setMobileOpen(false)} aria-label="Đóng menu điều hướng">
                <X size={15} /> <span>Đóng</span>
              </button>
            </div>

            <div className="mobile-drawer-section-title">Không gian nghiên cứu</div>
            <button
              className={`mobile-drawer-link ${activeTab === 'overview' ? 'active' : ''}`}
              onClick={() => handleSelect('overview')}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <LayoutDashboard size={16} />
                <span>Tổng quan</span>
              </div>
            </button>

            <button
              className={`mobile-drawer-link ${activeTab === 'camera' ? 'active' : ''}`}
              onClick={() => handleSelect('camera')}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Camera size={16} />
                <span>Nhận diện trực tiếp</span>
              </div>
            </button>

            <button
              className={`mobile-drawer-link ${activeTab === 'dataset' ? 'active' : ''}`}
              onClick={() => handleSelect('dataset')}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Database size={16} />
                <span>Dữ liệu SHWD</span>
              </div>
            </button>

            <button
              className={`mobile-drawer-link ${activeTab === 'experiments' ? 'active' : ''}`}
              onClick={() => handleSelect('experiments')}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <SlidersHorizontal size={16} />
                <span>Thực nghiệm mô hình</span>
              </div>
              {importedRunsCount > 0 && (
                <span className="badge badge-amber">{importedRunsCount}</span>
              )}
            </button>

            <button
              className={`mobile-drawer-link ${activeTab === 'comparison' ? 'active' : ''}`}
              onClick={() => handleSelect('comparison')}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <GitCompare size={16} />
                <span>So sánh YOLOv8 &middot; YOLO11</span>
              </div>
            </button>

            <button
              className={`mobile-drawer-link ${activeTab === 'methodology' ? 'active' : ''}`}
              onClick={() => handleSelect('methodology')}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <BookOpen size={16} />
                <span>Phương pháp &amp; IoU</span>
              </div>
            </button>

            <div className="mobile-drawer-footer">
              <div style={{ fontWeight: 600 }}>Tập SHWD: {DATASET_TOTALS.images.toLocaleString('vi-VN')} ảnh &middot; {DATASET_TOTALS.totalObjects.toLocaleString('vi-VN')} nhãn</div>
              <div style={{ color: 'var(--text-faint)', marginTop: 4 }}>Phùng Văn Duy &amp; Triệu Tiến Đạt &middot; Phòng thí nghiệm Thị giác máy tính</div>
            </div>
          </div>
        </>
      )}
    </header>
  );
};
