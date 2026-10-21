import { ArrowRight,FileText,LucideIcon } from 'lucide-react';
import React from 'react';

interface EmptyStateProps {
  icon?: LucideIcon;
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
  badge?: string;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  icon: Icon = FileText,
  title,
  description,
  actionLabel,
  onAction,
  badge = 'Chưa đo đạc',
}) => {
  return (
    <div
      style={{
        padding: '36px 24px',
        textAlign: 'center',
        backgroundColor: 'var(--bg-card-subtle)',
        border: '1px dashed var(--border-strong)',
        borderRadius: 'var(--radius-lg)',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 12,
      }}
    >
      <div
        style={{
          width: 44,
          height: 44,
          borderRadius: '50%',
          backgroundColor: 'var(--bg-card)',
          border: '1px solid var(--border-main)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          color: 'var(--text-muted)',
        }}
      >
        <Icon size={22} />
      </div>

      <span className="badge badge-neutral" style={{ fontSize: 10.5 }}>
        {badge}
      </span>

      <div style={{ maxWidth: 440 }}>
        <h4 style={{ fontSize: 15, fontWeight: 700, marginBottom: 4, color: 'var(--text-main)' }}>
          {title}
        </h4>
        <p style={{ fontSize: 12.5, color: 'var(--text-muted)', lineHeight: 1.5 }}>
          {description}
        </p>
      </div>

      {actionLabel && onAction && (
        <button className="btn btn-sm" onClick={onAction} style={{ marginTop: 4 }}>
          <span>{actionLabel}</span>
          <ArrowRight size={14} />
        </button>
      )}
    </div>
  );
};
