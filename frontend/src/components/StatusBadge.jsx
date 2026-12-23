import React from 'react';

const STATUS_STYLES = {
  selected: 'bg-[#E8EEF3] text-[#284B63] border-[#CBD8E3]',
  running: 'bg-[#EFEAE0] text-[#5B5449] border-[#DCD3C4]',
  completed: 'bg-[#E3EFE9] text-[#1F4E3D] border-[#C5DFD2]',
  ready: 'bg-[#E3EFE9] text-[#1F4E3D] border-[#C5DFD2]',
  available: 'bg-[#E3EFE9] text-[#1F4E3D] border-[#C5DFD2]',
  available_on_demand: 'bg-[#EFEAE0] text-[#5B5449] border-[#DCD3C4]',
  needs_clarification: 'bg-[#F5EBD8] text-[#7C5318] border-[#E7D4B1]',
  unavailable: 'bg-[#F5EBD8] text-[#7C5318] border-[#E7D4B1]',
  failed: 'bg-[#F7E4E4] text-[#8B2E2E] border-[#EBC6C6]',
  error: 'bg-[#F7E4E4] text-[#8B2E2E] border-[#EBC6C6]',
  pending_integration: 'bg-[#EFEAE0] text-[#6E685F] border-[#DFD7C8]',
};

const DOT_STYLES = {
  selected: 'bg-[#284B63]',
  running: 'bg-[#8C5E3C] animate-pulse',
  completed: 'bg-[#2F5D50]',
  ready: 'bg-[#2F5D50]',
  available: 'bg-[#2F5D50]',
  available_on_demand: 'bg-[#8C5E3C]',
  needs_clarification: 'bg-[#B7791F]',
  unavailable: 'bg-[#B7791F]',
  failed: 'bg-[#A83838]',
  error: 'bg-[#A83838]',
  pending_integration: 'bg-[#8E867B]',
};

const DEFAULT_LABELS = {
  selected: 'Selected',
  running: 'Running',
  completed: 'Completed',
  failed: 'Failed',
  unavailable: 'Unavailable',
  needs_clarification: 'Needs clarification',
};

export default function StatusBadge({ status = 'selected', label, className = '' }) {
  const normalized = String(status || 'selected').toLowerCase();
  const pillStyle = STATUS_STYLES[normalized] || STATUS_STYLES.pending_integration;
  const dotStyle = DOT_STYLES[normalized] || DOT_STYLES.pending_integration;
  const displayLabel = label || DEFAULT_LABELS[normalized] || status;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium whitespace-nowrap ${pillStyle} ${className}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dotStyle}`} />
      {displayLabel}
    </span>
  );
}
