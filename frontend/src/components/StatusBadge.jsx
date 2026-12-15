import React from 'react';

const STATUS_STYLES = {
  ready: 'bg-[#E3EFE9] text-[#1F4E3D] border-[#C5DFD2]',
  available: 'bg-[#E3EFE9] text-[#1F4E3D] border-[#C5DFD2]',
  verified_zeroshot: 'bg-[#E3EFE9] text-[#1F4E3D] border-[#C5DFD2]',
  verified_raster: 'bg-[#E8EEF3] text-[#284B63] border-[#CBD8E3]',
  available_on_demand: 'bg-[#EFEAE0] text-[#5B5449] border-[#DCD3C4]',
  unverified_local: 'bg-[#F5EBD8] text-[#7C5318] border-[#E7D4B1]',
  unverified: 'bg-[#F5EBD8] text-[#7C5318] border-[#E7D4B1]',
  partial: 'bg-[#F5EBD8] text-[#7C5318] border-[#E7D4B1]',
  pending_integration: 'bg-[#EFEAE0] text-[#6E685F] border-[#DFD7C8]',
  demo: 'bg-[#EFEAE0] text-[#5B5449] border-[#DFD7C8]',
  error: 'bg-[#F7E4E4] text-[#8B2E2E] border-[#EBC6C6]',
  unavailable: 'bg-[#F7E4E4] text-[#8B2E2E] border-[#EBC6C6]',
};

const DOT_STYLES = {
  ready: 'bg-[#2F5D50]',
  available: 'bg-[#2F5D50]',
  verified_zeroshot: 'bg-[#2F5D50]',
  verified_raster: 'bg-[#284B63]',
  available_on_demand: 'bg-[#8C5E3C]',
  unverified_local: 'bg-[#B7791F]',
  unverified: 'bg-[#B7791F]',
  partial: 'bg-[#B7791F]',
  pending_integration: 'bg-[#8E867B]',
  demo: 'bg-[#8C5E3C]',
  error: 'bg-[#A83838]',
  unavailable: 'bg-[#A83838]',
};

export default function StatusBadge({ status = 'demo', label, className = '' }) {
  const pillStyle = STATUS_STYLES[status] || STATUS_STYLES.pending_integration;
  const dotStyle = DOT_STYLES[status] || DOT_STYLES.pending_integration;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium whitespace-nowrap ${pillStyle} ${className}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dotStyle}`} />
      {label}
    </span>
  );
}
