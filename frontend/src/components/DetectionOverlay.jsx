import React from 'react';

const BOX_COLORS = [
  { border: '#2F5D50', bg: 'rgba(47, 93, 80, 0.14)', tag: 'bg-[#2F5D50] text-white' },
  { border: '#8C5E3C', bg: 'rgba(140, 94, 60, 0.14)', tag: 'bg-[#8C5E3C] text-white' },
  { border: '#284B63', bg: 'rgba(40, 75, 99, 0.14)', tag: 'bg-[#284B63] text-white' },
  { border: '#B7791F', bg: 'rgba(183, 121, 31, 0.14)', tag: 'bg-[#B7791F] text-white' },
];

export default function DetectionOverlay({
  detections = [],
  imageWidth,
  imageHeight,
  selectedIndex = null,
  onSelectIndex,
  showOverlay = true,
}) {
  if (!showOverlay || !detections?.length || !imageWidth || !imageHeight) {
    return null;
  }

  return (
    <div className="pointer-events-none absolute inset-0" aria-label="Bounding box overlay">
      {detections.map((det, idx) => {
        const { x_min, y_min, x_max, y_max } = det.box || {};
        if (
          x_min === undefined ||
          y_min === undefined ||
          x_max === undefined ||
          y_max === undefined
        ) {
          return null;
        }

        const leftPct = Math.max(0, Math.min(100, (x_min / imageWidth) * 100));
        const topPct = Math.max(0, Math.min(100, (y_min / imageHeight) * 100));
        const widthPct = Math.max(1, Math.min(100 - leftPct, ((x_max - x_min) / imageWidth) * 100));
        const heightPct = Math.max(1, Math.min(100 - topPct, ((y_max - y_min) / imageHeight) * 100));

        const palette = BOX_COLORS[idx % BOX_COLORS.length];
        const isSelected = selectedIndex === idx;
        const isDimmed = selectedIndex !== null && !isSelected;

        return (
          <div
            key={`${det.label}-${idx}`}
            role="button"
            tabIndex={0}
            onClick={(e) => {
              e.stopPropagation();
              onSelectIndex?.(isSelected ? null : idx);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onSelectIndex?.(isSelected ? null : idx);
              }
            }}
            style={{
              left: `${leftPct}%`,
              top: `${topPct}%`,
              width: `${widthPct}%`,
              height: `${heightPct}%`,
              borderColor: palette.border,
              backgroundColor: isSelected ? palette.bg : 'transparent',
            }}
            className={`pointer-events-auto absolute cursor-pointer rounded-xs border-2 transition-opacity ${
              isSelected ? 'z-20 ring-2 ring-white' : 'z-10'
            } ${isDimmed ? 'opacity-35' : 'opacity-100'}`}
          >
            <div
              className={`absolute -top-5 left-0 inline-flex items-center gap-1 rounded-xs px-1.5 py-0.5 text-[10px] font-semibold leading-none whitespace-nowrap shadow-xs ${palette.tag}`}
            >
              <span>{det.label}</span>
              <span>{det.isDemoBox ? 'DEMO' : `${(det.confidence * 100).toFixed(0)}%`}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}
