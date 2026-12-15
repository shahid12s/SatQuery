import React, { useState } from 'react';
import { MoveHorizontal, Layers } from 'lucide-react';
import ImagePreview from './ImagePreview';

export default function ComparisonSlider({ beforeImage, afterImage, showDemoOverlay = false }) {
  const [sliderPos, setSliderPos] = useState(50);

  if (!beforeImage || !afterImage) {
    return (
      <div className="sat-card flex h-64 flex-col items-center justify-center p-6 text-center text-[#6E685F]">
        <Layers className="h-7 w-7 text-[#B0A798]" />
        <p className="mt-2 text-xs font-medium text-[#4A463F]">
          Upload Before & After images to compare
        </p>
      </div>
    );
  }

  const bothRenderable = beforeImage.isBrowserRenderable && afterImage.isBrowserRenderable;

  if (!bothRenderable) {
    return (
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div>
          <span className="mb-1 inline-block text-[11px] font-medium text-[#6E685F]">Before</span>
          <ImagePreview image={beforeImage} compact />
        </div>
        <div>
          <span className="mb-1 inline-block text-[11px] font-medium text-[#2F5D50]">After</span>
          <ImagePreview image={afterImage} compact />
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="relative aspect-square w-full max-w-xl mx-auto overflow-hidden rounded-xl border border-[#E4DDD0] bg-[#FAF8F4] select-none">
        <img
          src={afterImage.previewUrl}
          alt="After satellite capture"
          className="block h-full w-full object-contain"
        />

        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
        >
          <img
            src={beforeImage.previewUrl}
            alt="Before satellite capture"
            className="block h-full w-full object-contain"
          />
        </div>

        {showDemoOverlay && (
          <div className="pointer-events-none absolute inset-0">
            <div className="absolute left-[22%] top-[24%] h-[28%] w-[26%] rounded border-2 border-dashed border-[#B7791F] bg-[#B7791F]/15">
              <span className="absolute -top-5 left-0 rounded bg-[#B7791F] px-1.5 py-0.5 text-[10px] font-semibold text-white whitespace-nowrap">
                Demo Layout
              </span>
            </div>
          </div>
        )}

        <div
          className="pointer-events-none absolute inset-y-0 w-0.5 bg-[#1E1D1B]"
          style={{ left: `${sliderPos}%` }}
        >
          <div className="absolute top-1/2 -left-4 flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full border border-[#DCD3C4] bg-white text-[#1E1D1B] shadow-sm">
            <MoveHorizontal className="h-4 w-4" />
          </div>
        </div>

        <span className="absolute top-2.5 left-2.5 rounded bg-white/90 px-2 py-0.5 text-[11px] font-medium text-[#1E1D1B] border border-[#E4DDD0]">
          Before
        </span>
        <span className="absolute top-2.5 right-2.5 rounded bg-white/90 px-2 py-0.5 text-[11px] font-medium text-[#2F5D50] border border-[#C5DFD2]">
          After
        </span>
      </div>

      <div className="mx-auto flex max-w-xl items-center gap-3">
        <span className="text-[11px] text-[#6E685F]">Before</span>
        <input
          type="range"
          min={0}
          max={100}
          value={sliderPos}
          onChange={(e) => setSliderPos(Number(e.target.value))}
          aria-label="Before and after comparison slider"
          className="h-1.5 flex-1 cursor-pointer appearance-none rounded-lg bg-[#E4DDD0] accent-[#2F5D50]"
        />
        <span className="text-[11px] font-medium text-[#2F5D50]">After</span>
      </div>
    </div>
  );
}
