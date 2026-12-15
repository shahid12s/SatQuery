import React from 'react';
import { Layers, FileCode2 } from 'lucide-react';
import { formatFileSize } from '../utils/fileValidation';

export default function ImagePreview({ image, className = '', compact = false, children }) {
  if (!image) {
    return (
      <div
        className={`flex flex-col items-center justify-center rounded-xl border border-dashed border-[#D8D0C1] bg-[#FAF8F4] p-6 text-center text-[#6E685F] ${className}`}
      >
        <Layers className="h-7 w-7 text-[#B0A798]" />
        <p className="mt-2 text-xs font-medium text-[#4A463F]">No image loaded</p>
      </div>
    );
  }

  if (image.isGeoTiff || !image.isBrowserRenderable) {
    return (
      <div
        className={`relative flex flex-col items-center justify-center overflow-hidden rounded-xl border border-[#DFD7C8] bg-[#EFEAE0] p-6 text-center ${className}`}
      >
        <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-white border border-[#DFD7C8] text-[#2F5D50]">
          <FileCode2 className="h-5 w-5" />
        </div>
        <p className="mt-3 text-sm font-semibold text-[#1E1D1B]">GeoTIFF Satellite Raster</p>
        <p className="mt-1 max-w-xs truncate text-xs font-mono text-[#6E685F]">{image.name}</p>
        {!compact && (
          <p className="mt-1.5 text-[11px] text-[#7D766C]">
            Processed by backend raster pipeline on submit.
          </p>
        )}
        <div className="mt-3 flex flex-wrap justify-center gap-2 text-[11px]">
          <span className="rounded bg-white px-2 py-0.5 font-mono uppercase text-[#4A463F] border border-[#DFD7C8]">
            {image.ext?.replace('.', '') || 'TIF'}
          </span>
          <span className="rounded bg-white px-2 py-0.5 text-[#4A463F] border border-[#DFD7C8]">
            {formatFileSize(image.size)}
          </span>
        </div>
        {children}
      </div>
    );
  }

  return (
    <div className={`relative overflow-hidden rounded-xl border border-[#E4DDD0] bg-[#FAF8F4] ${className}`}>
      <img
        src={image.previewUrl}
        alt={image.name}
        className="block h-auto w-full object-contain select-none"
      />
      {children}
    </div>
  );
}
