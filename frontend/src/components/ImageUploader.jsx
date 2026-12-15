import React, { useRef, useState } from 'react';
import { UploadCloud, X, CheckCircle2, AlertCircle, Loader2, FolderOpen } from 'lucide-react';
import ImagePreview from './ImagePreview';
import {
  formatFileSize,
  loadBrowserImageDimensions,
  MAX_UPLOAD_SIZE_MB,
  validateSatelliteFile,
} from '../utils/fileValidation';

export default function ImageUploader({
  label,
  subtitle,
  mode = 'optical',
  acceptedHint,
  image,
  onSelectImage,
  onRemoveImage,
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFile = async (file) => {
    if (!file) return;
    setError(null);
    setLoading(true);

    try {
      const check = validateSatelliteFile(file, mode);
      if (!check.valid) {
        setError(check.error);
        setLoading(false);
        return;
      }

      const previewUrl = check.isBrowserRenderable ? URL.createObjectURL(file) : null;
      const dimensions = previewUrl ? await loadBrowserImageDimensions(previewUrl) : null;

      onSelectImage({
        file,
        name: file.name,
        size: file.size,
        ext: check.extension,
        isGeoTiff: check.isGeoTiff,
        isBrowserRenderable: check.isBrowserRenderable,
        previewUrl,
        dimensions,
        modalityLabel: label,
      });
    } catch {
      setError('Unable to read the selected file.');
    } finally {
      setLoading(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  };

  const handleInputChange = (e) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    e.target.value = '';
  };

  return (
    <div className="sat-card flex flex-col p-5">
      {(label || image) && (
        <div className="mb-3 flex items-start justify-between gap-2">
          <div>
            {label && <h3 className="text-sm font-semibold text-[#1E1D1B]">{label}</h3>}
            {subtitle && <p className="mt-0.5 text-xs text-[#6E685F]">{subtitle}</p>}
          </div>
          {image && (
            <button
              type="button"
              onClick={() => {
                setError(null);
                onRemoveImage();
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-2.5 py-1 text-xs font-medium text-[#4A463F] transition-colors hover:border-[#D4B4B4] hover:bg-[#F7E4E4] hover:text-[#8B2E2E]"
            >
              <X className="h-3.5 w-3.5" />
              Remove
            </button>
          )}
        </div>
      )}

      {!image ? (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`flex flex-1 flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition-colors ${
            dragging
              ? 'border-[#2F5D50] bg-[#E3EFE9]/50'
              : 'border-[#D8D0C1] bg-[#FAF8F4] hover:border-[#B8AD9B]'
          }`}
        >
          {loading ? (
            <div className="flex flex-col items-center gap-2 py-4">
              <Loader2 className="h-6 w-6 animate-spin text-[#2F5D50]" />
              <p className="text-xs text-[#6E685F]">Validating file...</p>
            </div>
          ) : (
            <>
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#EFEAE0] text-[#2F5D50]">
                <UploadCloud className="h-5 w-5" />
              </div>
              <p className="mt-3 text-sm font-medium text-[#1E1D1B]">
                Drop satellite image here
              </p>
              {acceptedHint && <p className="mt-1 text-xs text-[#6E685F]">{acceptedHint}</p>}
              <p className="mt-1 text-[11px] text-[#8E867B]">
                Max size {MAX_UPLOAD_SIZE_MB} MB
              </p>
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="mt-4 inline-flex items-center gap-2 rounded-lg bg-[#2F5D50] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#244A3F]"
              >
                <FolderOpen className="h-4 w-4" />
                Browse File
              </button>
            </>
          )}
        </div>
      ) : (
        <div className="space-y-3">
          <ImagePreview image={image} className="max-h-72" />

          <div className="grid grid-cols-2 gap-2 rounded-lg border border-[#E4DDD0] bg-[#FAF8F4] p-3 text-xs sm:grid-cols-4">
            <div className="col-span-2 sm:col-span-1">
              <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                Filename
              </span>
              <span className="mt-0.5 block truncate font-medium text-[#1E1D1B]" title={image.name}>
                {image.name}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                Size
              </span>
              <span className="mt-0.5 block font-mono text-[#1E1D1B]">
                {formatFileSize(image.size)}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                Format
              </span>
              <span className="mt-0.5 block font-mono uppercase text-[#2F5D50]">
                {image.ext?.replace('.', '')}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                Status
              </span>
              <span className="mt-0.5 inline-flex items-center gap-1 font-medium text-[#1F4E3D]">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Ready
              </span>
            </div>
          </div>
        </div>
      )}

      {error && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-[#EBC6C6] bg-[#F7E4E4] p-3 text-xs text-[#8B2E2E]">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <input
        ref={inputRef}
        type="file"
        onChange={handleInputChange}
        accept=".tif,.tiff,.png,.jpg,.jpeg,.webp,.bmp"
        className="hidden"
      />
    </div>
  );
}
