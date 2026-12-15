import React, { useEffect } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { UploadCloud, GitCompare, ArrowRight, Sparkles } from 'lucide-react';
import ImageUploader from '../components/ImageUploader';
import StatusBadge from '../components/StatusBadge';
import { useAnalysis } from '../context/AnalysisContext';
import { inferImageType } from '../services/analysisService';

const MODES = [
  {
    id: 'single',
    label: 'Single Image (Auto-Routed)',
    icon: UploadCloud,
    desc: 'Upload 1 SAR, Optical, or GeoTIFF image',
  },
  {
    id: 'change_detection',
    label: 'Change Detection',
    icon: GitCompare,
    desc: 'Compare Before & After captures',
  },
];

export default function ImageUpload() {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const {
    uploadMode,
    setUploadMode,
    primaryImage,
    updatePrimaryImage,
    secondaryImage,
    updateSecondaryImage,
    setMessages,
    setSelectedDetectionIndex,
  } = useAnalysis();

  useEffect(() => {
    const qMode = searchParams.get('mode');
    if (qMode === 'change_detection' && uploadMode !== 'change_detection') {
      setUploadMode('change_detection');
    } else if (qMode && qMode !== 'change_detection' && uploadMode !== 'single') {
      setUploadMode('single');
    }
  }, [searchParams, uploadMode, setUploadMode]);

  const handleModeSwitch = (nextMode) => {
    setUploadMode(nextMode);
    setSearchParams({ mode: nextMode });
    updatePrimaryImage(null);
    updateSecondaryImage(null);
    setMessages([]);
    setSelectedDetectionIndex(null);
  };

  const canStart =
    uploadMode === 'single'
      ? Boolean(primaryImage)
      : Boolean(primaryImage && secondaryImage);

  const handleStart = () => {
    if (!canStart) return;
    setMessages([]);
    setSelectedDetectionIndex(null);
    navigate('/workspace');
  };

  const detectedType = primaryImage ? inferImageType(primaryImage) : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold text-[#1E1D1B]">Upload Satellite Image</h2>
          <p className="mt-1 text-xs text-[#6E685F]">
            Upload 1 image — the Agentic Router automatically selects the appropriate model.
          </p>
        </div>
        <StatusBadge status="demo" label="Max 25 MB" />
      </div>

      {/* Mode Selector */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {MODES.map((m) => {
          const Icon = m.icon;
          const active = uploadMode === m.id;
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => handleModeSwitch(m.id)}
              className={`flex items-center gap-3 rounded-xl border p-4 text-left transition-colors ${
                active
                  ? 'border-[#2F5D50] bg-white shadow-xs'
                  : 'border-[#E4DDD0] bg-[#EFEAE0]/60 hover:bg-white'
              }`}
            >
              <div
                className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
                  active ? 'bg-[#E3EFE9] text-[#2F5D50]' : 'bg-[#E4DDD0] text-[#6E685F]'
                }`}
              >
                <Icon className="h-4 w-4" />
              </div>
              <div>
                <p className="text-sm font-semibold text-[#1E1D1B]">{m.label}</p>
                <p className="text-xs text-[#6E685F]">{m.desc}</p>
              </div>
            </button>
          );
        })}
      </div>

      {/* Upload Dropzone(s) */}
      {uploadMode === 'single' ? (
        <ImageUploader
          label="Satellite Image"
          subtitle="Supports Sentinel-1 SAR, Sentinel-2 Optical, GeoTIFF, PNG, JPG, WEBP, BMP"
          mode="optical"
          acceptedHint="SAR or Optical (.tif, .tiff, .png, .jpg, .jpeg, .webp, .bmp)"
          image={primaryImage}
          onSelectImage={updatePrimaryImage}
          onRemoveImage={() => updatePrimaryImage(null)}
        />
      ) : (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <ImageUploader
            label="Before Image"
            subtitle="Earlier satellite capture"
            mode="optical"
            acceptedHint=".tif, .tiff, .png, .jpg, .jpeg, .webp"
            image={primaryImage}
            onSelectImage={updatePrimaryImage}
            onRemoveImage={() => updatePrimaryImage(null)}
          />
          <ImageUploader
            label="After Image"
            subtitle="More recent satellite capture"
            mode="optical"
            acceptedHint=".tif, .tiff, .png, .jpg, .jpeg, .webp"
            image={secondaryImage}
            onSelectImage={updateSecondaryImage}
            onRemoveImage={() => updateSecondaryImage(null)}
          />
        </div>
      )}

      {/* Action Footer */}
      <div className="sat-card flex flex-col justify-between gap-4 p-4 sm:flex-row sm:items-center">
        <div className="flex items-center gap-2 text-xs text-[#6E685F]">
          {uploadMode === 'single' && detectedType ? (
            <>
              <Sparkles className="h-4 w-4 shrink-0 text-[#2F5D50]" />
              <span>
                Detected <strong className="text-[#1E1D1B]">{detectedType}</strong> — router will auto-select model from your question.
              </span>
            </>
          ) : canStart ? (
            <span className="font-medium text-[#2F5D50]">
              Ready for Change Detection comparison.
            </span>
          ) : (
            <span>
              {uploadMode === 'change_detection'
                ? 'Select both Before and After images to continue.'
                : 'Select 1 satellite image to start.'}
            </span>
          )}
        </div>

        <button
          type="button"
          disabled={!canStart}
          onClick={handleStart}
          className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#2F5D50] px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#244A3F] disabled:cursor-not-allowed disabled:bg-[#DFD7C8] disabled:text-[#8E867B]"
        >
          <span>
            {uploadMode === 'change_detection' ? 'Start Change Detection' : 'Start Analysis'}
          </span>
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
