import React, { useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  UploadCloud,
  RefreshCw,
  Trash2,
  Eye,
  EyeOff,
  Sparkles,
  AlertCircle,
  GitCompare,
  SlidersHorizontal,
} from 'lucide-react';
import ImagePreview from '../components/ImagePreview';
import DetectionOverlay from '../components/DetectionOverlay';
import ComparisonSlider from '../components/ComparisonSlider';
import ChatMessage from '../components/ChatMessage';
import ChatInput from '../components/ChatInput';
import StatusBadge from '../components/StatusBadge';
import { useAnalysis } from '../context/AnalysisContext';
import {
  formatFileSize,
  loadBrowserImageDimensions,
  validateSatelliteFile,
} from '../utils/fileValidation';
import { inferImageType, runAgenticRoute } from '../services/analysisService';

const STANDARD_SUGGESTIONS = [
  'Detect all buildings',
  'Find ships',
  'Highlight roads',
  'Locate the airport',
  'Draw boxes around vehicles',
  'Summarize this image',
  'Explain the buildings',
  'Why are these roads narrow?',
  'Describe the settlement layout',
];

const CHANGE_SUGGESTIONS = [
  'What changes occurred between these two images?',
  'Identify newly constructed buildings.',
  'Detect changes in vegetation.',
  'Identify changes in water bodies.',
];

export default function AnalysisWorkspace() {
  const navigate = useNavigate();
  const replacePrimaryRef = useRef(null);
  const replaceSecondaryRef = useRef(null);

  const {
    apiConfig,
    uploadMode,
    primaryImage,
    updatePrimaryImage,
    secondaryImage,
    updateSecondaryImage,
    messages,
    setMessages,
    selectedDetectionIndex,
    setSelectedDetectionIndex,
    latestRoutingTrace,
    setLatestRoutingTrace,
    clearSession,
  } = useAnalysis();

  const [inputQuestion, setInputQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [replaceError, setReplaceError] = useState('');
  const [showBoxes, setShowBoxes] = useState(true);
  const [showChangeOverlay, setShowChangeOverlay] = useState(true);

  const hasRequiredImages =
    uploadMode === 'single'
      ? Boolean(primaryImage)
      : Boolean(primaryImage && secondaryImage);

  const latestChangePayload = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const m = messages[i];
      if (m.role === 'assistant' && m.overlayPngBase64) {
        return {
          overlayPngBase64: m.overlayPngBase64,
          percentChanged: m.percentChanged,
          numRegions: m.numRegions,
        };
      }
    }
    return null;
  }, [messages]);

  const latestDetectionPayload = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const m = messages[i];
      if (m.role === 'assistant' && Array.isArray(m.detections) && m.detections.length > 0) {
        return {
          detections: m.detections,
          imageDimensions:
            m.imageDimensions || primaryImage?.dimensions || { width: 256, height: 256 },
        };
      }
    }
    return null;
  }, [messages, primaryImage]);

  const handleReplaceFile = async (e, target = 'primary') => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    setReplaceError('');
    const check = validateSatelliteFile(file, 'optical');
    if (!check.valid) {
      setReplaceError(check.error);
      return;
    }

    const previewUrl = check.isBrowserRenderable ? URL.createObjectURL(file) : null;
    const dimensions = previewUrl ? await loadBrowserImageDimensions(previewUrl) : null;
    const nextImg = {
      file,
      name: file.name,
      size: file.size,
      ext: check.extension,
      isGeoTiff: check.isGeoTiff,
      isBrowserRenderable: check.isBrowserRenderable,
      previewUrl,
      dimensions,
    };

    if (target === 'primary') {
      updatePrimaryImage(nextImg);
    } else {
      updateSecondaryImage(nextImg);
    }
    setSelectedDetectionIndex(null);
  };

  const handleSendQuestion = async (overrideQuestion) => {
    const q = (overrideQuestion ?? inputQuestion).trim();
    if (!q || !hasRequiredImages || loading) return;

    if (!overrideQuestion) {
      setInputQuestion('');
    }
    setSelectedDetectionIndex(null);

    const userMsg = { id: `u-${Date.now()}`, role: 'user', content: q };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    // Reflect live backend execution lifecycle: Selected -> Running
    setLatestRoutingTrace({
      question: q,
      detectedIntent: 'routing',
      selectedModel: 'Agentic Router (POST /api/v1/route)',
      reason: 'Evaluating question intent on backend...',
      status: 'running',
      finalAnswer: null,
    });

    try {
      const result = await runAgenticRoute({
        question: q,
        primaryImage,
        secondaryImage: uploadMode === 'change_detection' ? secondaryImage : null,
        baseUrl: apiConfig.baseUrl,
        confidenceThreshold: apiConfig.confidenceThreshold,
      });

      setLatestRoutingTrace({
        question: result.question,
        detectedIntent: result.detectedIntent,
        selectedModel: result.selectedModel,
        reason: result.reason,
        status: result.status,
        extractedPrompt: result.extractedPrompt,
        overlayPngBase64: result.overlayPngBase64,
        percentChanged: result.percentChanged,
        numRegions: result.numRegions,
        changeConfidence: result.changeConfidence,
        finalAnswer: result.answer,
        processingTime: result.processingTime,
        error: result.error,
      });

      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: 'assistant',
          question: result.question,
          detectedIntent: result.detectedIntent,
          selectedModel: result.selectedModel,
          reason: result.reason,
          status: result.status,
          content: result.answer,
          detections: result.detections,
          imageDimensions: result.imageDimensions,
          extractedPrompt: result.extractedPrompt,
          overlayPngBase64: result.overlayPngBase64,
          percentChanged: result.percentChanged,
          numRegions: result.numRegions,
          changeConfidence: result.changeConfidence,
          processingTime: result.processingTime,
          error: result.error,
        },
      ]);
    } catch (err) {
      const errMsg = err.message || 'Backend unreachable.';
      setLatestRoutingTrace({
        question: q,
        detectedIntent: 'unknown',
        selectedModel: null,
        reason: 'Request failed before backend routing completed.',
        status: 'failed',
        finalAnswer: null,
        error: errMsg,
      });
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: 'assistant',
          question: q,
          detectedIntent: 'unknown',
          selectedModel: null,
          reason: 'Could not reach FastAPI backend.',
          status: 'failed',
          content: null,
          error: errMsg,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  if (!hasRequiredImages) {
    return (
      <div className="sat-card flex flex-col items-center justify-center p-10 text-center">
        <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-[#EFEAE0] text-[#2F5D50]">
          <UploadCloud className="h-6 w-6" />
        </div>
        <h2 className="mt-4 text-base font-semibold text-[#1E1D1B]">No Image Loaded</h2>
        <p className="mt-1 max-w-sm text-xs text-[#6E685F]">
          Upload a satellite image to start an active workspace session.
        </p>
        <button
          type="button"
          onClick={() => navigate('/upload')}
          className="mt-4 inline-flex items-center gap-2 rounded-lg bg-[#2F5D50] px-4 py-2 text-xs font-medium text-white hover:bg-[#244A3F]"
        >
          <UploadCloud className="h-4 w-4" />
          Upload Image
        </button>
      </div>
    );
  }

  const suggestions =
    uploadMode === 'change_detection' ? CHANGE_SUGGESTIONS : STANDARD_SUGGESTIONS;
  const inferredType = inferImageType(primaryImage);

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* LEFT PANEL */}
      <aside className="space-y-4 lg:col-span-5">
        {uploadMode === 'change_detection' ? (
          <div className="sat-card p-4 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <GitCompare className="h-4 w-4 text-[#8C5E3C]" />
                <h3 className="text-sm font-semibold text-[#1E1D1B]">Before & After</h3>
              </div>
              <StatusBadge
                status={latestChangePayload ? 'completed' : 'selected'}
                label={latestChangePayload ? 'Overlay Ready' : 'Bi-Temporal Pair'}
              />
            </div>

            <ComparisonSlider
              beforeImage={primaryImage}
              afterImage={secondaryImage}
              overlayPngBase64={latestChangePayload?.overlayPngBase64 || null}
              showChangeOverlay={showChangeOverlay}
            />

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => handleSendQuestion('What changes occurred between these two images?')}
                disabled={loading}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#2F5D50] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#244A3F] disabled:opacity-50"
              >
                <GitCompare className="h-3.5 w-3.5" />
                {loading ? 'Running...' : 'Detect Changes'}
              </button>

              {latestChangePayload && (
                <button
                  type="button"
                  onClick={() => setShowChangeOverlay((s) => !s)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-2.5 py-1.5 text-xs text-[#4A463F] hover:border-[#8C5E3C]"
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  {showChangeOverlay ? 'Show Before/After Slider' : 'Show Change Overlay'}
                </button>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              {[
                { label: 'Before', img: primaryImage, ref: replacePrimaryRef },
                { label: 'After', img: secondaryImage, ref: replaceSecondaryRef },
              ].map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-[#E4DDD0] bg-[#FAF8F4] p-2.5 space-y-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-[#2F5D50]">{item.label}</span>
                    <button
                      type="button"
                      onClick={() => item.ref.current?.click()}
                      className="text-[11px] text-[#6E685F] hover:text-[#1E1D1B]"
                    >
                      Replace
                    </button>
                  </div>
                  <p className="truncate font-mono text-[11px] text-[#1E1D1B]">{item.img?.name}</p>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="sat-card p-4 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-[#1E1D1B]">Uploaded Image</h3>
              {latestDetectionPayload && (
                <button
                  type="button"
                  onClick={() => setShowBoxes((v) => !v)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-2.5 py-1 text-xs text-[#4A463F] hover:border-[#2F5D50]"
                >
                  {showBoxes ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                  {showBoxes ? 'Hide Boxes' : 'Show Boxes'}
                </button>
              )}
            </div>

            <ImagePreview image={primaryImage}>
              {latestDetectionPayload && (
                <DetectionOverlay
                  detections={latestDetectionPayload.detections}
                  imageWidth={latestDetectionPayload.imageDimensions.width}
                  imageHeight={latestDetectionPayload.imageDimensions.height}
                  selectedIndex={selectedDetectionIndex}
                  onSelectIndex={setSelectedDetectionIndex}
                  showOverlay={showBoxes}
                />
              )}
            </ImagePreview>

            <div className="grid grid-cols-2 gap-2 rounded-lg border border-[#E4DDD0] bg-[#FAF8F4] p-3 text-xs">
              <div className="col-span-2">
                <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                  Filename
                </span>
                <span className="block truncate font-medium text-[#1E1D1B]" title={primaryImage.name}>
                  {primaryImage.name}
                </span>
              </div>
              <div>
                <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                  Detected Type
                </span>
                <span className="block font-medium text-[#2F5D50]">{inferredType}</span>
              </div>
              <div>
                <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                  Format & Size
                </span>
                <span className="block font-mono text-[#1E1D1B]">
                  {primaryImage.ext?.replace('.', '').toUpperCase()} · {formatFileSize(primaryImage.size)}
                </span>
              </div>
              {(primaryImage.dimensions || latestDetectionPayload?.imageDimensions) && (
                <div className="col-span-2">
                  <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                    Dimensions
                  </span>
                  <span className="block font-mono text-[#1E1D1B]">
                    {(primaryImage.dimensions || latestDetectionPayload.imageDimensions).width} ×{' '}
                    {(primaryImage.dimensions || latestDetectionPayload.imageDimensions).height} px
                  </span>
                </div>
              )}
            </div>
          </div>
        )}

        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => replacePrimaryRef.current?.click()}
            className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-[#DCD3C4] bg-white px-3 py-2 text-xs font-medium text-[#4A463F] hover:border-[#2F5D50] hover:text-[#1E1D1B]"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            {uploadMode === 'change_detection' ? 'Replace Before' : 'Replace'}
          </button>
          <button
            type="button"
            onClick={() => {
              clearSession();
              navigate('/upload');
            }}
            className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-[#DCD3C4] bg-white px-3 py-2 text-xs font-medium text-[#4A463F] hover:border-[#D4B4B4] hover:bg-[#F7E4E4] hover:text-[#8B2E2E]"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Remove
          </button>
        </div>

        {replaceError && (
          <div className="flex items-center gap-2 rounded-lg border border-[#EBC6C6] bg-[#F7E4E4] p-2.5 text-xs text-[#8B2E2E]">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{replaceError}</span>
          </div>
        )}

        <input
          ref={replacePrimaryRef}
          type="file"
          onChange={(e) => handleReplaceFile(e, 'primary')}
          accept=".tif,.tiff,.png,.jpg,.jpeg,.webp,.bmp"
          className="hidden"
        />
        <input
          ref={replaceSecondaryRef}
          type="file"
          onChange={(e) => handleReplaceFile(e, 'secondary')}
          accept=".tif,.tiff,.png,.jpg,.jpeg,.webp,.bmp"
          className="hidden"
        />
      </aside>

      {/* RIGHT PANEL: Chat */}
      <section className="sat-card flex h-[calc(100vh-8.5rem)] min-h-[520px] flex-col overflow-hidden lg:col-span-7">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#EFEAE0] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[#2F5D50]" />
            <h2 className="text-sm font-semibold text-[#1E1D1B]">SatQuery Agentic Workspace</h2>
          </div>
          <div className="flex items-center gap-2">
            {latestRoutingTrace?.selectedModel && (
              <span className="text-[11px] font-medium text-[#4A463F]">
                {latestRoutingTrace.selectedModel}
              </span>
            )}
            {latestRoutingTrace?.status && (
              <StatusBadge status={latestRoutingTrace.status} />
            )}
          </div>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto bg-[#FAF8F4] p-4 sm:p-5">
          {messages.length === 0 ? (
            <div className="space-y-4 py-3">
              <div className="rounded-xl border border-[#E4DDD0] bg-white p-4">
                <p className="text-sm font-medium text-[#1E1D1B]">
                  Ask a question about your satellite image
                </p>
                <p className="mt-1 text-xs text-[#6E685F]">
                  Requests route through <span className="font-mono">POST /api/v1/route</span> to
                  Grounding DINO (object detection), Qwen3-VL (summarization & reasoning), or
                  Siamese ResNet-18 (Before & After change detection).
                </p>
              </div>

              <div className="flex flex-wrap gap-2">
                {suggestions.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => handleSendQuestion(q)}
                    disabled={loading}
                    className="rounded-lg border border-[#DCD3C4] bg-white px-3 py-1.5 text-left text-xs text-[#4A463F] transition-colors hover:border-[#2F5D50] hover:text-[#1E1D1B] disabled:opacity-50"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <>
              {messages.map((msg) => (
                <ChatMessage
                  key={msg.id}
                  message={msg}
                  selectedDetectionIndex={selectedDetectionIndex}
                  onSelectDetection={setSelectedDetectionIndex}
                />
              ))}
              {loading && (
                <div className="flex items-center gap-2 rounded-xl border border-[#E4DDD0] bg-white px-4 py-3 text-xs text-[#4A463F]">
                  <StatusBadge status="running" />
                  <span>Routing question through FastAPI Agentic Router...</span>
                </div>
              )}
            </>
          )}
        </div>

        <div className="border-t border-[#EFEAE0] bg-white p-3 sm:p-4 space-y-2">
          {messages.length > 0 && (
            <div className="flex gap-1.5 overflow-x-auto pb-1">
              {suggestions.slice(0, 5).map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => handleSendQuestion(q)}
                  disabled={loading}
                  className="shrink-0 rounded-full border border-[#DCD3C4] bg-[#FAF8F4] px-2.5 py-1 text-[11px] text-[#6E685F] hover:border-[#2F5D50] hover:text-[#1E1D1B] disabled:opacity-50"
                >
                  {q}
                </button>
              ))}
            </div>
          )}

          <ChatInput
            value={inputQuestion}
            onChange={setInputQuestion}
            onSubmit={() => handleSendQuestion()}
            loading={loading}
            placeholder="Ask to detect objects or summarize/explain the image..."
          />
        </div>
      </section>
    </div>
  );
}
