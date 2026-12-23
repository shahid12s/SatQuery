import React, { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Upload,
  MessageSquare,
  GitBranch,
  Cpu,
  CheckCircle2,
  ArrowRight,
  ScanSearch,
  BarChart3,
  Layers,
  GitCompare,
  RefreshCw,
  Send,
  AlertCircle,
} from 'lucide-react';
import ModelCard from '../components/ModelCard';
import StatusBadge from '../components/StatusBadge';
import { useAnalysis } from '../context/AnalysisContext';
import { MODEL_DEFINITIONS, fetchModelsStatus, resolveModelStatus } from '../services/modelService';
import { runAgenticRoute } from '../services/analysisService';

const MODEL_ICONS = {
  grounding_dino: ScanSearch,
  qwen_vl: Cpu,
  land_cover: BarChart3,
  sar_optical: Layers,
  change_detection: GitCompare,
};

const ALL_STATUSES = [
  'selected',
  'running',
  'completed',
  'failed',
  'unavailable',
  'needs_clarification',
];

export default function AgenticRouter() {
  const navigate = useNavigate();
  const {
    apiConfig,
    primaryImage,
    secondaryImage,
    latestRoutingTrace,
    setLatestRoutingTrace,
    setMessages,
  } = useAnalysis();

  const [liveModels, setLiveModels] = useState(null);
  const [statusError, setStatusError] = useState('');
  const [checking, setChecking] = useState(false);

  const [testQuestion, setTestQuestion] = useState('');
  const [executing, setExecuting] = useState(false);

  const loadLiveStatus = useCallback(async () => {
    setChecking(true);
    setStatusError('');
    try {
      const res = await fetchModelsStatus(apiConfig.baseUrl);
      setLiveModels(res.models || null);
    } catch (err) {
      setLiveModels(null);
      setStatusError(err.message || 'Unable to reach FastAPI /api/v1/models/status.');
    } finally {
      setChecking(false);
    }
  }, [apiConfig.baseUrl]);

  useEffect(() => {
    loadLiveStatus();
  }, [loadLiveStatus]);

  const handleRunLiveRoute = async (e) => {
    e.preventDefault();
    const q = testQuestion.trim();
    if (!q || !primaryImage || executing) return;

    setExecuting(true);
    setLatestRoutingTrace({
      question: q,
      detectedIntent: 'routing',
      selectedModel: 'Agentic Router',
      reason: 'Submitting to POST /api/v1/route...',
      status: 'running',
      finalAnswer: null,
    });

    try {
      const result = await runAgenticRoute({
        question: q,
        primaryImage,
        secondaryImage,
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
        { id: `u-${Date.now()}`, role: 'user', content: result.question },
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
      setTestQuestion('');
    } catch (err) {
      setLatestRoutingTrace({
        question: q,
        detectedIntent: 'unknown',
        selectedModel: null,
        reason: 'Backend request failed.',
        status: 'failed',
        finalAnswer: null,
        error: err.message,
      });
    } finally {
      setExecuting(false);
    }
  };

  const trace = latestRoutingTrace;

  const steps = [
    {
      icon: Upload,
      title: '1. Image Input',
      detail: primaryImage
        ? secondaryImage
          ? `${primaryImage.name} + ${secondaryImage.name}`
          : primaryImage.name
        : 'Upload an image in New Analysis',
    },
    {
      icon: MessageSquare,
      title: '2. Question',
      detail: trace?.question || 'No question submitted yet',
    },
    {
      icon: GitBranch,
      title: '3. Intent Detection',
      detail: trace?.detectedIntent || 'Awaiting backend routing',
    },
    {
      icon: Cpu,
      title: '4. Selected Model',
      detail: trace?.selectedModel || 'None yet',
    },
    {
      icon: CheckCircle2,
      title: '5. Execution Result',
      detail: trace?.status ? trace.status : 'Idle',
    },
  ];

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold text-[#1E1D1B]">Agentic Router</h2>
          <p className="mt-1 text-xs text-[#6E685F]">
            Live <span className="font-mono">POST /api/v1/route</span> execution trace and backend model readiness.
          </p>
        </div>

        <button
          type="button"
          onClick={loadLiveStatus}
          disabled={checking}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCD3C4] bg-white px-3 py-1.5 text-xs font-medium text-[#4A463F] hover:border-[#2F5D50] disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${checking ? 'animate-spin' : ''}`} />
          Refresh Backend Status
        </button>
      </div>

      {/* Supported Execution Statuses Legend */}
      <div className="sat-card-soft flex flex-wrap items-center justify-between gap-3 px-4 py-3">
        <span className="text-xs font-medium text-[#4A463F]">Execution Statuses</span>
        <div className="flex flex-wrap gap-2">
          {ALL_STATUSES.map((st) => (
            <StatusBadge key={st} status={st} />
          ))}
        </div>
      </div>

      {/* Live Routing Pipeline */}
      <section className="sat-card p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-[#1E1D1B]">Backend Routing Execution</h3>
          {trace?.status ? (
            <StatusBadge status={trace.status} />
          ) : (
            <span className="text-xs text-[#6E685F]">Awaiting question</span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-5">
          {steps.map((s, idx) => {
            const Icon = s.icon;
            return (
              <div key={s.title} className="flex items-center gap-2">
                <div className="flex-1 rounded-xl border border-[#E4DDD0] bg-[#FAF8F4] p-3 h-full">
                  <div className="flex items-center gap-2 text-[#2F5D50]">
                    <Icon className="h-4 w-4 shrink-0" />
                    <span className="text-xs font-semibold text-[#1E1D1B]">{s.title}</span>
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-[11px] text-[#6E685F]">{s.detail}</p>
                </div>
                {idx < steps.length - 1 && (
                  <ArrowRight className="hidden h-4 w-4 shrink-0 text-[#B8AD9B] md:block" />
                )}
              </div>
            );
          })}
        </div>

        {/* Live 6-Field Trace Card */}
        {trace ? (
          <div className="grid grid-cols-1 gap-3 rounded-xl border border-[#E4DDD0] bg-[#FAF8F4] p-4 text-xs sm:grid-cols-2">
            <div className="sm:col-span-2">
              <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
                1. User Question
              </span>
              <p className="mt-0.5 font-medium text-[#1E1D1B]">{trace.question}</p>
            </div>
            <div>
              <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
                2. Detected Intent
              </span>
              <p className="mt-0.5 font-mono text-[#2F5D50]">{trace.detectedIntent}</p>
            </div>
            <div>
              <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
                3. Selected Model
              </span>
              <p className="mt-0.5 font-semibold text-[#1E1D1B]">
                {trace.selectedModel || 'None'}
              </p>
            </div>
            <div className="sm:col-span-2">
              <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
                4. Reason for Selection
              </span>
              <p className="mt-0.5 text-[#4A463F]">{trace.reason}</p>
            </div>
            <div>
              <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
                5. Execution Status
              </span>
              <div className="mt-1">
                <StatusBadge status={trace.status} />
              </div>
            </div>
            <div className="sm:col-span-2">
              <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
                6. Final Result
              </span>
              {trace.finalAnswer && (
                <p className="mt-0.5 text-[#1E1D1B]">{trace.finalAnswer}</p>
              )}
              {trace.error && (
                <p className="mt-1 text-[#8B2E2E]">{trace.error}</p>
              )}
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-[#D8D0C1] bg-[#FAF8F4] p-4 text-xs text-[#6E685F]">
            No question has been routed yet in this session.
          </div>
        )}

        {/* Direct Live Query Form */}
        <div className="border-t border-[#EFEAE0] pt-4">
          {primaryImage ? (
            <form onSubmit={handleRunLiveRoute} className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                value={testQuestion}
                onChange={(e) => setTestQuestion(e.target.value)}
                placeholder="Ask a question on the loaded image to run POST /api/v1/route..."
                className="flex-1 rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-3 py-2 text-xs text-[#1E1D1B] focus:border-[#2F5D50] focus:bg-white focus:outline-none"
              />
              <button
                type="submit"
                disabled={executing || !testQuestion.trim()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-[#2F5D50] px-4 py-2 text-xs font-medium text-white hover:bg-[#244A3F] disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5" />
                {executing ? 'Running...' : 'Run Route'}
              </button>
            </form>
          ) : (
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#6E685F]">
              <span>Upload a satellite image to run a live router query.</span>
              <button
                type="button"
                onClick={() => navigate('/upload')}
                className="rounded-lg bg-[#2F5D50] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#244A3F]"
              >
                Upload Image
              </button>
            </div>
          )}
        </div>
      </section>

      {/* Live Backend Model Readiness */}
      <section className="space-y-3">
        <h3 className="text-sm font-semibold text-[#1E1D1B]">Backend Model Status</h3>

        {statusError && (
          <div className="flex items-center gap-2 rounded-lg border border-[#EBC6C6] bg-[#F7E4E4] p-3 text-xs text-[#8B2E2E]">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{statusError}</span>
          </div>
        )}

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {MODEL_DEFINITIONS.map((model) => {
            const { status: badgeStatus, label: badgeLabel } = resolveModelStatus(
              model.id,
              liveModels,
              Boolean(statusError)
            );

            return (
              <ModelCard
                key={model.id}
                name={model.name}
                role={model.role}
                status={badgeStatus}
                statusLabel={badgeLabel}
                endpoint={model.endpoint}
                purposes={model.purposes}
                icon={MODEL_ICONS[model.id]}
                highlighted={Boolean(
                  trace?.selectedModel &&
                    (trace.selectedModel.includes(model.name.split(' ')[0]) ||
                      (model.id === 'change_detection' && trace.detectedIntent === 'change_detection'))
                )}
              />
            );
          })}
        </div>
      </section>
    </div>
  );
}
