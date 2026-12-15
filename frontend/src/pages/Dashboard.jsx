import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Plus,
  UploadCloud,
  GitCompare,
  Cpu,
  ScanSearch,
  BarChart3,
  Layers,
  RefreshCw,
  ArrowRight,
  AlertCircle,
} from 'lucide-react';
import ModelCard from '../components/ModelCard';
import { useAnalysis } from '../context/AnalysisContext';
import {
  DEMO_MODEL_CATALOG,
  SUPPORTED_FORMATS,
  fetchModelsStatus,
} from '../services/modelService';

const MODEL_ICONS = {
  qwen_vl: Cpu,
  grounding_dino: ScanSearch,
  land_cover: BarChart3,
  sar_optical: Layers,
  change_detection: GitCompare,
};

export default function Dashboard() {
  const navigate = useNavigate();
  const { userSession, apiConfig, setUploadMode } = useAnalysis();
  const [liveModels, setLiveModels] = useState(null);
  const [checkingLive, setCheckingLive] = useState(false);
  const [liveError, setLiveError] = useState('');

  const startMode = (mode) => {
    setUploadMode(mode);
    navigate(`/upload?mode=${mode}`);
  };

  const handleCheckBackendStatus = async () => {
    setCheckingLive(true);
    setLiveError('');
    try {
      const res = await fetchModelsStatus(apiConfig.baseUrl);
      setLiveModels(res.models || null);
    } catch (err) {
      setLiveModels(null);
      setLiveError(err.message || 'Unable to reach backend.');
    } finally {
      setCheckingLive(false);
    }
  };

  return (
    <div className="space-y-8">
      {/* Welcome Banner */}
      <section className="sat-card flex flex-col justify-between gap-4 p-6 sm:flex-row sm:items-center">
        <div>
          <h2 className="text-xl font-semibold text-[#1E1D1B]">
            Welcome{userSession.name ? `, ${userSession.name}` : ' to SatQuery AI'}
          </h2>
          <p className="mt-1 text-sm text-[#6E685F]">
            Upload a satellite image and ask questions — the router selects the right model automatically.
          </p>
        </div>

        <button
          type="button"
          onClick={() => startMode('single')}
          className="inline-flex shrink-0 items-center gap-2 rounded-xl bg-[#2F5D50] px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#244A3F]"
        >
          <Plus className="h-4 w-4" />
          New Analysis
        </button>
      </section>

      {/* Primary Action Cards */}
      <section className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <button
          type="button"
          onClick={() => startMode('single')}
          className="group sat-card flex flex-col justify-between p-6 text-left transition-colors hover:border-[#2F5D50]"
        >
          <div className="space-y-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#E3EFE9] text-[#2F5D50]">
              <UploadCloud className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-[#1E1D1B]">
                New Satellite Analysis
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-[#6E685F]">
                Upload 1 Sentinel-1 SAR, Sentinel-2 Optical, or GeoTIFF image. The router automatically picks Qwen3-VL, Grounding DINO, or Land-Cover analysis.
              </p>
            </div>
          </div>
          <span className="mt-5 inline-flex items-center gap-1.5 text-xs font-medium text-[#2F5D50]">
            Upload 1 Image <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
          </span>
        </button>

        <button
          type="button"
          onClick={() => startMode('change_detection')}
          className="group sat-card flex flex-col justify-between p-6 text-left transition-colors hover:border-[#8C5E3C]"
        >
          <div className="space-y-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#F5EBD8] text-[#8C5E3C]">
              <GitCompare className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-[#1E1D1B]">
                Change Detection
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-[#6E685F]">
                Upload a Before and After image pair of the same area to compare temporal changes.
              </p>
            </div>
          </div>
          <span className="mt-5 inline-flex items-center gap-1.5 text-xs font-medium text-[#8C5E3C]">
            Compare Two Captures <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
          </span>
        </button>
      </section>

      {/* Model Availability */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#1E1D1B]">Model Status</h3>
            <p className="text-xs text-[#6E685F]">
              {liveModels ? 'Live status from FastAPI' : 'Demo status until backend is connected'}
            </p>
          </div>
          <button
            type="button"
            onClick={handleCheckBackendStatus}
            disabled={checkingLive}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCD3C4] bg-white px-3 py-1.5 text-xs font-medium text-[#4A463F] hover:border-[#2F5D50] hover:text-[#1E1D1B] disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${checkingLive ? 'animate-spin' : ''}`} />
            Refresh Status
          </button>
        </div>

        {liveError && (
          <div className="flex items-center gap-2 rounded-lg border border-[#EBC6C6] bg-[#F7E4E4] p-3 text-xs text-[#8B2E2E]">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{liveError}</span>
          </div>
        )}

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {DEMO_MODEL_CATALOG.map((model) => {
            const liveEntry =
              model.id === 'qwen_vl'
                ? liveModels?.qwen_vl
                : model.id === 'grounding_dino'
                ? liveModels?.grounding_dino
                : null;

            const status = liveEntry
              ? liveEntry.initialization_error
                ? 'error'
                : liveEntry.loaded
                ? 'ready'
                : 'available_on_demand'
              : model.demoStatus;

            const statusLabel = liveEntry
              ? liveEntry.initialization_error
                ? 'Error'
                : liveEntry.loaded
                ? 'Ready'
                : 'On-Demand'
              : model.demoStatusLabel;

            return (
              <ModelCard
                key={model.id}
                name={model.name}
                role={model.role}
                status={status}
                statusLabel={statusLabel}
                endpoint={model.endpoint}
                purposes={model.purposes}
                icon={MODEL_ICONS[model.id]}
              />
            );
          })}
        </div>
      </section>

      {/* Supported Imagery */}
      <section className="sat-card-soft flex flex-wrap items-center justify-between gap-3 px-5 py-4">
        <span className="text-xs font-semibold text-[#4A463F]">Supported Imagery</span>
        <div className="flex flex-wrap gap-2">
          {SUPPORTED_FORMATS.map((fmt) => (
            <span
              key={fmt}
              className="rounded-md border border-[#DCD3C4] bg-white px-2.5 py-1 text-xs text-[#4A463F]"
            >
              {fmt}
            </span>
          ))}
        </div>
      </section>
    </div>
  );
}
