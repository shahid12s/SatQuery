import React, { useState } from 'react';
import { Server, CheckCircle2, AlertCircle, Trash2, RefreshCw } from 'lucide-react';
import StatusBadge from '../components/StatusBadge';
import { useAnalysis } from '../context/AnalysisContext';
import { fetchBackendHealth } from '../services/modelService';

export default function Settings() {
  const { apiConfig, setApiConfig, clearSession } = useAnalysis();
  const [testing, setTesting] = useState(false);
  const [healthResult, setHealthResult] = useState(null);
  const [testError, setTestError] = useState('');
  const [clearedMsg, setClearedMsg] = useState(false);

  const handleTestConnection = async () => {
    setTesting(true);
    setTestError('');
    setHealthResult(null);
    try {
      const h = await fetchBackendHealth(apiConfig.baseUrl);
      setHealthResult(h);
    } catch (err) {
      setTestError(err.message || 'Connection failed.');
    } finally {
      setTesting(false);
    }
  };

  const handleClearSession = () => {
    clearSession();
    setClearedMsg(true);
    setTimeout(() => setClearedMsg(false), 3000);
  };

  return (
    <div className="max-w-2xl space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-[#1E1D1B]">Settings</h2>
        <p className="mt-1 text-xs text-[#6E685F]">
          Switch between Demo Mode and your FastAPI backend. Stored in memory only.
        </p>
      </div>

      <div className="sat-card p-6 space-y-5">
        <div className="flex items-center justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-[#1E1D1B]">Mode</h3>
            <p className="text-xs text-[#6E685F]">
              Turn Demo Mode off to send real requests to FastAPI.
            </p>
          </div>
          <button
            type="button"
            onClick={() =>
              setApiConfig((prev) => ({ ...prev, demoMode: !prev.demoMode }))
            }
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
              apiConfig.demoMode
                ? 'border-[#DFD7C8] bg-[#EFEAE0] text-[#5B5449]'
                : 'border-[#C5DFD2] bg-[#E3EFE9] text-[#1F4E3D]'
            }`}
          >
            {apiConfig.demoMode ? 'Demo Mode' : 'Live FastAPI'}
          </button>
        </div>

        <div className="border-t border-[#EFEAE0] pt-4 space-y-4">
          <div>
            <label htmlFor="api-base-url" className="block text-xs font-medium text-[#4A463F]">
              FastAPI URL
            </label>
            <div className="mt-1.5 flex gap-2">
              <input
                id="api-base-url"
                type="url"
                value={apiConfig.baseUrl}
                onChange={(e) =>
                  setApiConfig((prev) => ({ ...prev, baseUrl: e.target.value }))
                }
                className="flex-1 rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-3 py-2 font-mono text-xs text-[#1E1D1B] focus:border-[#2F5D50] focus:bg-white focus:outline-none"
              />
              <button
                type="button"
                onClick={handleTestConnection}
                disabled={testing}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCD3C4] bg-white px-3 py-2 text-xs font-medium text-[#4A463F] hover:border-[#2F5D50] disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${testing ? 'animate-spin' : ''}`} />
                Test
              </button>
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="dino-threshold" className="font-medium text-[#4A463F]">
                Detection Threshold
              </label>
              <span className="font-mono text-[#2F5D50]">
                {apiConfig.confidenceThreshold.toFixed(2)}
              </span>
            </div>
            <input
              id="dino-threshold"
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={apiConfig.confidenceThreshold}
              onChange={(e) =>
                setApiConfig((prev) => ({
                  ...prev,
                  confidenceThreshold: Number(e.target.value),
                }))
              }
              className="mt-2 h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-[#E4DDD0] accent-[#2F5D50]"
            />
          </div>
        </div>

        {testError && (
          <div className="flex items-center gap-2 rounded-lg border border-[#EBC6C6] bg-[#F7E4E4] p-3 text-xs text-[#8B2E2E]">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{testError}</span>
          </div>
        )}

        {healthResult && (
          <div className="rounded-lg border border-[#C5DFD2] bg-[#E3EFE9] p-3 text-xs text-[#1F4E3D] flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <Server className="h-4 w-4" />
              Connected ({healthResult.device})
            </span>
            <StatusBadge status="ready" label={healthResult.status} />
          </div>
        )}
      </div>

      <div className="sat-card p-5 flex items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-semibold text-[#1E1D1B]">Clear Session</h3>
          <p className="text-xs text-[#6E685F]">Remove active image and chat messages.</p>
        </div>
        <button
          type="button"
          onClick={handleClearSession}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#EBC6C6] bg-[#F7E4E4] px-3.5 py-2 text-xs font-medium text-[#8B2E2E] hover:bg-[#F2D5D5]"
        >
          {clearedMsg ? (
            <>
              <CheckCircle2 className="h-4 w-4 text-[#2F5D50]" />
              <span>Cleared</span>
            </>
          ) : (
            <>
              <Trash2 className="h-4 w-4" />
              <span>Clear</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}
