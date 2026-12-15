import React from 'react';
import { Menu, Trash2 } from 'lucide-react';
import { useLocation, useNavigate } from 'react-router-dom';
import StatusBadge from './StatusBadge';
import { useAnalysis } from '../context/AnalysisContext';

const PAGE_TITLES = {
  '/dashboard': 'Dashboard',
  '/upload': 'New Analysis',
  '/workspace': 'AI Workspace',
  '/router': 'Agentic Router',
  '/settings': 'Settings',
};

export default function Navbar({ onMenuClick }) {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const { primaryImage, secondaryImage, clearSession, apiConfig, setApiConfig } = useAnalysis();

  const title = PAGE_TITLES[pathname] || 'SatQuery AI';
  const hasSessionImages = Boolean(primaryImage || secondaryImage);

  const handleEndSession = () => {
    clearSession();
    navigate('/upload');
  };

  return (
    <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-[#E4DDD0] bg-[#F6F3EC]/90 px-4 backdrop-blur-md sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onMenuClick}
          className="rounded-lg border border-[#DCD3C4] bg-white p-2 text-[#4A463F] hover:text-[#1E1D1B] lg:hidden"
          aria-label="Open navigation"
        >
          <Menu className="h-5 w-5" />
        </button>
        <h1 className="text-base font-semibold text-[#1E1D1B]">{title}</h1>
      </div>

      <div className="flex items-center gap-2.5">
        <button
          type="button"
          onClick={() =>
            setApiConfig((prev) => ({ ...prev, demoMode: !prev.demoMode }))
          }
          title="Toggle Demo Mode / Live FastAPI Backend"
          className="cursor-pointer"
        >
          <StatusBadge
            status={apiConfig.demoMode ? 'demo' : 'ready'}
            label={apiConfig.demoMode ? 'Demo Mode' : 'Live Backend'}
          />
        </button>

        {hasSessionImages && (
          <button
            type="button"
            onClick={handleEndSession}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCD3C4] bg-white px-2.5 py-1.5 text-xs font-medium text-[#4A463F] transition-colors hover:border-[#D4B4B4] hover:bg-[#F7E4E4] hover:text-[#8B2E2E]"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">End Session</span>
          </button>
        )}
      </div>
    </header>
  );
}
