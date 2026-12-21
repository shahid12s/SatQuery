import React from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import {
  LayoutDashboard,
  UploadCloud,
  MessageSquare,
  GitBranch,
  ScanSearch,
  Settings,
  LogOut,
  X,
} from 'lucide-react';

import Logo from './Logo';
import { useAnalysis } from '../context/AnalysisContext';

const NAV_ITEMS = [
  { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/upload', label: 'New Analysis', icon: UploadCloud },
  { to: '/workspace', label: 'AI Workspace', icon: MessageSquare },
  { to: '/router', label: 'Agentic Router', icon: GitBranch },
  { to: '/change-detection', label: 'Change Detection', icon: ScanSearch },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export default function Sidebar({ open, onClose }) {
  const { logout, userSession } = useAnalysis();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    onClose?.();
    navigate('/login');
  };

  return (
    <>
      {open && (
        <div
          className="fixed inset-0 z-40 bg-black/25 backdrop-blur-xs lg:hidden"
          onClick={onClose}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-60 flex-col border-r border-[#E4DDD0] bg-[#EFEAE0] transition-transform duration-200 lg:static lg:translate-x-0 ${
          open ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-[#E4DDD0] px-5">
          <Logo />

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[#6E685F] hover:bg-[#E4DDD0] hover:text-[#1E1D1B] lg:hidden"
            aria-label="Close sidebar"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 px-3 py-4">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              onClick={() => onClose?.()}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-white text-[#1E1D1B] shadow-xs border border-[#E4DDD0]'
                    : 'text-[#6E685F] hover:bg-[#E6E0D3] hover:text-[#1E1D1B] border border-transparent'
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="space-y-2.5 border-t border-[#E4DDD0] p-3">
          <p className="px-2 text-[11px] text-[#7D766C]">
            Temporary session only. Clears on logout.
          </p>

          {userSession.email && (
            <div className="px-2 text-xs text-[#6E685F] truncate">
              {userSession.email}
            </div>
          )}

          <button
            type="button"
            onClick={handleLogout}
            className="flex w-full items-center gap-2.5 rounded-lg border border-[#DCD3C4] bg-white px-3 py-2 text-sm font-medium text-[#4A463F] transition-colors hover:border-[#D4B4B4] hover:bg-[#F7E4E4] hover:text-[#8B2E2E]"
          >
            <LogOut className="h-4 w-4" />
            <span>Logout</span>
          </button>
        </div>
      </aside>
    </>
  );
}