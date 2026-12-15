import React from 'react';
import { Radar } from 'lucide-react';

export default function Logo({ compact = false }) {
  return (
    <div className="flex items-center gap-2.5 select-none">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#2F5D50] text-[#F6F3EC]">
        <Radar className="h-4 w-4" />
      </div>
      {!compact && (
        <div className="leading-tight">
          <span className="text-sm font-semibold tracking-tight text-[#1E1D1B]">
            SatQuery AI
          </span>
        </div>
      )}
    </div>
  );
}
