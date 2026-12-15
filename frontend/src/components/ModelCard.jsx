import React from 'react';
import StatusBadge from './StatusBadge';

export default function ModelCard({
  name,
  role,
  status,
  statusLabel,
  endpoint,
  purposes = [],
  icon: Icon,
  highlighted = false,
}) {
  return (
    <div
      className={`sat-card flex flex-col justify-between p-4 transition-colors ${
        highlighted ? 'border-[#2F5D50] bg-[#FAF9F5]' : ''
      }`}
    >
      <div>
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2.5">
            {Icon && (
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#EFEAE0] text-[#2F5D50]">
                <Icon className="h-4 w-4" />
              </div>
            )}
            <div>
              <h3 className="text-sm font-semibold text-[#1E1D1B]">{name}</h3>
              {role && <p className="text-xs text-[#6E685F]">{role}</p>}
            </div>
          </div>
          <StatusBadge status={status} label={statusLabel} />
        </div>

        {purposes.length > 0 && (
          <ul className="mt-3 space-y-1 text-xs text-[#4A463F]">
            {purposes.map((item) => (
              <li key={item} className="flex items-center gap-2">
                <span className="h-1 w-1 shrink-0 rounded-full bg-[#8C5E3C]" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        )}
      </div>

      {endpoint && (
        <div className="mt-3 border-t border-[#EFEAE0] pt-2.5 text-[11px] font-mono text-[#6E685F]">
          {endpoint}
        </div>
      )}
    </div>
  );
}
