import React from 'react';
import { Bot, User, AlertTriangle, Clock, Cpu, Box, BarChart3, GitCompare } from 'lucide-react';
import StatusBadge from './StatusBadge';

export default function ChatMessage({
  message,
  selectedDetectionIndex,
  onSelectDetection,
}) {
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <div className="flex justify-end gap-2.5">
        <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-[#2F5D50] px-4 py-2.5 text-sm text-white sm:max-w-[75%]">
          <p className="leading-relaxed whitespace-pre-wrap">{message.content}</p>
        </div>
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#EFEAE0] text-[#2F5D50]">
          <User className="h-4 w-4" />
        </div>
      </div>
    );
  }

  const {
    content,
    isDemo,
    status,
    routing,
    detections,
    landCover,
    changeDetectionDemo,
    modelInfo,
    processingTime,
    errors,
  } = message;

  return (
    <div className="flex justify-start gap-2.5">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#E4DDD0] bg-white text-[#2F5D50]">
        <Bot className="h-4 w-4" />
      </div>

      <div className="max-w-[90%] flex-1 space-y-3 rounded-2xl rounded-tl-sm border border-[#E4DDD0] bg-white p-4 text-sm sm:max-w-[82%]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#EFEAE0] pb-2">
          <div className="flex flex-wrap items-center gap-2">
            {routing?.selectedAgent && (
              <span className="text-xs font-semibold text-[#2F5D50]">
                {routing.selectedAgent}
              </span>
            )}
            {isDemo && <StatusBadge status="demo" label="Demo" />}
            {status === 'partial' && <StatusBadge status="partial" label="Partial" />}
            {(status === 'error' || status === 'unavailable') && (
              <StatusBadge status="unavailable" label="Unavailable" />
            )}
          </div>

          <div className="flex items-center gap-3 text-[11px] text-[#6E685F]">
            {routing?.endpoint && <span className="font-mono">{routing.endpoint}</span>}
            {typeof processingTime === 'number' && (
              <span className="inline-flex items-center gap-1 font-mono">
                <Clock className="h-3 w-3" />
                {processingTime.toFixed(2)}s
              </span>
            )}
          </div>
        </div>

        {content && (
          <p className="leading-relaxed text-[#1E1D1B] whitespace-pre-wrap">{content}</p>
        )}

        {Array.isArray(detections) && (
          <div className="rounded-lg border border-[#E4DDD0] bg-[#FAF8F4] p-3">
            <div className="mb-2 flex items-center justify-between text-xs font-medium text-[#4A463F]">
              <span className="inline-flex items-center gap-1.5">
                <Box className="h-3.5 w-3.5 text-[#2F5D50]" />
                Detected Objects ({detections.length})
              </span>
              {detections.some((d) => d.isDemoBox) && (
                <span className="text-[11px] text-[#8C5E3C]">Demo Boxes</span>
              )}
            </div>

            {detections.length === 0 ? (
              <p className="text-xs text-[#6E685F]">No objects matched above threshold.</p>
            ) : (
              <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                {detections.map((det, idx) => {
                  const active = selectedDetectionIndex === idx;
                  return (
                    <button
                      key={`${det.label}-${idx}`}
                      type="button"
                      onClick={() => onSelectDetection?.(active ? null : idx)}
                      className={`flex items-center justify-between rounded-md border px-2.5 py-1.5 text-left text-xs transition-colors ${
                        active
                          ? 'border-[#2F5D50] bg-[#E3EFE9] text-[#1E1D1B]'
                          : 'border-[#E4DDD0] bg-white text-[#4A463F] hover:border-[#C7BEB0]'
                      }`}
                    >
                      <span className="truncate font-medium">{det.label}</span>
                      <span className="ml-2 shrink-0 font-mono text-[11px] text-[#2F5D50]">
                        {det.isDemoBox ? 'DEMO' : `${(det.confidence * 100).toFixed(1)}%`}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {landCover && (
          <div className="rounded-lg border border-[#E4DDD0] bg-[#FAF8F4] p-3 space-y-2">
            <div className="flex items-center justify-between text-xs font-medium text-[#4A463F]">
              <span className="inline-flex items-center gap-1.5">
                <BarChart3 className="h-3.5 w-3.5 text-[#284B63]" />
                Land-Cover Statistics
              </span>
              <span className="font-mono text-[11px] text-[#6E685F]">{landCover.source_type}</span>
            </div>

            {landCover.class_percentages ? (
              <div className="space-y-1.5">
                {Object.entries(landCover.class_percentages).map(([cls, pct]) => (
                  <div key={cls} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-[#4A463F]">{cls}</span>
                      <span className="font-mono text-[#2F5D50]">{pct}%</span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#E4DDD0]">
                      <div
                        className="h-full rounded-full bg-[#2F5D50]"
                        style={{ width: `${Math.min(100, pct)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-[#6E685F]">{landCover.scene_description}</p>
            )}
          </div>
        )}

        {changeDetectionDemo && (
          <div className="rounded-lg border border-[#E7D4B1] bg-[#FAF4E8] p-3 space-y-2">
            <div className="flex items-center justify-between text-xs font-medium text-[#7C5318]">
              <span className="inline-flex items-center gap-1.5">
                <GitCompare className="h-3.5 w-3.5" />
                Change Detection (Demo)
              </span>
              <span className="text-[11px]">Backend Pending</span>
            </div>
            <p className="text-xs text-[#4A463F]">{changeDetectionDemo.changeSummary}</p>
          </div>
        )}

        {Array.isArray(errors) && errors.length > 0 && (
          <div className="rounded-lg border border-[#EBC6C6] bg-[#F7E4E4] p-3 space-y-1">
            {errors.map((err, i) => (
              <div key={i} className="flex items-start gap-2 text-xs text-[#8B2E2E]">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{err}</span>
              </div>
            ))}
          </div>
        )}

        {modelInfo && (
          <div className="flex items-center gap-1.5 text-[11px] text-[#8E867B]">
            <Cpu className="h-3 w-3" />
            <span>{modelInfo}</span>
          </div>
        )}
      </div>
    </div>
  );
}
