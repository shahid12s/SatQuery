import React from 'react';
import { Bot, User, AlertTriangle, Clock, Box, GitBranch, GitCompare } from 'lucide-react';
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
    question,
    detectedIntent,
    selectedModel,
    reason,
    status,
    content,
    detections,
    extractedPrompt,
    overlayPngBase64,
    percentChanged,
    numRegions,
    changeConfidence,
    processingTime,
    error,
  } = message;

  return (
    <div className="flex justify-start gap-2.5">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#E4DDD0] bg-white text-[#2F5D50]">
        <Bot className="h-4 w-4" />
      </div>

      <div className="max-w-[92%] flex-1 space-y-3 rounded-2xl rounded-tl-sm border border-[#E4DDD0] bg-white p-4 text-sm sm:max-w-[85%]">
        {/* Header: Model + Execution Status */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#EFEAE0] pb-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <GitBranch className="h-3.5 w-3.5 text-[#2F5D50]" />
            <span className="text-xs font-semibold text-[#1E1D1B]">
              {selectedModel || 'Agentic Router'}
            </span>
            <StatusBadge status={status || 'selected'} />
          </div>

          {typeof processingTime === 'number' && (
            <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[#6E685F]">
              <Clock className="h-3 w-3" />
              {processingTime.toFixed(2)}s
            </span>
          )}
        </div>

        {/* Structured Routing Metadata */}
        <div className="grid grid-cols-1 gap-2 rounded-lg border border-[#EFEAE0] bg-[#FAF8F4] p-3 text-xs sm:grid-cols-2">
          {question && (
            <div className="sm:col-span-2">
              <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
                Question
              </span>
              <p className="text-[#1E1D1B]">{question}</p>
            </div>
          )}
          <div>
            <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
              Detected Intent
            </span>
            <p className="font-mono text-[#2F5D50]">{detectedIntent || 'pending'}</p>
          </div>
          <div>
            <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
              Selected Model
            </span>
            <p className="font-medium text-[#1E1D1B]">{selectedModel || 'None'}</p>
          </div>
          {reason && (
            <div className="sm:col-span-2">
              <span className="text-[10px] font-medium uppercase tracking-wider text-[#8E867B]">
                Selection Reason
              </span>
              <p className="text-[#4A463F]">{reason}</p>
            </div>
          )}
        </div>

        {/* Final Result */}
        {content && (
          <p className="leading-relaxed text-[#1E1D1B] whitespace-pre-wrap">{content}</p>
        )}

        {/* Detected Objects */}
        {Array.isArray(detections) && (
          <div className="rounded-lg border border-[#E4DDD0] bg-[#FAF8F4] p-3">
            <div className="mb-2 flex items-center justify-between text-xs font-medium text-[#4A463F]">
              <span className="inline-flex items-center gap-1.5">
                <Box className="h-3.5 w-3.5 text-[#2F5D50]" />
                Detected Objects ({detections.length})
              </span>
              {extractedPrompt && (
                <span className="font-mono text-[11px] text-[#6E685F]">
                  prompt: {extractedPrompt}
                </span>
              )}
            </div>

            {detections.length === 0 ? (
              <p className="text-xs text-[#6E685F]">No objects matched above confidence threshold.</p>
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
                        {`${(det.confidence * 100).toFixed(1)}%`}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* Change Detection Metrics & Overlay */}
        {(overlayPngBase64 || typeof percentChanged === 'number') && (
          <div className="rounded-lg border border-[#E4DDD0] bg-[#FAF8F4] p-3 space-y-2.5">
            <div className="flex items-center justify-between text-xs font-medium text-[#4A463F]">
              <span className="inline-flex items-center gap-1.5">
                <GitCompare className="h-3.5 w-3.5 text-[#8C5E3C]" />
                Change Detection Output
              </span>
              {typeof changeConfidence === 'number' && (
                <span className="font-mono text-[11px] text-[#2F5D50]">
                  conf: {(changeConfidence * 100).toFixed(1)}%
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              {typeof percentChanged === 'number' && (
                <div className="rounded-md border border-[#E4DDD0] bg-white px-2.5 py-1.5">
                  <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                    Changed Area
                  </span>
                  <span className="font-mono font-medium text-[#1E1D1B]">
                    {percentChanged}%
                  </span>
                </div>
              )}
              {typeof numRegions === 'number' && (
                <div className="rounded-md border border-[#E4DDD0] bg-white px-2.5 py-1.5">
                  <span className="block text-[10px] uppercase tracking-wider text-[#8E867B]">
                    Regions
                  </span>
                  <span className="font-mono font-medium text-[#1E1D1B]">
                    {numRegions}
                  </span>
                </div>
              )}
            </div>

            {overlayPngBase64 && (
              <img
                src={`data:image/png;base64,${overlayPngBase64}`}
                alt="Detected changes overlay"
                className="w-full rounded-lg border border-[#E4DDD0] bg-white"
              />
            )}
          </div>
        )}

        {/* Unavailable / Error Details */}
        {error && (
          <div className="flex items-start gap-2 rounded-lg border border-[#EBC6C6] bg-[#F7E4E4] p-3 text-xs text-[#8B2E2E]">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>
    </div>
  );
}
