import React from 'react';
import { Send, Loader2 } from 'lucide-react';

export default function ChatInput({
  value,
  onChange,
  onSubmit,
  disabled = false,
  loading = false,
  placeholder = 'Ask a question about this satellite image...',
}) {
  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!disabled && !loading && value.trim()) {
        onSubmit();
      }
    }
  };

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (!disabled && !loading && value.trim()) {
          onSubmit();
        }
      }}
      className="flex items-end gap-2 rounded-xl border border-[#DCD3C4] bg-white p-2 focus-within:border-[#2F5D50]"
    >
      <textarea
        rows={2}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
        disabled={disabled || loading}
        placeholder={placeholder}
        className="max-h-32 min-h-[44px] flex-1 resize-none bg-transparent px-2.5 py-2 text-sm text-[#1E1D1B] placeholder-[#9B9387] focus:outline-none disabled:opacity-50"
      />
      <button
        type="submit"
        disabled={disabled || loading || !value.trim()}
        className="inline-flex h-10 shrink-0 items-center gap-2 rounded-lg bg-[#2F5D50] px-4 text-xs font-medium text-white transition-colors hover:bg-[#244A3F] disabled:cursor-not-allowed disabled:bg-[#E4DDD0] disabled:text-[#8E867B]"
      >
        {loading ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" />
            <span className="hidden sm:inline">Running</span>
          </>
        ) : (
          <>
            <Send className="h-4 w-4" />
            <span className="hidden sm:inline">Send</span>
          </>
        )}
      </button>
    </form>
  );
}
