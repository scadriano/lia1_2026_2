import { useState } from "react";
import { AlertTriangle, ChevronDown, ChevronRight } from "lucide-react";
import type { FriendlyError } from "@/lib/errors";

interface ErrorPanelProps {
  error: FriendlyError;
  tone?: "error" | "warning";
  title?: string;
}

/** Friendly message in the UI, technical details tucked into an expandable area. */
export function ErrorPanel({ error, tone = "error", title }: ErrorPanelProps) {
  const [open, setOpen] = useState(false);
  const toneClasses =
    tone === "error"
      ? "border-destructive/40 bg-destructive/10 text-foreground"
      : "border-warning/40 bg-warning/10 text-foreground";

  return (
    <div className={`rounded-md border p-4 ${toneClasses}`}>
      <div className="flex items-start gap-3">
        <AlertTriangle
          className={`mt-0.5 size-4 shrink-0 ${tone === "error" ? "text-destructive" : "text-warning"}`}
        />
        <div className="min-w-0 flex-1">
          {title ? <p className="text-sm font-semibold">{title}</p> : null}
          <p className="text-sm">{error.message}</p>
          {error.details ? (
            <>
              <button
                type="button"
                onClick={() => setOpen((value) => !value)}
                className="mt-2 inline-flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground"
              >
                {open ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
                Technical details
              </button>
              {open ? (
                <pre className="scroll-code mt-2 max-h-64 overflow-auto rounded border border-border bg-background/60 p-3 text-muted-foreground">
                  {error.details}
                </pre>
              ) : null}
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}
