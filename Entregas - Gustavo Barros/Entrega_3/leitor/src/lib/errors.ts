export interface FriendlyError {
  message: string;
  details?: string;
}

/** Turns any thrown value into a user-facing message plus technical details. */
export function toFriendlyError(error: unknown, fallback = "Something went wrong."): FriendlyError {
  if (error && typeof error === "object" && "message" in error) {
    const err = error as { message?: unknown; details?: unknown; stack?: unknown };
    const message = typeof err.message === "string" && err.message ? err.message : fallback;
    const details =
      typeof err.details === "string" && err.details
        ? err.details
        : typeof err.stack === "string"
          ? err.stack
          : undefined;
    return { message, details };
  }
  return { message: fallback, details: String(error) };
}
