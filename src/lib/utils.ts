/**
 * Normalize Tauri 2 IPC rejections (Rust `Result<T, String>` rejects with a raw `string`),
 * standard `Error` instances, and unknown thrown values into a user-readable message.
 */
export function formatError(err: unknown, fallback: string): string {
  if (typeof err === "string") {
    const trimmed = err.trim();
    return trimmed.length > 0 ? trimmed : fallback;
  }
  if (err instanceof Error) {
    const trimmed = err.message.trim();
    return trimmed.length > 0 ? trimmed : fallback;
  }
  if (err && typeof err === "object" && "message" in err) {
    const msg = (err as { message?: unknown }).message;
    if (typeof msg === "string" && msg.trim().length > 0) {
      return msg.trim();
    }
  }
  return fallback;
}

/**
 * Copy text to clipboard reliably across browsers and macOS Tauri WKWebView (`tauri://`),
 * falling back to an offscreen `<textarea>` + `document.execCommand("copy")` when the
 * Async Clipboard API is unavailable or denied.
 */
export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback
    }
  }

  if (typeof document === "undefined") {
    return false;
  }

  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.top = "-9999px";
  textarea.style.left = "-9999px";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);

  const selection = document.getSelection();
  const prevRange =
    selection && selection.rangeCount > 0 ? selection.getRangeAt(0) : null;

  try {
    textarea.focus();
    textarea.select();
    textarea.setSelectionRange(0, text.length);
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    document.body.removeChild(textarea);
    if (selection && prevRange) {
      selection.removeAllRanges();
      selection.addRange(prevRange);
    }
  }
}
