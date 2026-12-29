import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";

function Pill() {
  return (
    <div
      data-tauri-drag-region
      className="flex h-[30px] w-[76px] items-center justify-center gap-1.5 rounded-full border border-black/10 bg-white/80 px-2.5 text-neutral-900 backdrop-blur-md dark:border-white/15 dark:bg-neutral-900/80 dark:text-neutral-100"
    >
      <svg
        width="12"
        height="12"
        viewBox="0 0 12 12"
        fill="none"
        className="shrink-0"
        aria-hidden="true"
      >
        <path
          d="M3 2.25V9.75M3 6C3 4.34 4.34 3 6 3H8.75"
          stroke="currentColor"
          strokeWidth="1.25"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx="3" cy="2.25" r="1" fill="currentColor" />
        <circle cx="3" cy="9.75" r="1" fill="currentColor" />
        <circle cx="8.75" cy="3" r="1" fill="currentColor" />
      </svg>
      <span className="font-mono text-[11px] font-medium leading-none tabular-nums">
        0.0k
      </span>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Pill />
  </StrictMode>
);
