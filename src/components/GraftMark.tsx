import { motion } from "motion/react";

interface GraftMarkProps {
  size?: number;
  className?: string;
}

/** Crisp 1.25px geometric reasoning-branch mark (zero emoji, zero glow). */
export function GraftMark({ size = 13, className }: GraftMarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 14 14"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <path
        d="M3.5 2.5V11.5"
        stroke="currentColor"
        strokeWidth="1.25"
        strokeLinecap="round"
      />
      <path
        d="M3.5 7.5C3.5 5.4 5.1 4 7.3 4H10.5"
        stroke="currentColor"
        strokeWidth="1.25"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="3.5" cy="2.5" r="1.1" fill="currentColor" />
      <circle cx="3.5" cy="11.5" r="1.1" fill="currentColor" />
      <circle cx="10.5" cy="4" r="1.1" fill="currentColor" />
    </svg>
  );
}

interface PruningGlyphProps {
  /** `"pruning"` retracts side branches into a single clean trunk; `"confirmed"` draws checkmark or error cross. */
  phase: "pruning" | "press" | "confirmed";
  isError?: boolean;
}

/**
 * Animated SVG reasoning-branch glyph for State 3 (Lossless Grafting Sequence):
 * side branches retract cleanly along `pathLength` into a crisp trunk, then morph into a
 * `1.25px` SVG checkmark (or crimson error cross on failure) drawing across `180ms`.
 */
export function GraftingGlyph({ phase, isError = false }: PruningGlyphProps) {
  if (phase === "confirmed" && isError) {
    return (
      <svg
        width="14"
        height="14"
        viewBox="0 0 14 14"
        fill="none"
        className="shrink-0 text-rose-800 dark:text-rose-400"
        aria-hidden="true"
      >
        <motion.path
          d="M3.5 3.5L10.5 10.5"
          stroke="currentColor"
          strokeWidth="1.35"
          strokeLinecap="round"
          initial={{ pathLength: 0, opacity: 0.4 }}
          animate={{ pathLength: 1, opacity: 1 }}
          transition={{ duration: 0.14, ease: [0.23, 1, 0.32, 1] }}
        />
        <motion.path
          d="M10.5 3.5L3.5 10.5"
          stroke="currentColor"
          strokeWidth="1.35"
          strokeLinecap="round"
          initial={{ pathLength: 0, opacity: 0.4 }}
          animate={{ pathLength: 1, opacity: 1 }}
          transition={{ duration: 0.14, delay: 0.05, ease: [0.23, 1, 0.32, 1] }}
        />
      </svg>
    );
  }

  if (phase === "confirmed") {
    return (
      <svg
        width="14"
        height="14"
        viewBox="0 0 14 14"
        fill="none"
        className="shrink-0 text-neutral-900 dark:text-neutral-100"
        aria-hidden="true"
      >
        <motion.path
          d="M2.75 7.35L5.65 10.25L11.25 3.95"
          stroke="currentColor"
          strokeWidth="1.35"
          strokeLinecap="round"
          strokeLinejoin="round"
          initial={{ pathLength: 0, opacity: 0.4 }}
          animate={{ pathLength: 1, opacity: 1 }}
          transition={{ duration: 0.18, ease: [0.23, 1, 0.32, 1] }}
        />
      </svg>
    );
  }

  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 14 14"
      fill="none"
      className="shrink-0 text-neutral-900 dark:text-neutral-100"
      aria-hidden="true"
    >
      {/* Left noisy side branch — prunes along pathLength */}
      <motion.path
        d="M7 9.5C7 7.6 5.6 6.2 3.4 6.2H2.5"
        stroke="currentColor"
        strokeWidth="1.25"
        strokeLinecap="round"
        initial={{ pathLength: 1, opacity: 0.65 }}
        animate={{ pathLength: 0, opacity: 0 }}
        transition={{ duration: 0.36, ease: [0.23, 1, 0.32, 1] }}
      />
      {/* Right noisy side branch — prunes along pathLength */}
      <motion.path
        d="M7 6.8C7 5.2 8.4 4.1 10.4 4.1H11.5"
        stroke="currentColor"
        strokeWidth="1.25"
        strokeLinecap="round"
        initial={{ pathLength: 1, opacity: 0.65 }}
        animate={{ pathLength: 0, opacity: 0 }}
        transition={{ duration: 0.42, delay: 0.05, ease: [0.23, 1, 0.32, 1] }}
      />
      {/* Core distilled trunk — strengthens to full crisp vertical vector */}
      <motion.path
        d="M7 11.75V2.25"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeLinecap="round"
        initial={{ pathLength: 0.35, opacity: 0.6 }}
        animate={{ pathLength: 1, opacity: 1 }}
        transition={{ duration: 0.44, ease: [0.23, 1, 0.32, 1] }}
      />
      <motion.circle
        cx="7"
        cy="2.25"
        r="1.25"
        fill="currentColor"
        initial={{ scale: 0.6, opacity: 0.5 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ duration: 0.32, delay: 0.14 }}
      />
    </svg>
  );
}
