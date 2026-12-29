import type { TelemetryPoint } from "../types";

interface SawtoothSparklineProps {
  points: TelemetryPoint[];
  threshold: number;
  width?: number;
  height?: number;
}

/**
 * Minimal monochrome SVG sparkline rendering the sawtooth wave (`sent_tokens`)
 * overlaid against faint raw un-folded growth (`raw_tokens`) and a subtle
 * hairline fold-threshold reference line.
 */
export function SawtoothSparkline({
  points,
  threshold,
  width = 58,
  height = 18,
}: SawtoothSparklineProps) {
  const padX = 1.5;
  const padY = 2;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  if (points.length === 0) {
    return (
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        className="shrink-0 text-neutral-400 dark:text-neutral-600"
        aria-hidden="true"
      >
        <line
          x1={padX}
          y1={height / 2}
          x2={width - padX}
          y2={height / 2}
          stroke="currentColor"
          strokeWidth="1"
          strokeDasharray="2 2"
        />
      </svg>
    );
  }

  const maxVal = Math.max(
    threshold * 1.1,
    ...points.map((p) => Math.max(p.raw_tokens, p.sent_tokens)),
    1_000,
  );

  const toX = (idx: number) => {
    if (points.length === 1) return padX + innerW;
    return padX + (idx / (points.length - 1)) * innerW;
  };
  const toY = (val: number) => padY + innerH - Math.min(1, val / maxVal) * innerH;

  const sentCoords = points.map((p, i) => `${toX(i).toFixed(1)},${toY(p.sent_tokens).toFixed(1)}`);
  const rawCoords = points.map((p, i) => `${toX(i).toFixed(1)},${toY(p.raw_tokens).toFixed(1)}`);
  const thresholdY = toY(threshold);

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      className="shrink-0 overflow-visible"
      aria-label="Sawtooth context wave"
    >
      {/* Subtle threshold hairline */}
      <line
        x1={padX}
        y1={thresholdY}
        x2={width - padX}
        y2={thresholdY}
        className="stroke-black/[0.14] dark:stroke-white/[0.16]"
        strokeWidth="0.75"
        strokeDasharray="2 2"
      />
      {/* Faint raw context trajectory */}
      {points.length > 1 && (
        <polyline
          fill="none"
          points={rawCoords.join(" ")}
          className="stroke-black/[0.18] dark:stroke-white/[0.20]"
          strokeWidth="1"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}
      {/* Crisp sawtooth sent trajectory */}
      {points.length > 1 ? (
        <polyline
          fill="none"
          points={sentCoords.join(" ")}
          className="stroke-neutral-900 dark:stroke-neutral-100"
          strokeWidth="1.25"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ) : (
        <circle
          cx={toX(0)}
          cy={toY(points[0].sent_tokens)}
          r="1.5"
          className="fill-neutral-900 dark:fill-neutral-100"
        />
      )}
    </svg>
  );
}
