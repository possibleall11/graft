import { useEffect, useRef } from "react";
import { formatCompactTokens, isSessionBloated, toolBadge } from "../lib/format";
import type {
  ActiveSessionView,
  OfficeRoomView,
  SessionLiveness,
  SubagentStatus,
  ToolKind,
} from "../types";
import "./cartoon-office.css";

/** 24-hour teammate standby window: keeps same-day/overnight collaborators seated together. */
export const TEAMMATE_STANDBY_WINDOW_MS = 24 * 60 * 60 * 1000;

/**
 * Resolves ALL participating sessions that should represent a Goal/room together:
 * - Always includes ALL `is_active` sessions whose liveness is `"running"` or `"recent"`
 *   (backend uses a 6-hour recent window), PLUS any `"idle"` teammates in the same Goal
 *   whose `last_event_at` is within 24 hours (so earlier-today/overnight collaborators stay
 *   seated together at the Round Table as calm standby teammates, while ancient >24h ghosts
 *   stay excluded).
 * - Only if a room has 0 sessions within 24h (e.g. an archived/hibernating room in `休眠工位`),
 *   falls back to up to 6 most recent active sessions of that room.
 */
export function getRoomDisplaySessions(room: OfficeRoomView): ActiveSessionView[] {
  const now = Date.now();
  const participating = room.sessions.filter((sv) => {
    if (!sv.session.is_active) return false;
    const liveness = sv.liveness ?? room.liveness;
    if (liveness !== "idle") return true;
    const ts = Date.parse(sv.session.last_event_at);
    return Number.isFinite(ts) && now - ts <= TEAMMATE_STANDBY_WINDOW_MS;
  });
  if (participating.length > 0) return participating;

  const activeAny = room.sessions.filter((sv) => sv.session.is_active);
  if (activeAny.length > 0) return activeAny.slice(0, 6);
  return room.sessions.slice(0, 6);
}

/**
 * Assigns distinct numbered coworker labels (`AGY·1`, `AGY·2`, `CDX`, `CLD`) whenever 2+
 * participating sessions in the same room share a `ToolKind`.
 */
export function buildCoworkerLabelMap(
  sessions: ActiveSessionView[],
): Map<string, string> {
  const totals = new Map<ToolKind, number>();
  for (const sv of sessions) {
    totals.set(sv.session.tool, (totals.get(sv.session.tool) ?? 0) + 1);
  }
  const seen = new Map<ToolKind, number>();
  const labels = new Map<string, string>();
  for (const sv of sessions) {
    const base = toolBadge(sv.session.tool);
    if ((totals.get(sv.session.tool) ?? 0) >= 2) {
      const nextIdx = (seen.get(sv.session.tool) ?? 0) + 1;
      seen.set(sv.session.tool, nextIdx);
      labels.set(sv.session.id, `${base}·${nextIdx}`);
    } else {
      labels.set(sv.session.id, base);
    }
  }
  return labels;
}

// =============================================================================
// Tool Character Palette & Labels
// =============================================================================

export function getToolAccentClasses(tool: ToolKind): {
  badge: string;
  bar: string;
  ring: string;
} {
  switch (tool) {
    case "antigravity":
      return {
        badge:
          "border-indigo-500/25 bg-indigo-500/10 text-indigo-700 dark:border-indigo-400/30 dark:bg-indigo-400/15 dark:text-indigo-200",
        bar: "bg-indigo-500 dark:bg-indigo-400",
        ring: "ring-indigo-400/40",
      };
    case "codex":
      return {
        badge:
          "border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:border-emerald-400/30 dark:bg-emerald-400/15 dark:text-emerald-200",
        bar: "bg-emerald-500 dark:bg-emerald-400",
        ring: "ring-emerald-400/40",
      };
    case "claude":
      return {
        badge:
          "border-orange-500/25 bg-orange-500/10 text-orange-700 dark:border-orange-400/30 dark:bg-orange-400/15 dark:text-orange-200",
        bar: "bg-orange-500 dark:bg-orange-400",
        ring: "ring-orange-400/40",
      };
    case "human":
      return {
        badge:
          "border-neutral-400/25 bg-neutral-500/10 text-neutral-700 dark:border-neutral-500/30 dark:bg-neutral-500/15 dark:text-neutral-200",
        bar: "bg-neutral-500 dark:bg-neutral-400",
        ring: "ring-neutral-400/40",
      };
  }
}

export function livenessLabel(liveness: SessionLiveness, standby = false): string {
  switch (liveness) {
    case "running":
      return "工作中";
    case "recent":
      return "近期活跃";
    case "idle":
      return standby ? "今日待命" : "休眠中";
  }
}

export function subagentStatusLabel(status: SubagentStatus): string {
  switch (status) {
    case "working":
      return "运行中";
    case "waiting":
      return "待命中";
    case "completed":
      return "刚完成";
  }
}

// =============================================================================
// 1. Main AI Cartoon Characters (AGY Space Cat / CDX Retro Bot / CLD Owl-Fox)
// =============================================================================

export interface ToolCartoonAvatarProps {
  tool: ToolKind;
  liveness?: SessionLiveness;
  standby?: boolean;
  bloated?: boolean;
  size?: number;
  compact?: boolean;
  animDelayMs?: number;
  className?: string;
}

export function ToolCartoonAvatar({
  tool,
  liveness = "running",
  standby = false,
  bloated = false,
  size = 44,
  compact = false,
  animDelayMs = 0,
  className,
}: ToolCartoonAvatarProps) {
  switch (tool) {
    case "antigravity":
      return (
        <SpaceCatSprite
          liveness={liveness}
          standby={standby}
          bloated={bloated}
          size={size}
          compact={compact}
          animDelayMs={animDelayMs}
          className={className}
        />
      );
    case "codex":
      return (
        <TerminalBotSprite
          liveness={liveness}
          standby={standby}
          bloated={bloated}
          size={size}
          compact={compact}
          animDelayMs={animDelayMs}
          className={className}
        />
      );
    case "claude":
      return (
        <CraftsmanOwlFoxSprite
          liveness={liveness}
          standby={standby}
          bloated={bloated}
          size={size}
          compact={compact}
          animDelayMs={animDelayMs}
          className={className}
        />
      );
    default:
      return (
        <SpaceCatSprite
          liveness={liveness}
          standby={standby}
          bloated={bloated}
          size={size}
          compact={compact}
          animDelayMs={animDelayMs}
          className={className}
        />
      );
  }
}

interface CharacterSpriteProps {
  liveness: SessionLiveness;
  standby: boolean;
  bloated: boolean;
  size: number;
  compact: boolean;
  animDelayMs: number;
  className?: string;
}

/**
 * Antigravity (`AGY`): Zero-Gravity Space Cat
 * Indigo/sky cosmic cat with floating orbit halo, blinking eyes, wiggly typing paws on
 * a glowing holo-pad when `running`, calm relaxed standby at table when `standby`,
 * curled nap + Zzz when sleeping `idle`, sweat drop when `bloated`.
 */
function SpaceCatSprite({
  liveness,
  standby,
  bloated,
  size,
  compact,
  animDelayMs,
  className,
}: CharacterSpriteProps) {
  const isRunning = liveness === "running";
  const isIdle = liveness === "idle";
  const isSleeping = isIdle && !standby;
  const isStandby = isIdle && standby;
  const delayStyle = animDelayMs > 0 ? { animationDelay: `${animDelayMs}ms` } : undefined;
  const bodyAnim = isRunning
    ? "office-cat-float"
    : liveness === "recent"
      ? "office-recent-breathe"
      : isStandby
        ? "office-standby-breathe"
        : "";

  return (
    <svg
      width={size}
      height={size}
      viewBox={compact ? "5 1 40 36" : "0 0 48 48"}
      fill="none"
      className={className}
      aria-hidden="true"
    >
      {/* Ground anti-gravity shadow */}
      {!compact && (
        <ellipse
          cx="24"
          cy="44.5"
          rx={isSleeping ? 11 : 9}
          ry="2"
          fill="#4338CA"
          fillOpacity="0.16"
        />
      )}

      <g className={bodyAnim} style={delayStyle}>
        {/* Floating Zero-Gravity Orbit Halo + Star */}
        <g className={isIdle ? "" : "office-cat-halo"} style={delayStyle}>
          <ellipse
            cx="24"
            cy="9.2"
            rx="10.8"
            ry="2.6"
            stroke="#38BDF8"
            strokeWidth="1.6"
            strokeDasharray="16 4"
            transform="rotate(-7 24 9.2)"
          />
          <circle cx="34.5" cy="8.2" r="1.6" fill="#FDE047" stroke="#4338CA" strokeWidth="0.9" />
        </g>

        {/* Cat Ears */}
        <path
          d="M14.5 19L12.5 9.8C12.3 8.9 13.3 8.3 14.1 8.8L20.5 13.4Z"
          fill="#EEF2FF"
          stroke="#2E2564"
          strokeWidth="1.6"
          strokeLinejoin="round"
        />
        <path d="M15.2 16.5L14.3 11.6L18.4 14.4Z" fill="#F9A8D4" />

        <path
          d="M33.5 19L35.5 9.8C35.7 8.9 34.7 8.3 33.9 8.8L27.5 13.4Z"
          fill="#EEF2FF"
          stroke="#2E2564"
          strokeWidth="1.6"
          strokeLinejoin="round"
        />
        <path d="M32.8 16.5L33.7 11.6L29.6 14.4Z" fill="#F9A8D4" />

        {/* Torso / Spacesuit (full pose) */}
        {!compact && (
          <g>
            {isSleeping ? (
              /* Cozy curled napping body + wrapped tail */
              <g>
                <ellipse
                  cx="24"
                  cy="35.5"
                  rx="11"
                  ry="6.5"
                  fill="#E0E7FF"
                  stroke="#2E2564"
                  strokeWidth="1.6"
                />
                <path
                  d="M33 35.5C36.5 35.5 37.5 39.5 32.5 40.5C28 41.3 24 40.5 21 39.5"
                  stroke="#6366F1"
                  strokeWidth="3.2"
                  strokeLinecap="round"
                />
                <path
                  d="M33 35.5C36.5 35.5 37.5 39.5 32.5 40.5C28 41.3 24 40.5 21 39.5"
                  stroke="#2E2564"
                  strokeWidth="1.1"
                  strokeLinecap="round"
                  strokeDasharray="1 0"
                  opacity="0.35"
                />
              </g>
            ) : (
              <g>
                {/* Floating spacesuit torso */}
                <path
                  d="M16.5 29.5C16.5 27.5 31.5 27.5 31.5 29.5L32.8 36.8C32.8 38.8 29 40 24 40C19 40 15.2 38.8 15.2 36.8Z"
                  fill="#6366F1"
                  stroke="#2E2564"
                  strokeWidth="1.6"
                  strokeLinejoin="round"
                />
                {/* Suit collar & chest star core */}
                <rect x="19" y="29" width="10" height="2.4" rx="1.2" fill="#38BDF8" />
                <circle cx="24" cy="34.2" r="2.1" fill="#BAE6FD" stroke="#2E2564" strokeWidth="1" />
                {/* Wagging cosmic tail */}
                <g className={isRunning ? "office-cat-tail" : ""} style={delayStyle}>
                  <path
                    d="M32 35.5C36.2 35 38 31.5 36.5 29"
                    stroke="#6366F1"
                    strokeWidth="2.8"
                    strokeLinecap="round"
                  />
                  <circle cx="36.5" cy="28.8" r="1.4" fill="#38BDF8" />
                </g>
              </g>
            )}
          </g>
        )}

        {/* Plump Cat Head */}
        <ellipse
          cx="24"
          cy="21.5"
          rx="11.2"
          ry="9.2"
          fill="#EEF2FF"
          stroke="#2E2564"
          strokeWidth="1.65"
        />
        {/* Forehead cosmic stripe */}
        <path
          d="M22 13V15.5M24 12.6V16M26 13V15.5"
          stroke="#818CF8"
          strokeWidth="1.3"
          strokeLinecap="round"
        />

        {/* Rosy Cheeks */}
        <ellipse
          cx="16.2"
          cy="24.2"
          rx="2.1"
          ry="1.1"
          fill={bloated ? "#FB7185" : "#F9A8D4"}
          fillOpacity={bloated ? "0.8" : "0.7"}
        />
        <ellipse
          cx="31.8"
          cy="24.2"
          rx="2.1"
          ry="1.1"
          fill={bloated ? "#FB7185" : "#F9A8D4"}
          fillOpacity={bloated ? "0.8" : "0.7"}
        />

        {/* Whiskers */}
        <path
          d="M11.8 22.2L14.5 22.6M11.5 24.4L14.3 24.2M36.2 22.2L33.5 22.6M36.5 24.4L33.7 24.2"
          stroke="#4338CA"
          strokeWidth="1.1"
          strokeLinecap="round"
          opacity="0.7"
        />

        {/* Eyes & Mouth by State */}
        {isSleeping ? (
          <g>
            {/* Peaceful closed sleeping eyes */}
            <path
              d="M17.5 21.5C18.5 23 20.5 23 21.5 21.5"
              stroke="#2E2564"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
            <path
              d="M26.5 21.5C27.5 23 29.5 23 30.5 21.5"
              stroke="#2E2564"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
            <path
              d="M22.8 24.5Q24 25.6 25.2 24.5"
              stroke="#2E2564"
              strokeWidth="1.25"
              strokeLinecap="round"
            />
          </g>
        ) : isStandby ? (
          <g>
            {/* Relaxed calm standby eyes at the table */}
            <ellipse cx="19.4" cy="21.4" rx="1.7" ry="1.6" fill="#2E2564" fillOpacity="0.86" />
            <ellipse cx="28.6" cy="21.4" rx="1.7" ry="1.6" fill="#2E2564" fillOpacity="0.86" />
            <circle cx="18.9" cy="20.8" r="0.6" fill="#FFFFFF" />
            <circle cx="28.1" cy="20.8" r="0.6" fill="#FFFFFF" />
            <path
              d="M22.4 24.5Q24 25.4 25.6 24.5"
              stroke="#2E2564"
              strokeWidth="1.25"
              strokeLinecap="round"
            />
          </g>
        ) : bloated ? (
          <g>
            {/* Worried wide bloated eyes + tiny 'o' mouth */}
            <path
              d="M17.6 18.2L21.2 19.2M30.4 18.2L26.8 19.2"
              stroke="#2E2564"
              strokeWidth="1.25"
              strokeLinecap="round"
            />
            <circle cx="19.5" cy="21.5" r="2.1" fill="#2E2564" />
            <circle cx="28.5" cy="21.5" r="2.1" fill="#2E2564" />
            <circle cx="18.9" cy="20.8" r="0.75" fill="#FFFFFF" />
            <circle cx="27.9" cy="20.8" r="0.75" fill="#FFFFFF" />
            <ellipse
              cx="24"
              cy="25.2"
              rx="1.5"
              ry="1.2"
              fill="#FDA4AF"
              stroke="#2E2564"
              strokeWidth="1.1"
            />
          </g>
        ) : (
          <g>
            {/* Happy blinking cosmic cat eyes */}
            <g className="office-eye-blink" style={delayStyle}>
              <ellipse cx="19.4" cy="21.2" rx="1.95" ry="2.2" fill="#2E2564" />
              <ellipse cx="28.6" cy="21.2" rx="1.95" ry="2.2" fill="#2E2564" />
              <circle cx="18.8" cy="20.4" r="0.75" fill="#FFFFFF" />
              <circle cx="28.0" cy="20.4" r="0.75" fill="#FFFFFF" />
            </g>
            {/* Cute :3 cat mouth */}
            <path
              d="M21.8 24.3Q22.9 25.7 24 24.3Q25.1 25.7 26.2 24.3"
              stroke="#2E2564"
              strokeWidth="1.3"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </g>
        )}

        {/* Mini Floating Holo-Pad & Wiggly Typing Paws when running */}
        {!compact && isRunning && (
          <g>
            <g className="office-holo-glow">
              <rect
                x="14.5"
                y="37.2"
                width="19"
                height="5.2"
                rx="2"
                fill="#0EA5E9"
                fillOpacity="0.22"
                stroke="#38BDF8"
                strokeWidth="1.25"
              />
              <line
                x1="17.5"
                y1="39.8"
                x2="23.5"
                y2="39.8"
                stroke="#38BDF8"
                strokeWidth="1.2"
                strokeLinecap="round"
              />
              <line
                x1="25.5"
                y1="39.8"
                x2="30.5"
                y2="39.8"
                stroke="#818CF8"
                strokeWidth="1.2"
                strokeLinecap="round"
              />
            </g>
            <ellipse
              cx="19"
              cy="36.8"
              rx="2.6"
              ry="1.9"
              fill="#EEF2FF"
              stroke="#2E2564"
              strokeWidth="1.4"
              className="office-paw-left"
              style={delayStyle}
            />
            <ellipse
              cx="29"
              cy="36.8"
              rx="2.6"
              ry="1.9"
              fill="#EEF2FF"
              stroke="#2E2564"
              strokeWidth="1.4"
              className="office-paw-right"
              style={delayStyle}
            />
          </g>
        )}
      </g>

      {/* Bloated Cartoon Sweat Drop */}
      {bloated && (
        <path
          d="M36.8 11.5C36.8 11.5 39.6 15.2 39.6 16.9C39.6 18.4 38.3 19.6 36.8 19.6C35.3 19.6 34 18.4 34 16.9C34 15.2 36.8 11.5 36.8 11.5Z"
          fill="#38BDF8"
          stroke="#0369A1"
          strokeWidth="1.15"
          className="office-sweat-drop"
        />
      )}

      {/* Sleepy Zzz when sleeping idle */}
      {isSleeping && (
        <g>
          <text
            x="35"
            y="16"
            fontSize="6.5"
            fontWeight="700"
            fill="#6366F1"
            className="office-zzz-1"
          >
            z
          </text>
          <text
            x="38.2"
            y="12.5"
            fontSize="5.2"
            fontWeight="700"
            fill="#818CF8"
            className="office-zzz-2"
          >
            z
          </text>
        </g>
      )}
    </svg>
  );
}

/**
 * Codex (`CDX`): Retro Terminal Bot
 * Emerald/mint CRT monitor head with happy `^ ^` / `o o` phosphor eyes, bobbing antenna
 * spark, rapid keyboard clacking when `running`, overheat blush + steam puff when `bloated`.
 */
function TerminalBotSprite({
  liveness,
  standby,
  bloated,
  size,
  compact,
  animDelayMs,
  className,
}: CharacterSpriteProps) {
  const isRunning = liveness === "running";
  const isIdle = liveness === "idle";
  const isSleeping = isIdle && !standby;
  const isStandby = isIdle && standby;
  const delayStyle = animDelayMs > 0 ? { animationDelay: `${animDelayMs}ms` } : undefined;
  const bodyAnim = isRunning
    ? "office-bot-bob"
    : liveness === "recent"
      ? "office-recent-breathe"
      : isStandby
        ? "office-standby-breathe"
        : "";

  return (
    <svg
      width={size}
      height={size}
      viewBox={compact ? "4 0 42 36" : "0 0 48 48"}
      fill="none"
      className={className}
      aria-hidden="true"
    >
      {!compact && (
        <ellipse cx="24" cy="44.5" rx="10" ry="2" fill="#064E3B" fillOpacity="0.16" />
      )}

      <g className={bodyAnim} style={delayStyle}>
        {/* Bobbing Antenna + Spark */}
        <g className={isIdle ? "" : "office-antenna-wiggle"} style={delayStyle}>
          <path
            d="M24 12.5V7.5"
            stroke="#064E3B"
            strokeWidth="1.8"
            strokeLinecap="round"
          />
          <circle
            cx="24"
            cy="5.8"
            r="2.4"
            fill={bloated ? "#F59E0B" : isRunning ? "#FBBF24" : "#34D399"}
            stroke="#064E3B"
            strokeWidth="1.35"
            className={isRunning ? "office-antenna-spark" : ""}
          />
          {isRunning && !bloated && (
            <path
              d="M20 4.5L18.5 3.3M28 4.5L29.5 3.3"
              stroke="#FBBF24"
              strokeWidth="1.3"
              strokeLinecap="round"
              className="office-antenna-spark"
            />
          )}
        </g>

        {/* Side Bolts / Ears */}
        <rect
          x="7.6"
          y="18.5"
          width="3"
          height="7"
          rx="1.5"
          fill="#6EE7B7"
          stroke="#064E3B"
          strokeWidth="1.4"
        />
        <rect
          x="37.4"
          y="18.5"
          width="3"
          height="7"
          rx="1.5"
          fill="#6EE7B7"
          stroke="#064E3B"
          strokeWidth="1.4"
        />

        {/* Retro CRT Chassis */}
        <rect
          x="10.5"
          y="12.2"
          width="27"
          height="20.4"
          rx="5.5"
          fill={bloated ? "#FEF3C7" : "#D1FAE5"}
          stroke="#064E3B"
          strokeWidth="1.65"
        />
        {/* Top bezel highlight */}
        <path
          d="M15 14.3H33"
          stroke="#FFFFFF"
          strokeWidth="1.3"
          strokeLinecap="round"
          opacity="0.7"
        />

        {/* Dark Phosphor CRT Screen */}
        <rect
          x="13.8"
          y="15.5"
          width="20.4"
          height="13.8"
          rx="3"
          fill="#022C22"
          stroke="#065F46"
          strokeWidth="1.1"
        />

        {/* Subtle CRT Scanline */}
        {!isIdle && (
          <rect
            x="14.5"
            y="19"
            width="19"
            height="1.6"
            rx="0.8"
            fill="#6EE7B7"
            fillOpacity="0.14"
            className="office-crt-scan"
          />
        )}

        {/* Phosphor Eyes & Expressions */}
        {isSleeping ? (
          <g>
            <line
              x1="17.5"
              y1="22.4"
              x2="21"
              y2="22.4"
              stroke="#34D399"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
            <line
              x1="27"
              y1="22.4"
              x2="30.5"
              y2="22.4"
              stroke="#34D399"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
            <circle cx="24" cy="25.8" r="0.9" fill="#34D399" opacity="0.6" />
          </g>
        ) : isStandby ? (
          <g>
            {/* Calm standby phosphor dots */}
            <circle cx="19.3" cy="21.9" r="1.6" fill="#6EE7B7" fillOpacity="0.78" />
            <circle cx="28.7" cy="21.9" r="1.6" fill="#6EE7B7" fillOpacity="0.78" />
            <path
              d="M22.4 25.7H25.6"
              stroke="#6EE7B7"
              strokeWidth="1.3"
              strokeLinecap="round"
              opacity="0.82"
            />
          </g>
        ) : bloated ? (
          <g>
            {/* Overheating > < CRT eyes + warm coral blush */}
            <path
              d="M17.5 19.8L20.5 21.6L17.5 23.4"
              stroke="#FBBF24"
              strokeWidth="1.65"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d="M30.5 19.8L27.5 21.6L30.5 23.4"
              stroke="#FBBF24"
              strokeWidth="1.65"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <ellipse cx="17.5" cy="25.8" rx="2" ry="1" fill="#FB7185" fillOpacity="0.85" />
            <ellipse cx="30.5" cy="25.8" rx="2" ry="1" fill="#FB7185" fillOpacity="0.85" />
            <path
              d="M21.8 26.2Q24 24.4 26.2 26.2"
              stroke="#FDE68A"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
          </g>
        ) : isRunning ? (
          <g>
            {/* Happy coding ^ ^ phosphor eyes */}
            <g className="office-eye-blink" style={delayStyle}>
              <path
                d="M17.2 22.6Q19.2 19.5 21.2 22.6"
                stroke="#34D399"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
              <path
                d="M26.8 22.6Q28.8 19.5 30.8 22.6"
                stroke="#34D399"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </g>
            {/* Tiny smiling terminal prompt */}
            <path
              d="M21.8 25.5Q24 27.3 26.2 25.5"
              stroke="#6EE7B7"
              strokeWidth="1.45"
              strokeLinecap="round"
            />
          </g>
        ) : (
          <g>
            {/* Friendly o o phosphor eyes when recent */}
            <g className="office-eye-blink" style={delayStyle}>
              <circle cx="19.3" cy="21.7" r="1.9" fill="#34D399" />
              <circle cx="28.7" cy="21.7" r="1.9" fill="#34D399" />
              <circle cx="18.7" cy="21" r="0.65" fill="#ECFDF5" />
              <circle cx="28.1" cy="21" r="0.65" fill="#ECFDF5" />
            </g>
            <path
              d="M22.2 25.6Q24 26.8 25.8 25.6"
              stroke="#6EE7B7"
              strokeWidth="1.35"
              strokeLinecap="round"
            />
          </g>
        )}

        {/* Compact Robot Body & Rapid Clacking Hands */}
        {!compact && (
          <g>
            <rect
              x="17.2"
              y="32.6"
              width="13.6"
              height="6.4"
              rx="2.6"
              fill="#A7F3D0"
              stroke="#064E3B"
              strokeWidth="1.5"
            />
            <circle cx="21.2" cy="35.8" r="1.15" fill="#10B981" />
            <rect x="23.8" y="34.9" width="4.4" height="1.8" rx="0.9" fill="#065F46" />

            {isRunning && (
              <g>
                {/* Mini Mechanical Keyboard */}
                <rect
                  x="13.5"
                  y="39"
                  width="21"
                  height="4.4"
                  rx="1.6"
                  fill="#065F46"
                  stroke="#064E3B"
                  strokeWidth="1.2"
                />
                <path
                  d="M16.5 41.2H19M21 41.2H23.5M25.5 41.2H28M30 41.2H31.5"
                  stroke="#6EE7B7"
                  strokeWidth="1.1"
                  strokeLinecap="round"
                />
                {/* Clacking Hands */}
                <circle
                  cx="18"
                  cy="38.2"
                  r="2.2"
                  fill="#D1FAE5"
                  stroke="#064E3B"
                  strokeWidth="1.35"
                  className="office-clack-left"
                  style={delayStyle}
                />
                <circle
                  cx="30"
                  cy="38.2"
                  r="2.2"
                  fill="#D1FAE5"
                  stroke="#064E3B"
                  strokeWidth="1.35"
                  className="office-clack-right"
                  style={delayStyle}
                />
              </g>
            )}
          </g>
        )}
      </g>

      {/* Bloated Overheat Steam Puffs */}
      {bloated && (
        <g>
          <path
            d="M34.2 12.6C33.7 10.9 35.5 10 35 8.4"
            stroke="#F59E0B"
            strokeWidth="1.6"
            strokeLinecap="round"
            className="office-steam-puff-1"
          />
          <circle
            cx="38"
            cy="10.4"
            r="1.8"
            fill="#FDE68A"
            stroke="#D97706"
            strokeWidth="1"
            className="office-steam-puff-2"
          />
        </g>
      )}

      {/* Sleepy Zzz when sleeping idle */}
      {isSleeping && (
        <g>
          <text
            x="36"
            y="15.5"
            fontSize="6.5"
            fontWeight="700"
            fill="#10B981"
            className="office-zzz-1"
          >
            z
          </text>
          <text
            x="39"
            y="12"
            fontSize="5.2"
            fontWeight="700"
            fill="#34D399"
            className="office-zzz-2"
          >
            z
          </text>
        </g>
      )}
    </svg>
  );
}

/**
 * Claude Code (`CLD`): Craftsman Owl/Fox
 * Warm amber/terracotta owl-fox with round glasses, gentle ear wiggle, focused writing
 * stylus motion when `running`, calm blink when `recent`, steaming hot tea when `bloated`.
 */
function CraftsmanOwlFoxSprite({
  liveness,
  standby,
  bloated,
  size,
  compact,
  animDelayMs,
  className,
}: CharacterSpriteProps) {
  const isRunning = liveness === "running";
  const isIdle = liveness === "idle";
  const isSleeping = isIdle && !standby;
  const isStandby = isIdle && standby;
  const delayStyle = animDelayMs > 0 ? { animationDelay: `${animDelayMs}ms` } : undefined;
  const bodyAnim = isRunning
    ? "office-owl-sway"
    : liveness === "recent"
      ? "office-recent-breathe"
      : isStandby
        ? "office-standby-breathe"
        : "";

  return (
    <svg
      width={size}
      height={size}
      viewBox={compact ? "4 2 42 36" : "0 0 48 48"}
      fill="none"
      className={className}
      aria-hidden="true"
    >
      {!compact && (
        <ellipse cx="24" cy="44.5" rx="10" ry="2" fill="#7C2D12" fillOpacity="0.16" />
      )}

      <g className={bodyAnim} style={delayStyle}>
        {/* Cozy Craftsman Body (full pose) */}
        {!compact && (
          <g>
            <path
              d="M15 28.5C14 35 16.5 41.5 24 41.5C31.5 41.5 34 35 33 28.5Z"
              fill="#FB923C"
              stroke="#431407"
              strokeWidth="1.6"
              strokeLinejoin="round"
            />
            {/* Warm Cream Belly / Apron */}
            <ellipse cx="24" cy="35.6" rx="5.5" ry="4.5" fill="#FFF7ED" />
            {/* Tiny Craftsman Bowtie / Scarf */}
            <path
              d="M20.5 30.2L24 31.6L27.5 30.2"
              stroke="#9A3412"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </g>
        )}

        {/* Tufted Fox-Owl Ears with Gentle Wiggle */}
        <g className={isIdle ? "" : "office-owl-ears"} style={delayStyle}>
          <path
            d="M13.8 18.8L10.8 9.2C10.5 8.3 11.6 7.7 12.4 8.3L20 13.5Z"
            fill="#EA580C"
            stroke="#431407"
            strokeWidth="1.6"
            strokeLinejoin="round"
          />
          <path d="M14.4 16.4L12.9 11.4L17.6 14.3Z" fill="#FED7AA" />

          <path
            d="M34.2 18.8L37.2 9.2C37.5 8.3 36.4 7.7 35.6 8.3L28 13.5Z"
            fill="#EA580C"
            stroke="#431407"
            strokeWidth="1.6"
            strokeLinejoin="round"
          />
          <path d="M33.6 16.4L35.1 11.4L30.4 14.3Z" fill="#FED7AA" />
        </g>

        {/* Warm Amber Head */}
        <ellipse
          cx="24"
          cy="21.8"
          rx="11.4"
          ry="9.4"
          fill="#FB923C"
          stroke="#431407"
          strokeWidth="1.65"
        />
        {/* Heart-shaped Cream Facial Mask */}
        <path
          d="M15.2 22.8C15.2 17.8 19.6 16.4 24 19.2C28.4 16.4 32.8 17.8 32.8 22.8C32.8 27.6 28.6 30.2 24 30.2C19.4 30.2 15.2 27.6 15.2 22.8Z"
          fill="#FFF7ED"
        />

        {/* Rosy Cheeks */}
        <ellipse
          cx="15.4"
          cy="25"
          rx="2"
          ry="1.05"
          fill={bloated ? "#FB7185" : "#FDBA74"}
          fillOpacity="0.8"
        />
        <ellipse
          cx="32.6"
          cy="25"
          rx="2"
          ry="1.05"
          fill={bloated ? "#FB7185" : "#FDBA74"}
          fillOpacity="0.8"
        />

        {/* Eyes Behind Round Craftsman Glasses */}
        {isSleeping ? (
          <g>
            <path
              d="M17.2 22.2Q19 23.6 20.8 22.2"
              stroke="#431407"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
            <path
              d="M27.2 22.2Q29 23.6 30.8 22.2"
              stroke="#431407"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </g>
        ) : isStandby ? (
          <g>
            <circle cx="19" cy="22.1" r="1.55" fill="#431407" fillOpacity="0.86" />
            <circle cx="29" cy="22.1" r="1.55" fill="#431407" fillOpacity="0.86" />
            <circle cx="18.5" cy="21.5" r="0.55" fill="#FFFFFF" />
            <circle cx="28.5" cy="21.5" r="0.55" fill="#FFFFFF" />
          </g>
        ) : (
          <g className="office-eye-blink" style={delayStyle}>
            <circle cx="19" cy="22" r={bloated ? "2.1" : "1.8"} fill="#431407" />
            <circle cx="29" cy="22" r={bloated ? "2.1" : "1.8"} fill="#431407" />
            <circle cx="18.4" cy="21.3" r="0.65" fill="#FFFFFF" />
            <circle cx="28.4" cy="21.3" r="0.65" fill="#FFFFFF" />
          </g>
        )}

        {/* Iconic Round Glasses */}
        <circle
          cx="19"
          cy="22"
          r="4.1"
          fill="#E0F2FE"
          fillOpacity="0.28"
          stroke="#292524"
          strokeWidth="1.55"
        />
        <circle
          cx="29"
          cy="22"
          r="4.1"
          fill="#E0F2FE"
          fillOpacity="0.28"
          stroke="#292524"
          strokeWidth="1.55"
        />
        <path d="M23.1 21.8Q24 21 24.9 21.8" stroke="#292524" strokeWidth="1.45" />
        {/* Tiny lens specular ticks */}
        <path d="M16.8 19.7L17.9 19.1M26.8 19.7L27.9 19.1" stroke="#FFFFFF" strokeWidth="1" strokeLinecap="round" />

        {/* Cute Fox-Owl Beak/Nose */}
        <path
          d="M22.8 24.8L24 26.3L25.2 24.8Z"
          fill="#D97706"
          stroke="#431407"
          strokeWidth="1"
          strokeLinejoin="round"
        />

        {/* Focused Writing Stylus / Notebook when running */}
        {!compact && isRunning && (
          <g className="office-owl-write" style={delayStyle}>
            <rect
              x="26.5"
              y="36.2"
              width="10.5"
              height="6.4"
              rx="1.4"
              fill="#FEF3C7"
              stroke="#431407"
              strokeWidth="1.25"
            />
            <path d="M28.6 38.5H34.5M28.6 40.5H33" stroke="#D97706" strokeWidth="1" strokeLinecap="round" />
            <path
              d="M29.8 33.4L34.2 37.6"
              stroke="#F59E0B"
              strokeWidth="2.1"
              strokeLinecap="round"
            />
            <circle cx="29.4" cy="33" r="1.2" fill="#431407" />
          </g>
        )}
      </g>

      {/* Bloated Hot Tea Cup + Rising Tea Steam */}
      {bloated && (
        <g>
          {!compact && (
            <g>
              <rect
                x="35.5"
                y="34.5"
                width="7.5"
                height="7"
                rx="1.8"
                fill="#FED7AA"
                stroke="#431407"
                strokeWidth="1.25"
              />
              <path
                d="M43 36.2C44.8 36.2 44.8 39.6 43 39.6"
                stroke="#431407"
                strokeWidth="1.2"
                fill="none"
              />
            </g>
          )}
          <path
            d={compact ? "M36 14.8C35.4 13.2 37 12.2 36.4 10.6" : "M38 33C37.4 31.2 39.2 30.2 38.5 28.5"}
            stroke="#EA580C"
            strokeWidth="1.5"
            strokeLinecap="round"
            className="office-steam-puff-1"
          />
          <path
            d={compact ? "M39.2 15.6C38.6 14 40.2 13 39.6 11.4" : "M41 33.5C40.4 31.7 42.2 30.7 41.5 29"}
            stroke="#F59E0B"
            strokeWidth="1.35"
            strokeLinecap="round"
            className="office-steam-puff-2"
          />
        </g>
      )}

      {/* Sleepy Zzz when sleeping idle */}
      {isSleeping && (
        <g>
          <text
            x="35.5"
            y="16.5"
            fontSize="6.5"
            fontWeight="700"
            fill="#EA580C"
            className="office-zzz-1"
          >
            z
          </text>
          <text
            x="38.8"
            y="13"
            fontSize="5.2"
            fontWeight="700"
            fill="#FB923C"
            className="office-zzz-2"
          >
            z
          </text>
        </g>
      )}
    </svg>
  );
}

// =============================================================================
// 2. Cute Subagent Mini-Bots (`SubagentMiniSprite`)
// =============================================================================

export type SubagentRoleArchetype =
  | "detective"
  | "artist"
  | "scout"
  | "mechanic"
  | "builder";

export function inferSubagentArchetype(
  name: string,
  role?: string | null,
): SubagentRoleArchetype {
  const text = `${name} ${role ?? ""}`.toLowerCase();
  if (/(audit|review|verify|qa|check|inspect|lint|security|guard)/.test(text)) {
    return "detective";
  }
  if (/(?:\b(?:ui|ux)\b|css|pill|design|style|sprite|frontend|visual|canvas|icon|layout)/.test(text)) {
    return "artist";
  }
  if (/(research|explore|search|investigat|scout|read|doc|plan|discover|crawl)/.test(text)) {
    return "scout";
  }
  if (/(fix|test|debug|patch|bug|build|cargo|compile|perf|backend|rust|api|db)/.test(text)) {
    return "mechanic";
  }
  return "builder";
}

const ARCHETYPE_PALETTE: Record<
  SubagentRoleArchetype,
  { body: string; ink: string; accent: string; eye: string }
> = {
  detective: { body: "#DDD6FE", ink: "#4C1D95", accent: "#F59E0B", eye: "#C4B5FD" },
  artist: { body: "#FCE7F3", ink: "#831843", accent: "#F43F5E", eye: "#F9A8D4" },
  scout: { body: "#E0F2FE", ink: "#0C4A6E", accent: "#0EA5E9", eye: "#7DD3FC" },
  mechanic: { body: "#D1FAE5", ink: "#064E3B", accent: "#10B981", eye: "#6EE7B7" },
  builder: { body: "#DBEAFE", ink: "#1E3A8A", accent: "#FACC15", eye: "#93C5FD" },
};

export interface SubagentMiniSpriteProps {
  name: string;
  role?: string | null;
  status: SubagentStatus;
  size?: number;
  animDelayMs?: number;
  className?: string;
}

export function SubagentMiniSprite({
  name,
  role,
  status,
  size = 24,
  animDelayMs = 0,
  className,
}: SubagentMiniSpriteProps) {
  const archetype = inferSubagentArchetype(name, role);
  const pal = ARCHETYPE_PALETTE[archetype];
  const delayStyle = animDelayMs > 0 ? { animationDelay: `${animDelayMs}ms` } : undefined;
  const motionClass =
    status === "working"
      ? "office-minibot-work"
      : status === "waiting"
        ? "office-minibot-wait"
        : "office-minibot-done";

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      {/* Subtle shadow */}
      <ellipse cx="14" cy="25.8" rx="6.2" ry="1.3" fill={pal.ink} fillOpacity="0.16" />

      <g className={motionClass} style={delayStyle}>
        {/* Role Headgear */}
        {archetype === "builder" && (
          <g>
            {/* Sunny Yellow Hard-Hat */}
            <path
              d="M7.5 10.5C7.5 6.8 10.4 5 14 5C17.6 5 20.5 6.8 20.5 10.5Z"
              fill="#FACC15"
              stroke={pal.ink}
              strokeWidth="1.3"
              strokeLinejoin="round"
            />
            <rect
              x="6"
              y="9.8"
              width="16"
              height="2.1"
              rx="1"
              fill="#EAB308"
              stroke={pal.ink}
              strokeWidth="1.2"
            />
          </g>
        )}

        {archetype === "detective" && (
          <g>
            {/* Detective Cap */}
            <path
              d="M8 10C8 6.8 10.7 5.5 14 5.5C17.3 5.5 20 6.8 20 10Z"
              fill="#7C3AED"
              stroke={pal.ink}
              strokeWidth="1.25"
            />
            <path d="M6.5 10.2H21.5" stroke={pal.ink} strokeWidth="1.4" strokeLinecap="round" />
          </g>
        )}

        {archetype === "artist" && (
          <g>
            {/* Cute Tilted Artist Beret */}
            <ellipse
              cx="13.5"
              cy="7.8"
              rx="6.8"
              ry="2.6"
              transform="rotate(-11 13.5 7.8)"
              fill="#F43F5E"
              stroke={pal.ink}
              strokeWidth="1.25"
            />
            <path d="M12.6 5.2L12.2 3.8" stroke={pal.ink} strokeWidth="1.3" strokeLinecap="round" />
          </g>
        )}

        {archetype === "scout" && (
          <g>
            {/* Twin Radar Antennae */}
            <path
              d="M11 9.5L9.2 5.4M17 9.5L18.8 5.4"
              stroke={pal.ink}
              strokeWidth="1.35"
              strokeLinecap="round"
            />
            <circle cx="9" cy="5" r="1.4" fill="#38BDF8" stroke={pal.ink} strokeWidth="1" />
            <circle cx="19" cy="5" r="1.4" fill="#38BDF8" stroke={pal.ink} strokeWidth="1" />
          </g>
        )}

        {archetype === "mechanic" && (
          <g>
            {/* Tech Headband / Antenna */}
            <path d="M14 9.5V5.8" stroke={pal.ink} strokeWidth="1.4" strokeLinecap="round" />
            <circle cx="14" cy="5.2" r="1.6" fill="#34D399" stroke={pal.ink} strokeWidth="1.1" />
          </g>
        )}

        {/* Mini-Bot Pill Chassis */}
        <rect
          x="6.8"
          y="9.6"
          width="14.4"
          height="12.6"
          rx="5.2"
          fill={pal.body}
          stroke={pal.ink}
          strokeWidth="1.4"
        />

        {/* Dark Mini Visor */}
        <rect x="9.2" y="12.8" width="9.6" height="5.2" rx="2.4" fill="#0F172A" />

        {/* Expressive Visor Eyes */}
        {status === "completed" ? (
          <g>
            <path
              d="M11 15.8Q12.2 14.3 13.4 15.8M14.8 15.8Q16 14.3 17.2 15.8"
              stroke="#34D399"
              strokeWidth="1.3"
              strokeLinecap="round"
            />
          </g>
        ) : (
          <g>
            <circle cx="12.1" cy="15.4" r="1.25" fill={pal.eye} />
            <circle cx="15.9" cy="15.4" r="1.25" fill={pal.eye} />
          </g>
        )}

        {/* Little Stubby Feet */}
        <rect x="9.8" y="22.1" width="2.8" height="2.2" rx="1.1" fill={pal.ink} />
        <rect x="15.4" y="22.1" width="2.8" height="2.2" rx="1.1" fill={pal.ink} />

        {/* Role Side Accessory */}
        {archetype === "detective" && (
          <g>
            {/* Magnifying Glass */}
            <circle
              cx="23.2"
              cy="17.2"
              r="2.6"
              fill="#FEF3C7"
              stroke="#B45309"
              strokeWidth="1.3"
            />
            <line
              x1="25"
              y1="19.2"
              x2="26.6"
              y2="21.2"
              stroke="#78350F"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
          </g>
        )}

        {archetype === "artist" && (
          <g>
            {/* Tiny Paint Palette + Brush */}
            <ellipse
              cx="23.3"
              cy="18.2"
              rx="3"
              ry="2.3"
              fill="#FEF3C7"
              stroke="#831843"
              strokeWidth="1.15"
            />
            <circle cx="22.2" cy="17.6" r="0.7" fill="#F43F5E" />
            <circle cx="23.8" cy="17.2" r="0.7" fill="#38BDF8" />
            <circle cx="24.2" cy="18.9" r="0.7" fill="#FACC15" />
          </g>
        )}

        {archetype === "scout" && (
          <g>
            {/* Mini Binoculars */}
            <circle cx="21.8" cy="18.4" r="1.6" fill="#0EA5E9" stroke="#0C4A6E" strokeWidth="1.1" />
            <circle cx="24.8" cy="18.4" r="1.6" fill="#0EA5E9" stroke="#0C4A6E" strokeWidth="1.1" />
          </g>
        )}

        {archetype === "mechanic" && (
          <g>
            {/* Tiny Wrench */}
            <path
              d="M21.4 20.6L25 17"
              stroke="#F59E0B"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
            <circle cx="25.2" cy="16.6" r="1.6" fill="#E2E8F0" stroke="#064E3B" strokeWidth="1.1" />
          </g>
        )}
      </g>

      {/* Status Badge Corner Indicator */}
      {status === "working" && (
        <g className="office-minibot-spin" style={delayStyle}>
          <circle cx="23.5" cy="5.5" r="2.1" fill="#10B981" fillOpacity="0.22" />
          <path
            d="M23.5 3.6V7.4M21.6 5.5H25.4"
            stroke="#10B981"
            strokeWidth="1.2"
            strokeLinecap="round"
          />
        </g>
      )}
      {status === "completed" && (
        <g>
          <circle cx="23.5" cy="5.5" r="2.8" fill="#10B981" />
          <path
            d="M22.2 5.6L23.1 6.5L24.9 4.5"
            stroke="#FFFFFF"
            strokeWidth="1.2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </g>
      )}
    </svg>
  );
}

// =============================================================================
// 3. Illustrated Office Room Stage (Single-AI Desk & Multi-AI Round Table)
// =============================================================================

function NameplateLivenessDot({
  liveness,
}: {
  liveness: SessionLiveness;
}) {
  if (liveness === "running") {
    return (
      <span className="relative flex h-[6px] w-[6px] shrink-0 items-center justify-center">
        <span className="office-live-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400" />
        <span className="relative inline-flex h-[5px] w-[5px] rounded-full bg-emerald-500 dark:bg-emerald-400" />
      </span>
    );
  }
  if (liveness === "recent") {
    return (
      <span className="h-[5px] w-[5px] shrink-0 rounded-full bg-sky-500 dark:bg-sky-400" />
    );
  }
  return (
    <span className="h-[5px] w-[5px] shrink-0 rounded-full bg-slate-400 dark:bg-slate-500" />
  );
}

function SubagentCompletedCheck() {
  return (
    <svg
      width="9"
      height="9"
      viewBox="0 0 10 10"
      fill="none"
      className="shrink-0"
      aria-hidden="true"
    >
      <circle cx="5" cy="5" r="4.4" fill="#10B981" fillOpacity="0.18" />
      <path
        d="M3 5.2L4.4 6.6L7.2 3.5"
        stroke="#059669"
        strokeWidth="1.35"
        strokeLinecap="round"
        strokeLinejoin="round"
        className="dark:stroke-emerald-300"
      />
    </svg>
  );
}

function getArcOffsetClass(count: number, idx: number): string {
  if (count <= 2) return "";
  if (count === 3) {
    return idx === 1 ? "-translate-y-[4px]" : "translate-y-[1px]";
  }
  if (count === 4) {
    return idx === 1 || idx === 2 ? "-translate-y-[4px]" : "translate-y-[2px]";
  }
  if (count === 5) {
    if (idx === 2) return "-translate-y-[5px]";
    if (idx === 1 || idx === 3) return "-translate-y-[1.5px]";
    return "translate-y-[3px]";
  }
  if (idx === 2 || idx === 3) return "-translate-y-[5px]";
  if (idx === 1 || idx === 4) return "-translate-y-[1px]";
  return "translate-y-[3.5px]";
}

interface OfficeRoomStageProps {
  room: OfficeRoomView;
  bloatThreshold: number;
  variant?: "office" | "pet";
  onExpandOffice?: () => void;
}

export function OfficeRoomStage({
  room,
  bloatThreshold,
  variant = "office",
  onExpandOffice,
}: OfficeRoomStageProps) {
  const displaySessions = getRoomDisplaySessions(room);
  const isRoundTable = displaySessions.length >= 2;
  const isWideTeam = displaySessions.length >= 4;
  const visibleSubagents = room.subagents;
  const hasMultipleParentTools =
    new Set(visibleSubagents.map((sub) => sub.parent_tool)).size > 1;
  const subagentsParadeRef = useRef<HTMLDivElement | null>(null);
  // Gate `noScrollLimit` on wide team (`>= 4` AIs -> `352px` win) vs `280px`/`304px` wins
  // so 4 subagents on `304px` (2-3 AI) cleanly scroll via `overflow-x-auto` + wheel.
  const noScrollLimit = isWideTeam ? 4 : 3;
  const subagentsOverflowing = visibleSubagents.length > noScrollLimit;

  // Native non-passive vertical->horizontal wheel scrolling on naked subagent parade
  // when >4 mini-bots on wider team pet (or >3 on narrow solo desk).
  useEffect(() => {
    const el = subagentsParadeRef.current;
    if (!el || variant !== "pet" || !subagentsOverflowing) return;
    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      const maxScroll = el.scrollWidth - el.clientWidth;
      if (maxScroll <= 1) return;

      const delta =
        e.deltaMode === 1
          ? e.deltaY * 24
          : e.deltaMode === 2
            ? e.deltaY * el.clientWidth
            : e.deltaY;
      const prev = el.scrollLeft;
      const next = Math.max(0, Math.min(maxScroll, prev + delta));
      if (Math.abs(next - prev) > 0.5) {
        el.scrollLeft = next;
        e.preventDefault();
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      el.removeEventListener("wheel", onWheel);
    };
  }, [subagentsOverflowing, variant]);

  if (variant === "pet") {
    return (
      <div className="flex min-h-0 w-full min-w-0 flex-1 flex-col items-center justify-center bg-transparent">
        {isRoundTable ? (
          <PetRoundTableScene
            room={room}
            sessions={displaySessions}
            bloatThreshold={bloatThreshold}
            compact={visibleSubagents.length > 0}
            onExpandOffice={onExpandOffice}
          />
        ) : (
          <PetSingleDeskScene
            room={room}
            primary={displaySessions[0]}
            bloatThreshold={bloatThreshold}
            compact={visibleSubagents.length > 0}
          />
        )}

        {/* Naked Dispatched Subagent Mini-Bots (working + waiting + recently completed) */}
        {visibleSubagents.length > 0 && (
          <div
            ref={subagentsParadeRef}
            data-pet-subagents="true"
            className={`pet-no-scrollbar mt-1 flex h-[46px] w-full min-w-0 shrink-0 items-end bg-transparent px-1.5 pt-[3px] pb-[6px] ${
              !subagentsOverflowing
                ? `justify-center overflow-visible ${visibleSubagents.length >= 3 ? "gap-1.5" : "gap-2"}`
                : "justify-start gap-1.5 overflow-x-auto"
            }`}
          >
            {visibleSubagents.map((sub, idx) => {
              const isCompleted = sub.status === "completed";
              const tooltipParts = [
                sub.name,
                sub.role ? `角色: ${sub.role}` : null,
                sub.current_focus ? `当前: ${sub.current_focus}` : null,
                `来源: ${toolBadge(sub.parent_tool)} · ${subagentStatusLabel(sub.status)}`,
              ].filter(Boolean);

              const pillNameCapClass = subagentsOverflowing
                ? "max-w-[54px]"
                : visibleSubagents.length === 1
                  ? "max-w-[132px]"
                  : visibleSubagents.length === 2
                    ? isRoundTable
                      ? "max-w-[92px]"
                      : "max-w-[84px]"
                    : visibleSubagents.length === 3
                      ? isWideTeam
                        ? "max-w-[74px]"
                        : isRoundTable
                          ? "max-w-[58px]"
                          : "max-w-[50px]"
                      : "max-w-[48px]";

              return (
                <div
                  key={sub.id}
                  data-subagent-status={sub.status}
                  title={tooltipParts.join(" | ")}
                  className={`flex shrink-0 flex-col items-center ${
                    isCompleted ? "opacity-90" : ""
                  }`}
                >
                  <SubagentMiniSprite
                    name={sub.name}
                    role={sub.role}
                    status={sub.status}
                    size={22}
                    animDelayMs={idx * 160}
                    className="pet-minibot-shadow relative z-10 -mb-[3px] shrink-0"
                  />
                  <div
                    className={`pet-glass-surface relative z-20 flex h-[16px] items-center gap-1 rounded-full px-1.5 text-[8.5px] leading-none ring-1 ${
                      isCompleted
                        ? "ring-emerald-500/35 dark:ring-emerald-400/35"
                        : "ring-black/[0.11] dark:ring-white/[0.16]"
                    }`}
                  >
                    <span
                      className={`truncate font-medium ${
                        isCompleted
                          ? "text-slate-600 dark:text-slate-300"
                          : "text-neutral-900 dark:text-neutral-50"
                      } ${pillNameCapClass}`}
                    >
                      {sub.name}
                    </span>
                    {isCompleted ? (
                      <SubagentCompletedCheck />
                    ) : (
                      <span className="relative flex h-1.5 w-1.5 shrink-0 items-center justify-center">
                        {sub.status === "working" && (
                          <span className="office-live-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400" />
                        )}
                        <span
                          className={`relative inline-flex h-1.5 w-1.5 rounded-full ${
                            sub.status === "working"
                              ? "bg-emerald-500 dark:bg-emerald-400"
                              : "bg-amber-500 dark:bg-amber-400"
                          }`}
                        />
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    );
  }

  const completedSubagentCount = visibleSubagents.filter(
    (s) => s.status === "completed",
  ).length;

  return (
    <div className="flex flex-col gap-1.5">
      {isRoundTable ? (
        <RoundTableScene
          room={room}
          sessions={displaySessions}
          bloatThreshold={bloatThreshold}
        />
      ) : (
        <SingleDeskScene
          room={room}
          primary={displaySessions[0]}
          bloatThreshold={bloatThreshold}
        />
      )}

      {/* Dispatched Subagent Helper Bay */}
      {visibleSubagents.length > 0 && (
        <div className="rounded-lg border border-dashed border-black/[0.1] bg-black/[0.025] px-2 py-1.5 dark:border-white/[0.12] dark:bg-white/[0.03]">
          <div className="mb-1 flex items-center justify-between text-[9.5px] font-medium text-neutral-500 dark:text-neutral-400">
            <span className="flex items-center gap-1">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  room.active_subagent_count > 0
                    ? "bg-emerald-500 dark:bg-emerald-400"
                    : "bg-slate-400"
                }`}
              />
              <span>派遣子 Agent 协助区</span>
            </span>
            <span className="font-mono tabular-nums">
              {room.active_subagent_count > 0 && completedSubagentCount > 0
                ? `${room.active_subagent_count} 活跃 · ${completedSubagentCount} 刚完成`
                : room.active_subagent_count > 0
                  ? `${room.active_subagent_count} 运行中`
                  : `${completedSubagentCount} 刚完成`}
            </span>
          </div>

          <div className="flex flex-col gap-1">
            {visibleSubagents.map((sub, idx) => {
              const focusText = sub.current_focus?.trim() || sub.role?.trim() || "";
              const tooltipParts = [
                sub.name,
                sub.role ? `角色: ${sub.role}` : null,
                sub.current_focus ? `当前: ${sub.current_focus}` : null,
                `来源: ${toolBadge(sub.parent_tool)} · ${subagentStatusLabel(sub.status)}`,
              ].filter(Boolean);

              return (
                <div
                  key={sub.id}
                  title={tooltipParts.join(" | ")}
                  className="flex items-center gap-1.5 rounded-md border border-black/[0.06] bg-white/80 px-1.5 py-1 text-[10.5px] dark:border-white/[0.08] dark:bg-[#1E2028]/85"
                >
                  <SubagentMiniSprite
                    name={sub.name}
                    role={sub.role}
                    status={sub.status}
                    size={22}
                    animDelayMs={idx * 160}
                    className="shrink-0"
                  />
                  <div className="flex min-w-0 flex-1 flex-col">
                    <div className="flex items-center gap-1">
                      <span className="truncate font-medium text-neutral-800 dark:text-neutral-100">
                        {sub.name}
                      </span>
                      {hasMultipleParentTools && (
                        <span className="shrink-0 rounded bg-black/[0.05] px-1 py-[0.5px] font-mono text-[8.5px] text-neutral-500 dark:bg-white/[0.08] dark:text-neutral-300">
                          {toolBadge(sub.parent_tool)}
                        </span>
                      )}
                    </div>
                    {focusText && (
                      <span className="truncate text-[9.5px] text-neutral-500 dark:text-neutral-400">
                        {focusText}
                      </span>
                    )}
                  </div>
                  <span
                    className={`inline-flex shrink-0 items-center gap-0.5 rounded-full px-1.5 py-[1px] font-mono text-[9px] font-medium ${
                      sub.status === "working"
                        ? "bg-emerald-500/15 text-emerald-700 dark:bg-emerald-400/15 dark:text-emerald-300"
                        : sub.status === "waiting"
                          ? "bg-amber-500/12 text-amber-700 dark:bg-amber-400/15 dark:text-amber-300"
                          : "bg-slate-500/12 text-slate-600 ring-1 ring-emerald-500/25 dark:bg-white/[0.08] dark:text-slate-300 dark:ring-emerald-400/25"
                    }`}
                  >
                    {sub.status === "completed" && <SubagentCompletedCheck />}
                    <span>{subagentStatusLabel(sub.status)}</span>
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

/** Cozy Single-AI Illustrated Desk Stage */
function SingleDeskScene({
  room,
  primary,
  bloatThreshold,
}: {
  room: OfficeRoomView;
  primary: ActiveSessionView | undefined;
  bloatThreshold: number;
}) {
  const tool: ToolKind = primary?.session.tool ?? "antigravity";
  const liveness: SessionLiveness = primary?.liveness ?? room.liveness;
  const bloated =
    Boolean(primary?.session.is_active) &&
    liveness !== "idle" &&
    isSessionBloated(primary, bloatThreshold);
  const pct = primary ? Math.min(100, Math.round(primary.usage_ratio * 100)) : 0;
  const tokens = primary?.session.input_tokens ?? 0;
  const accent = getToolAccentClasses(tool);

  return (
    <div className="office-stage-floor relative flex items-center gap-2.5 overflow-hidden rounded-lg border border-black/[0.07] px-2.5 py-2 dark:border-white/[0.09]">
      {/* Illustrated Cozy Mini Desk + Character */}
      <div className="relative flex h-[60px] w-[96px] shrink-0 items-end justify-center">
        {/* Character seated at desk */}
        <div className="relative z-10 -mb-0.5">
          <ToolCartoonAvatar
            tool={tool}
            liveness={liveness}
            bloated={bloated}
            size={48}
          />
        </div>

        {/* Illustrated Mini Desk Foreground (Monitor + Succulent + Mug) */}
        <svg
          width="96"
          height="28"
          viewBox="0 0 96 28"
          fill="none"
          className="pointer-events-none absolute inset-x-0 bottom-0 z-20"
          aria-hidden="true"
        >
          {/* Warm wood desk surface */}
          <rect
            x="4"
            y="18"
            width="88"
            height="6.5"
            rx="2.4"
            fill="#FDE68A"
            stroke="#92400E"
            strokeWidth="1.2"
          />
          <line x1="9" y1="20.4" x2="87" y2="20.4" stroke="#FEF3C7" strokeWidth="1" opacity="0.8" />
          {/* Desk legs */}
          <rect x="11" y="24.5" width="3.5" height="3" rx="1" fill="#B45309" />
          <rect x="81.5" y="24.5" width="3.5" height="3" rx="1" fill="#B45309" />

          {/* Tiny Potted Desk Plant on left */}
          <path d="M12 18L11 12.5H17L16 18Z" fill="#FB923C" stroke="#7C2D12" strokeWidth="1" />
          <ellipse cx="14" cy="10.2" rx="3.2" ry="2.2" fill="#34D399" stroke="#065F46" strokeWidth="1" />
          <circle cx="12.2" cy="11.2" r="1.5" fill="#10B981" />

          {/* Glowing Mini Monitor on right */}
          <rect
            x="66"
            y="6"
            width="19"
            height="11"
            rx="2"
            fill="#1E293B"
            stroke="#0F172A"
            strokeWidth="1.15"
          />
          <g className={liveness === "running" ? "office-monitor-flicker" : ""}>
            <line x1="69" y1="9.5" x2="77" y2="9.5" stroke="#38BDF8" strokeWidth="1.2" strokeLinecap="round" />
            <line x1="69" y1="12.2" x2="81" y2="12.2" stroke="#34D399" strokeWidth="1.2" strokeLinecap="round" />
            <line x1="69" y1="14.6" x2="74" y2="14.6" stroke="#A78BFA" strokeWidth="1.1" strokeLinecap="round" />
          </g>
          <circle
            cx="82.2"
            cy="14.8"
            r="0.9"
            fill={liveness === "running" ? "#34D399" : "#38BDF8"}
            className={liveness !== "idle" ? "office-led-blink" : ""}
          />
          <rect x="74" y="17" width="3" height="1.5" fill="#475569" />

          {/* Tiny Desk Mug */}
          <rect x="57" y="13.5" width="5.2" height="4.5" rx="1.2" fill="#FFFFFF" stroke="#64748B" strokeWidth="1" />
          <path d="M62.2 14.8C63.5 14.8 63.5 17 62.2 17" stroke="#64748B" strokeWidth="1" />
        </svg>
      </div>

      {/* Main AI Telemetry Column */}
      <div className="flex min-w-0 flex-1 flex-col gap-1.5">
        <div className="flex items-center justify-between gap-1.5">
          <div className="flex min-w-0 items-center gap-1">
            <span
              className={`shrink-0 rounded border px-1.5 py-[1px] font-mono text-[9.5px] font-semibold ${accent.badge}`}
            >
              {toolBadge(tool)}
            </span>
            {primary?.model && (
              <span className="truncate font-mono text-[9.5px] text-neutral-500 dark:text-neutral-400">
                {primary.model}
              </span>
            )}
          </div>
          <span className="shrink-0 font-mono text-[10px] font-medium tabular-nums text-neutral-700 dark:text-neutral-200">
            {formatCompactTokens(tokens)}
          </span>
        </div>

        {/* Context Bar */}
        <div className="flex items-center gap-2">
          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-black/[0.08] dark:bg-white/[0.1]">
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                bloated ? "bg-amber-500 dark:bg-amber-400" : accent.bar
              }`}
              style={{ width: `${Math.max(4, pct)}%` }}
            />
          </div>
          <span
            className={`shrink-0 font-mono text-[10px] font-semibold tabular-nums ${
              bloated
                ? "text-amber-700 dark:text-amber-300"
                : "text-neutral-600 dark:text-neutral-300"
            }`}
          >
            {pct}%
          </span>
        </div>

        <div className="flex items-center justify-between text-[9.5px] text-neutral-500 dark:text-neutral-400">
          <span>{bloated ? "上下文偏满 · 建议无损换窗" : livenessLabel(liveness)}</span>
          {primary?.session.epoch ? (
            <span className="font-mono tabular-nums">E{primary.session.epoch}</span>
          ) : null}
        </div>
      </div>
    </div>
  );
}

/** Multi-AI Shared-Topic Round Discussion Table Scene (圆桌讨论 — up to 6 seated) */
function RoundTableScene({
  room,
  sessions,
  bloatThreshold,
}: {
  room: OfficeRoomView;
  sessions: ActiveSessionView[];
  bloatThreshold: number;
}) {
  const seated = sessions.slice(0, 6);
  const overflowCount = Math.max(0, sessions.length - seated.length);
  const isRunning = room.liveness === "running";
  const labelMap = buildCoworkerLabelMap(sessions);
  const tableWidth = seated.length <= 3 ? 216 : seated.length === 4 ? 248 : 284;
  const cx = tableWidth / 2;
  const tableRx = tableWidth / 2 - 18;
  const innerRx = Math.max(60, tableRx - 14);
  const shadowRx = Math.max(70, tableRx - 6);
  const mugOffset = Math.round(tableRx * 0.56);

  return (
    <div className="office-stage-roundtable relative flex flex-col gap-2 overflow-hidden rounded-lg border border-black/[0.07] px-2.5 py-2 dark:border-white/[0.09]">
      {/* Illustrated Round Table + Participating Cartoon AIs */}
      <div className="relative flex flex-col items-center pt-1">
        {/* Floating Animated Idea / Discussion Bubble in Center */}
        <div className="office-idea-bubble pointer-events-none z-20 -mb-2 flex items-center gap-1 rounded-full border border-amber-500/30 bg-white/95 px-2 py-0.5 shadow-sm dark:border-amber-400/30 dark:bg-[#232530]/95">
          {/* Tiny glowing lightbulb */}
          <svg
            width="11"
            height="11"
            viewBox="0 0 12 12"
            fill="none"
            className={isRunning ? "office-bulb-glow" : ""}
            aria-hidden="true"
          >
            <path
              d="M6 1.2C3.9 1.2 2.4 2.7 2.4 4.7C2.4 6 3.1 7 4.1 7.7V8.8C4.1 9.2 4.4 9.5 4.8 9.5H7.2C7.6 9.5 7.9 9.2 7.9 8.8V7.7C8.9 7 9.6 6 9.6 4.7C9.6 2.7 8.1 1.2 6 1.2Z"
              fill="#FDE047"
              stroke="#B45309"
              strokeWidth="1"
            />
            <line x1="4.7" y1="10.8" x2="7.3" y2="10.8" stroke="#B45309" strokeWidth="1.1" strokeLinecap="round" />
          </svg>

          {/* Bouncing discussion dots */}
          <span className="flex items-center gap-[2px]">
            <span className="office-typing-dot-1 h-1 w-1 rounded-full bg-indigo-500 dark:bg-indigo-300" />
            <span className="office-typing-dot-2 h-1 w-1 rounded-full bg-emerald-500 dark:bg-emerald-300" />
            <span className="office-typing-dot-3 h-1 w-1 rounded-full bg-orange-500 dark:bg-orange-300" />
          </span>
        </div>

        {/* Semicircular Arc of Seated Cartoon Characters Around the Round Table */}
        <div
          className={`relative z-10 flex w-full items-end justify-center pt-1 ${
            seated.length <= 2
              ? "gap-6"
              : seated.length === 3
                ? "gap-3"
                : seated.length === 4
                  ? "gap-1.5"
                  : seated.length === 5
                    ? "gap-1"
                    : "gap-0.5"
          }`}
        >
          {seated.map((sv, idx) => {
            const live: SessionLiveness = sv.liveness ?? room.liveness;
            const isStandby = live === "idle" && room.liveness !== "idle";
            const bloated =
              sv.session.is_active &&
              live !== "idle" &&
              isSessionBloated(sv, bloatThreshold);
            const label = labelMap.get(sv.session.id) ?? toolBadge(sv.session.tool);
            const arcOffset = getArcOffsetClass(seated.length, idx);
            const avatarSize =
              seated.length >= 6
                ? 34
                : seated.length === 5
                  ? 37
                  : seated.length === 4
                    ? 40
                    : 44;

            return (
              <div
                key={sv.session.id}
                className={`flex flex-col items-center ${arcOffset} ${
                  isStandby ? "opacity-85" : ""
                }`}
                title={`${label} · ${livenessLabel(live, isStandby)} · ${formatCompactTokens(sv.session.input_tokens)} (${Math.round(sv.usage_ratio * 100)}%)`}
              >
                <ToolCartoonAvatar
                  tool={sv.session.tool}
                  liveness={live}
                  standby={isStandby}
                  bloated={bloated}
                  size={avatarSize}
                  animDelayMs={idx * 220}
                />
              </div>
            );
          })}
          {overflowCount > 0 && (
            <span
              title={`还有 ${overflowCount} 个会话参与该话题`}
              className="mb-3 rounded-full border border-black/[0.1] bg-white/90 px-1.5 py-0.5 font-mono text-[9.5px] font-semibold text-neutral-700 dark:border-white/[0.14] dark:bg-[#232530] dark:text-neutral-200"
            >
              +{overflowCount}
            </span>
          )}
        </div>

        {/* Dynamic Illustrated Oval Round Discussion Table Foreground */}
        <svg
          width={tableWidth}
          height="24"
          viewBox={`0 0 ${tableWidth} 24`}
          fill="none"
          className="-mt-3 z-20 max-w-full shrink-0"
          aria-hidden="true"
        >
          {/* Table shadow */}
          <ellipse cx={cx} cy="19.5" rx={shadowRx} ry="3.8" fill="#78350F" fillOpacity="0.14" />
          {/* Table rim & warm wood tabletop */}
          <ellipse
            cx={cx}
            cy="12.5"
            rx={tableRx}
            ry="8.5"
            fill="#FDE68A"
            stroke="#92400E"
            strokeWidth="1.35"
          />
          <ellipse
            cx={cx}
            cy="11.2"
            rx={innerRx}
            ry="5.2"
            fill="#FEF3C7"
            fillOpacity="0.65"
          />
          {/* Shared blueprint / notes sheet on center of round table */}
          <rect
            x={cx - 15}
            y="8.4"
            width="30"
            height="7.5"
            rx="1.5"
            fill="#FFFFFF"
            stroke="#64748B"
            strokeWidth="0.9"
          />
          <line x1={cx - 11} y1="10.8" x2={cx + 4} y2="10.8" stroke="#6366F1" strokeWidth="1" strokeLinecap="round" />
          <line x1={cx - 11} y1="13.2" x2={cx + 10} y2="13.2" stroke="#10B981" strokeWidth="1" strokeLinecap="round" />
          {/* Tiny coffee mugs symmetrically seated on table edges */}
          <circle cx={cx - mugOffset} cy="11.8" r="2.6" fill="#FFFFFF" stroke="#92400E" strokeWidth="0.9" />
          <circle cx={cx - mugOffset} cy="11.8" r="1.4" fill="#92400E" />
          <circle cx={cx + mugOffset} cy="11.8" r="2.6" fill="#FFFFFF" stroke="#92400E" strokeWidth="0.9" />
          <circle cx={cx + mugOffset} cy="11.8" r="1.4" fill="#B45309" />
        </svg>
      </div>

      {/* Participant Context Gauge Strip */}
      <div className="grid grid-cols-2 gap-1">
        {sessions.map((sv) => {
          const live: SessionLiveness = sv.liveness ?? room.liveness;
          const isStandby = live === "idle" && room.liveness !== "idle";
          const bloated =
            sv.session.is_active &&
            live !== "idle" &&
            isSessionBloated(sv, bloatThreshold);
          const pct = Math.min(100, Math.round(sv.usage_ratio * 100));
          const accent = getToolAccentClasses(sv.session.tool);
          const label = labelMap.get(sv.session.id) ?? toolBadge(sv.session.tool);
          return (
            <div
              key={sv.session.id}
              title={`${label} · ${livenessLabel(live, isStandby)} · ${formatCompactTokens(sv.session.input_tokens)} (${pct}%)${sv.model ? ` · ${sv.model}` : ""}`}
              className={`flex items-center gap-1 rounded-md border px-1.5 py-1 text-[9.5px] ${
                bloated
                  ? "border-amber-500/35 bg-amber-500/10 dark:border-amber-400/35 dark:bg-amber-400/10"
                  : isStandby
                    ? "border-black/[0.05] bg-white/55 opacity-80 dark:border-white/[0.07] dark:bg-[#1E2028]/60"
                    : "border-black/[0.06] bg-white/75 dark:border-white/[0.08] dark:bg-[#1E2028]/80"
              }`}
            >
              <NameplateLivenessDot liveness={live} />
              <span
                className={`shrink-0 rounded border px-1 py-[0.5px] font-mono text-[8.5px] font-semibold ${accent.badge}`}
              >
                {label}
              </span>
              <div className="h-1 flex-1 overflow-hidden rounded-full bg-black/[0.08] dark:bg-white/[0.1]">
                <div
                  className={`h-full rounded-full ${
                    bloated
                      ? "bg-amber-500 dark:bg-amber-400"
                      : isStandby
                        ? "bg-slate-400 dark:bg-slate-500"
                        : accent.bar
                  }`}
                  style={{ width: `${Math.max(5, pct)}%` }}
                />
              </div>
              <span
                className={`shrink-0 font-mono font-semibold tabular-nums ${
                  bloated
                    ? "text-amber-700 dark:text-amber-300"
                    : isStandby
                      ? "text-slate-500 dark:text-slate-400"
                      : "text-neutral-600 dark:text-neutral-300"
                }`}
              >
                {pct}%
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/** True Borderless Single-AI Desktop Pet Diorama (floating naked over desktop wallpaper) */
function PetSingleDeskScene({
  room,
  primary,
  bloatThreshold,
  compact,
}: {
  room: OfficeRoomView;
  primary: ActiveSessionView | undefined;
  bloatThreshold: number;
  compact: boolean;
}) {
  const tool: ToolKind = primary?.session.tool ?? "antigravity";
  const liveness: SessionLiveness = primary?.liveness ?? room.liveness;
  const isRunning = liveness === "running";
  const bloated =
    Boolean(primary?.session.is_active) &&
    liveness !== "idle" &&
    isSessionBloated(primary, bloatThreshold);
  const pct = primary ? Math.min(100, Math.round(primary.usage_ratio * 100)) : 0;
  const tokens = primary?.session.input_tokens ?? 0;
  const accent = getToolAccentClasses(tool);
  const workHint = room.active_work_summary?.trim() || room.goal_summary?.trim() || null;

  return (
    <div
      data-pet-scene="single-desk"
      className={`relative flex min-h-0 w-full flex-col items-center justify-center bg-transparent ${
        compact ? "shrink-0" : "flex-1"
      }`}
    >
      {/* Floating Animated Thought / Work Bubble Directly in Open Air */}
      {liveness !== "idle" && (
        <div className="office-thought-float pet-bubble-shadow pointer-events-none relative z-30 mb-0.5 flex flex-col items-center">
          <div
            className={`pet-glass-surface flex max-w-[206px] items-center gap-1.5 rounded-full px-2.5 py-[3px] ring-1 ${
              bloated
                ? "ring-amber-500/55 dark:ring-amber-400/55"
                : "ring-black/[0.11] dark:ring-white/[0.16]"
            }`}
          >
            {bloated ? (
              <span className="shrink-0 font-mono text-[9px] font-bold leading-none text-amber-600 dark:text-amber-300">
                !
              </span>
            ) : isRunning ? (
              <span className="flex shrink-0 items-center gap-[2.5px]">
                <span className="office-typing-dot-1 h-[4px] w-[4px] rounded-full bg-indigo-500 dark:bg-indigo-300" />
                <span className="office-typing-dot-2 h-[4px] w-[4px] rounded-full bg-emerald-500 dark:bg-emerald-300" />
                <span className="office-typing-dot-3 h-[4px] w-[4px] rounded-full bg-orange-500 dark:bg-orange-300" />
              </span>
            ) : (
              <span className="h-[4.5px] w-[4.5px] shrink-0 rounded-full bg-sky-500 dark:bg-sky-300" />
            )}
            {workHint && (
              <span className="truncate text-[9px] font-medium leading-none text-neutral-800 dark:text-neutral-100">
                {workHint}
              </span>
            )}
          </div>
          {/* Tiny comic thought trail dot */}
          <span className="mt-[2px] h-[4px] w-[4px] rounded-full bg-white/92 shadow-xs dark:bg-[#2B2E3A]" />
        </div>
      )}

      {/* Animated Cartoon Character Seated Behind Cute Wooden Desk */}
      <div className="relative z-10 flex flex-col items-center">
        <div
          className={`relative z-10 ${compact ? "-mb-[23px]" : "-mb-[26px]"}`}
          title={`${toolBadge(tool)} · ${formatCompactTokens(tokens)} (${pct}%)${primary?.model ? ` · ${primary.model}` : ""}`}
        >
          <ToolCartoonAvatar
            tool={tool}
            liveness={liveness}
            bloated={bloated}
            size={compact ? 52 : 58}
            className="pet-float-shadow"
          />
        </div>

        {/* Illustrated Cute Wooden Desk + Potted Cactus + Glowing Monitor + Grounded Floor Shadow */}
        <svg
          width={compact ? 148 : 160}
          height={compact ? 38 : 42}
          viewBox="0 0 160 42"
          fill="none"
          className="pet-float-shadow pointer-events-none relative z-20 shrink-0"
          aria-hidden="true"
        >
          {/* Soft grounded floor shadow ellipse directly beneath desk legs */}
          <ellipse cx="80" cy="38.2" rx="66" ry="3.4" fill="#0F172A" fillOpacity="0.16" />
          <ellipse cx="80" cy="38.4" rx="50" ry="1.9" fill="#0F172A" fillOpacity="0.22" />

          {/* Wooden Desk Legs & Front Bevel */}
          <rect
            x="23"
            y="28"
            width="6"
            height="10"
            rx="2"
            fill="#B45309"
            stroke="#78350F"
            strokeWidth="1.35"
          />
          <rect
            x="131"
            y="28"
            width="6"
            height="10"
            rx="2"
            fill="#B45309"
            stroke="#78350F"
            strokeWidth="1.35"
          />
          {/* Subtle under-desk crossbar */}
          <rect
            x="28"
            y="29.5"
            width="104"
            height="3"
            rx="1.2"
            fill="#D97706"
            stroke="#78350F"
            strokeWidth="1.1"
          />

          {/* Thick Warm Oak Tabletop with Crisp Dark Outline */}
          <rect
            x="12"
            y="21"
            width="136"
            height="8.5"
            rx="3.4"
            fill="#FDE68A"
            stroke="#78350F"
            strokeWidth="1.5"
          />
          <line
            x1="18"
            y1="23.4"
            x2="142"
            y2="23.4"
            stroke="#FFFBEB"
            strokeWidth="1.2"
            strokeLinecap="round"
            opacity="0.85"
          />

          {/* Tiny Potted Cactus on Left */}
          <g>
            {/* Terracotta pot */}
            <path
              d="M24 21L22.5 14.5H31.5L30 21Z"
              fill="#FB923C"
              stroke="#7C2D12"
              strokeWidth="1.25"
              strokeLinejoin="round"
            />
            <rect
              x="21.5"
              y="13"
              width="11"
              height="2.4"
              rx="1.1"
              fill="#F97316"
              stroke="#7C2D12"
              strokeWidth="1.15"
            />
            {/* Plump green saguaro cactus + tiny arm */}
            <rect
              x="24.6"
              y="5.6"
              width="4.8"
              height="7.6"
              rx="2.4"
              fill="#34D399"
              stroke="#065F46"
              strokeWidth="1.15"
            />
            <path
              d="M29.4 9.8H31.4C32.2 9.8 32.6 9.2 32.6 8.3V7.6"
              stroke="#065F46"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d="M29.4 9.8H31.4C32.2 9.8 32.6 9.2 32.6 8.3V7.6"
              stroke="#34D399"
              strokeWidth="1.25"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            {/* Tiny pink cactus blossom */}
            <circle cx="27" cy="4.8" r="1.45" fill="#F472B6" stroke="#831843" strokeWidth="0.7" />
          </g>

          {/* Tiny Cozy Coffee Mug */}
          <g>
            <rect
              x="100"
              y="15.2"
              width="6.5"
              height="5.8"
              rx="1.6"
              fill="#FFFFFF"
              stroke="#475569"
              strokeWidth="1.2"
            />
            <path
              d="M106.5 16.8C108.4 16.8 108.4 19.6 106.5 19.6"
              stroke="#475569"
              strokeWidth="1.15"
              fill="none"
            />
            {isRunning && (
              <path
                d="M103.2 13.8C102.6 12.2 104.2 11.2 103.6 9.8"
                stroke="#94A3B8"
                strokeWidth="1.15"
                strokeLinecap="round"
                className="office-steam-puff-1"
              />
            )}
          </g>

          {/* Glowing Mini Monitor on Right */}
          <g>
            <rect
              x="114"
              y="5.5"
              width="25"
              height="14"
              rx="2.6"
              fill="#1E293B"
              stroke="#0F172A"
              strokeWidth="1.35"
            />
            <rect
              x="116.2"
              y="7.6"
              width="20.6"
              height="9.8"
              rx="1.4"
              fill="#0F172A"
            />
            <g className={isRunning ? "office-monitor-flicker" : ""}>
              <line
                x1="118.4"
                y1="10.2"
                x2="128.5"
                y2="10.2"
                stroke="#38BDF8"
                strokeWidth="1.35"
                strokeLinecap="round"
              />
              <line
                x1="118.4"
                y1="12.9"
                x2="133"
                y2="12.9"
                stroke="#34D399"
                strokeWidth="1.35"
                strokeLinecap="round"
              />
              <line
                x1="118.4"
                y1="15.4"
                x2="125"
                y2="15.4"
                stroke="#A78BFA"
                strokeWidth="1.2"
                strokeLinecap="round"
              />
            </g>
            <circle
              cx="134.8"
              cy="15.4"
              r="1.05"
              fill={isRunning ? "#34D399" : "#38BDF8"}
              className={liveness !== "idle" ? "office-led-blink" : ""}
            />
            <rect x="124.5" y="19.5" width="4" height="1.8" fill="#475569" />
          </g>
        </svg>
      </div>

      {/* Floating RPG-Style Micro-Nameplate Directly Beneath Character & Desk */}
      <div
        data-pet-nameplates="true"
        className="relative z-30 -mt-1 flex items-center justify-center"
      >
        <div
          title={`${room.workspace_name} · ${toolBadge(tool)} · ${livenessLabel(liveness)} · ${formatCompactTokens(tokens)} (${pct}%)`}
          className={`pet-glass-surface flex h-[19px] items-center gap-1.5 rounded-full px-2 font-mono text-[9px] font-semibold tabular-nums ring-1 ${
            bloated
              ? "text-amber-800 ring-amber-500/55 dark:text-amber-200 dark:ring-amber-400/55"
              : "text-neutral-900 ring-black/[0.11] dark:text-neutral-50 dark:ring-white/[0.16]"
          }`}
        >
          <NameplateLivenessDot liveness={liveness} />
          <span>{toolBadge(tool)}</span>
          <div className="h-[4px] w-[30px] overflow-hidden rounded-full bg-black/[0.12] dark:bg-white/[0.16]">
            <div
              className={`h-full rounded-full ${
                bloated ? "bg-amber-500 dark:bg-amber-400" : accent.bar
              }`}
              style={{ width: `${Math.max(8, pct)}%` }}
            />
          </div>
          <span className={bloated ? "office-bloat-pulse" : ""}>{pct}%</span>
        </div>
      </div>
    </div>
  );
}

/** True Borderless Full-Team Multi-AI Round Table Desktop Pet Diorama (up to 6 seated) */
function PetRoundTableScene({
  room,
  sessions,
  bloatThreshold,
  compact,
  onExpandOffice,
}: {
  room: OfficeRoomView;
  sessions: ActiveSessionView[];
  bloatThreshold: number;
  compact: boolean;
  onExpandOffice?: () => void;
}) {
  const seated = sessions.slice(0, 6);
  const overflowCount = Math.max(0, sessions.length - seated.length);
  const isRunning = room.liveness === "running";
  const labelMap = buildCoworkerLabelMap(sessions);

  // Dynamically scaled wooden conference table: 2-3 AIs -> 216px, 4 AIs -> 248px, 5-6 AIs -> 284px
  const tableWidth = seated.length <= 3 ? 216 : seated.length === 4 ? 248 : 284;
  const cx = tableWidth / 2;
  const tableRx = tableWidth / 2 - 18;
  const rimRx = tableRx + 1;
  const innerRx = Math.max(66, tableRx - 13);
  const shadowRx = Math.max(76, tableRx - 5);
  const shadowCoreRx = Math.round(tableRx * 0.58);
  const mugOffset = Math.round(tableRx * 0.52);

  const avatarSize = compact
    ? seated.length >= 6
      ? 35
      : seated.length === 5
        ? 38
        : seated.length === 4
          ? 41
          : seated.length === 3
            ? 44
            : 46
    : seated.length >= 6
      ? 38
      : seated.length === 5
        ? 42
        : seated.length === 4
          ? 46
          : seated.length === 3
            ? 49
            : 52;

  const avatarGapClass =
    seated.length <= 2
      ? "gap-7"
      : seated.length === 3
        ? "gap-3"
        : seated.length === 4
          ? "gap-2"
          : seated.length === 5
            ? "gap-1.5"
            : "gap-1";

  return (
    <div
      data-pet-scene="round-table"
      data-table-width={tableWidth}
      data-seated-count={seated.length}
      className={`relative flex min-h-0 w-full flex-col items-center justify-center bg-transparent ${
        compact ? "shrink-0" : "flex-1"
      }`}
    >
      {/* Floating Animated Lightbulb & Discussion Dots Bouncing Directly in Open Air */}
      <div className="office-idea-bubble pet-bubble-shadow pointer-events-none relative z-30 -mb-1.5 flex flex-col items-center">
        <div className="pet-glass-surface flex items-center gap-1.5 rounded-full px-2.5 py-[3px] ring-1 ring-amber-500/45 dark:ring-amber-400/45">
          <svg
            width="11"
            height="11"
            viewBox="0 0 12 12"
            fill="none"
            className={isRunning ? "office-bulb-glow" : ""}
            aria-hidden="true"
          >
            <path
              d="M6 1.2C3.9 1.2 2.4 2.7 2.4 4.7C2.4 6 3.1 7 4.1 7.7V8.8C4.1 9.2 4.4 9.5 4.8 9.5H7.2C7.6 9.5 7.9 9.2 7.9 8.8V7.7C8.9 7 9.6 6 9.6 4.7C9.6 2.7 8.1 1.2 6 1.2Z"
              fill="#FDE047"
              stroke="#B45309"
              strokeWidth="1.05"
            />
            <line
              x1="4.7"
              y1="10.8"
              x2="7.3"
              y2="10.8"
              stroke="#B45309"
              strokeWidth="1.1"
              strokeLinecap="round"
            />
          </svg>
          <span className="flex items-center gap-[2.5px]">
            <span className="office-typing-dot-1 h-[4px] w-[4px] rounded-full bg-indigo-500 dark:bg-indigo-300" />
            <span className="office-typing-dot-2 h-[4px] w-[4px] rounded-full bg-emerald-500 dark:bg-emerald-300" />
            <span className="office-typing-dot-3 h-[4px] w-[4px] rounded-full bg-orange-500 dark:bg-orange-300" />
          </span>
        </div>
        <span className="mt-[2px] h-[4px] w-[4px] rounded-full bg-white/92 shadow-xs dark:bg-[#2B2E3A]" />
      </div>

      {/* Participating Animated Cartoon AIs Seated in a Semicircular Arc */}
      <div
        className={`relative z-10 flex w-full items-end justify-center pt-0.5 ${avatarGapClass}`}
      >
        {seated.map((sv, idx) => {
          const live: SessionLiveness = sv.liveness ?? room.liveness;
          const isStandby = live === "idle" && room.liveness !== "idle";
          const bloated =
            sv.session.is_active &&
            live !== "idle" &&
            isSessionBloated(sv, bloatThreshold);
          const label = labelMap.get(sv.session.id) ?? toolBadge(sv.session.tool);
          const archOffset = getArcOffsetClass(seated.length, idx);

          return (
            <div
              key={sv.session.id}
              data-seat-liveness={live}
              className={`flex flex-col items-center ${archOffset} ${
                isStandby ? "opacity-[0.86]" : ""
              }`}
              title={`${label} · ${livenessLabel(live, isStandby)} · ${formatCompactTokens(sv.session.input_tokens)} (${Math.round(sv.usage_ratio * 100)}%)${sv.model ? ` · ${sv.model}` : ""}`}
            >
              <ToolCartoonAvatar
                tool={sv.session.tool}
                liveness={live}
                standby={isStandby}
                bloated={bloated}
                size={avatarSize}
                animDelayMs={idx * 220}
                className="pet-float-shadow"
              />
            </div>
          );
        })}
        {overflowCount > 0 &&
          (onExpandOffice ? (
            <button
              type="button"
              data-no-drag="true"
              data-tauri-drag-region="false"
              data-pet-overflow-badge="true"
              onClick={(e) => {
                e.stopPropagation();
                onExpandOffice();
              }}
              onKeyDown={(e) => {
                e.stopPropagation();
              }}
              title={`还有 ${overflowCount} 位会话参与此目标 · 点击展开悬浮办公室`}
              className="pet-glass-surface mb-3 cursor-pointer rounded-full px-1.5 py-0.5 font-mono text-[9px] font-semibold text-neutral-800 ring-1 ring-black/[0.12] transition-colors hover:bg-white hover:text-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none dark:text-neutral-100 dark:ring-white/[0.18] dark:hover:bg-[#262834] dark:hover:text-indigo-300"
            >
              +{overflowCount}
            </button>
          ) : (
            <span className="pet-glass-surface mb-3 rounded-full px-1.5 py-0.5 font-mono text-[9px] font-semibold text-neutral-800 ring-1 ring-black/[0.11] dark:text-neutral-100 dark:ring-white/[0.16]">
              +{overflowCount}
            </span>
          ))}
      </div>

      {/* Dynamically Scaled Cozy Round Wooden Conference Table + Grounded Floor Shadow */}
      <svg
        width={tableWidth}
        height={compact ? 30 : 34}
        viewBox={`0 0 ${tableWidth} 34`}
        fill="none"
        className="pet-float-shadow pointer-events-none relative z-20 -mt-3.5 shrink-0"
        aria-hidden="true"
      >
        {/* Soft grounded floor shadow ellipse directly under the round table */}
        <ellipse cx={cx} cy="29.6" rx={shadowRx} ry="3.8" fill="#0F172A" fillOpacity="0.16" />
        <ellipse cx={cx} cy="29.8" rx={shadowCoreRx} ry="2.2" fill="#0F172A" fillOpacity="0.24" />

        {/* Central Wooden Pedestal Base */}
        <path
          d={`M${cx - 9} 20H${cx + 9}L${cx + 14} 28.5C${cx + 14} 29.8 ${cx + 7.7} 30.8 ${cx} 30.8C${cx - 7.7} 30.8 ${cx - 14} 29.8 ${cx - 14} 28.5Z`}
          fill="#B45309"
          stroke="#78350F"
          strokeWidth="1.35"
          strokeLinejoin="round"
        />

        {/* Thick Beveled Wooden Table Rim */}
        <ellipse
          cx={cx}
          cy="15.8"
          rx={rimRx}
          ry="9.6"
          fill="#D97706"
          stroke="#78350F"
          strokeWidth="1.45"
        />
        {/* Warm Oak Tabletop Surface */}
        <ellipse
          cx={cx}
          cy="13.2"
          rx={tableRx}
          ry="8.8"
          fill="#FDE68A"
          stroke="#78350F"
          strokeWidth="1.45"
        />
        <ellipse cx={cx} cy="11.8" rx={innerRx} ry="5.2" fill="#FFFBEB" fillOpacity="0.65" />

        {/* Shared Blueprint / Notes Sheet in Center of Table */}
        <rect
          x={cx - 15}
          y="8.4"
          width="30"
          height="8"
          rx="1.6"
          fill="#FFFFFF"
          stroke="#475569"
          strokeWidth="1"
        />
        <line
          x1={cx - 11}
          y1="11"
          x2={cx + 4}
          y2="11"
          stroke="#6366F1"
          strokeWidth="1.15"
          strokeLinecap="round"
        />
        <line
          x1={cx - 11}
          y1="13.7"
          x2={cx + 10}
          y2="13.7"
          stroke="#10B981"
          strokeWidth="1.15"
          strokeLinecap="round"
        />

        {/* Tiny Coffee Mugs Seated on Table Edges */}
        <circle cx={cx - mugOffset} cy="12.6" r="3" fill="#FFFFFF" stroke="#78350F" strokeWidth="1.05" />
        <circle cx={cx - mugOffset} cy="12.6" r="1.5" fill="#92400E" />
        <circle cx={cx + mugOffset} cy="12.6" r="3" fill="#FFFFFF" stroke="#78350F" strokeWidth="1.05" />
        <circle cx={cx + mugOffset} cy="12.6" r="1.5" fill="#B45309" />
        {tableWidth >= 284 && (
          <g>
            <circle cx={cx - mugOffset - 22} cy="13.8" r="2.5" fill="#FFFBEB" stroke="#78350F" strokeWidth="1" />
            <circle cx={cx - mugOffset - 22} cy="13.8" r="1.2" fill="#D97706" />
          </g>
        )}
      </svg>

      {/* RPG-Style Floating Translucent Numbered Coworker Nameplates */}
      <div
        data-pet-nameplates="true"
        className={`relative z-30 -mt-1 flex flex-wrap items-center justify-center ${
          seated.length <= 2
            ? "w-full gap-4"
            : seated.length === 3
              ? "w-full gap-1.5"
              : seated.length <= 5
                ? "w-full gap-1"
                : "max-w-[260px] gap-x-1.5 gap-y-1"
        }`}
      >
        {seated.map((sv) => {
          const live: SessionLiveness = sv.liveness ?? room.liveness;
          const isStandby = live === "idle" && room.liveness !== "idle";
          const bloated =
            sv.session.is_active &&
            live !== "idle" &&
            isSessionBloated(sv, bloatThreshold);
          const pct = Math.min(100, Math.round(sv.usage_ratio * 100));
          const label = labelMap.get(sv.session.id) ?? toolBadge(sv.session.tool);
          return (
            <div
              key={sv.session.id}
              data-nameplate-label={label}
              data-nameplate-liveness={live}
              title={`${label} · ${livenessLabel(live, isStandby)} · ${formatCompactTokens(sv.session.input_tokens)} (${pct}%)${sv.model ? ` · ${sv.model}` : ""}`}
              className={`pet-glass-surface flex h-[18px] shrink-0 items-center rounded-full font-mono font-semibold leading-none tabular-nums ring-1 ${
                seated.length === 5
                  ? "gap-[3px] px-[5px] text-[8px]"
                  : seated.length >= 4
                    ? "gap-1 px-1.5 text-[8.5px]"
                    : "gap-1 px-2 text-[9px]"
              } ${
                bloated
                  ? "text-amber-800 ring-amber-500/55 dark:text-amber-200 dark:ring-amber-400/55"
                  : isStandby
                    ? "text-slate-600 ring-slate-400/35 dark:text-slate-300 dark:ring-slate-500/40"
                    : "text-neutral-900 ring-black/[0.11] dark:text-neutral-50 dark:ring-white/[0.16]"
              }`}
            >
              <NameplateLivenessDot liveness={live} />
              <span>{label}</span>
              <span className={bloated ? "office-bloat-pulse" : ""}>{pct}%</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// =============================================================================
// 3B. True Borderless `全员` (All-Hands Multi-Work Floor) Scene
// =============================================================================

export interface PetAllHandsSceneProps {
  rooms: OfficeRoomView[];
  bloatThreshold: number;
  onSelectRoom: (room: OfficeRoomView) => void;
  onExpandOffice: () => void;
  onIslandPointerDown?: (
    e: React.PointerEvent<HTMLButtonElement>,
    room: OfficeRoomView,
  ) => void;
  onIslandClick?: (
    e: React.MouseEvent<HTMLButtonElement>,
    room: OfficeRoomView,
  ) => void;
}

/**
 * True Borderless `全员` All-Hands Multi-Work Floor for `"pet"` mode:
 * floats up to 4 active Goals/Topics side-by-side directly on the transparent macOS desktop
 * with ZERO outer card/box/border — pure floating mini-desk/round-table islands, avatars,
 * subagent mini-bot pips, and crisp frosted topic+count pills!
 */
export function PetAllHandsScene({
  rooms,
  bloatThreshold,
  onSelectRoom,
  onExpandOffice,
  onIslandPointerDown,
  onIslandClick,
}: PetAllHandsSceneProps) {
  const visibleRooms = rooms.slice(0, 4);
  const overflowCount = Math.max(0, rooms.length - visibleRooms.length);
  const isTwoRoomRow = visibleRooms.length <= 2;

  return (
    <div
      data-pet-scene="all-hands"
      data-island-count={visibleRooms.length}
      className="relative flex min-h-0 w-full flex-1 flex-col items-center justify-center bg-transparent"
    >
      <div
        className={`grid w-full grid-cols-2 items-end justify-items-center bg-transparent ${
          isTwoRoomRow ? "gap-x-2.5 px-1" : "gap-x-2 gap-y-2 px-0.5"
        }`}
      >
        {visibleRooms.map((room, roomIdx) => {
          const displaySessions = getRoomDisplaySessions(room);
          const isTeam = displaySessions.length >= 2;
          const islandAvatars = displaySessions.slice(0, 4);
          const extraAvatars = Math.max(0, displaySessions.length - islandAvatars.length);
          const labelMap = buildCoworkerLabelMap(displaySessions);
          const islandSubagents = room.subagents;
          const visibleMiniBots = islandSubagents.slice(0, 2);
          const extraSubagents = Math.max(0, islandSubagents.length - visibleMiniBots.length);

          const roomBloated = displaySessions.some(
            (sv) =>
              sv.session.is_active &&
              (sv.liveness ?? room.liveness) !== "idle" &&
              isSessionBloated(sv, bloatThreshold),
          );

          const centerThird = visibleRooms.length === 3 && roomIdx === 2;
          const isRunning = room.liveness === "running";

          const avatarSize = !isTeam
            ? isTwoRoomRow
              ? 42
              : 34
            : islandAvatars.length === 2
              ? isTwoRoomRow
                ? 36
                : 30
              : islandAvatars.length === 3
                ? isTwoRoomRow
                  ? 32
                  : 27
                : isTwoRoomRow
                  ? 28
                  : 25;

          const tooltipLines = [
            `${room.workspace_name} · ${room.topic_title}`,
            `${displaySessions.length} AI${islandSubagents.length > 0 ? ` · +${islandSubagents.length} 子Agent` : ""} · ${livenessLabel(room.liveness)}`,
            "点击跳转主窗并聚焦该话题 · 拖拽移动桌宠",
          ];

          return (
            <button
              key={room.room_key}
              type="button"
              data-pet-island="true"
              data-island-room-key={room.room_key}
              onPointerDown={(e) => {
                if (onIslandPointerDown) {
                  e.stopPropagation();
                  onIslandPointerDown(e, room);
                }
              }}
              onClick={(e) => {
                e.stopPropagation();
                if (onIslandClick) {
                  onIslandClick(e, room);
                } else {
                  onSelectRoom(room);
                }
              }}
              title={tooltipLines.join("\n")}
              className={`pet-island-interactive group/island relative flex min-w-0 max-w-full cursor-pointer flex-col items-center bg-transparent p-0.5 text-center outline-none hover:-translate-y-[2px] active:scale-[0.98] focus-visible:rounded-xl focus-visible:ring-2 focus-visible:ring-indigo-500/60 ${
                centerThird ? "col-span-2" : ""
              }`}
            >
              {/* Floating Mini-Desk/Mini-Table + Participating Avatars + Perched Subagent Pips */}
              <div className="relative flex items-end justify-center">
                <div className="relative flex flex-col items-center">
                  {/* Seated Avatars Behind Mini Furniture */}
                  <div
                    className={`relative z-10 flex items-end justify-center ${
                      !isTeam
                        ? isTwoRoomRow
                          ? "-mb-[14px]"
                          : "-mb-[11px]"
                        : isTwoRoomRow
                          ? "-mb-[11px]"
                          : "-mb-[9px]"
                    } ${
                      islandAvatars.length <= 2
                        ? "gap-1.5"
                        : islandAvatars.length === 3
                          ? "gap-0.5"
                          : "-space-x-1"
                    }`}
                  >
                    {islandAvatars.map((sv, idx) => {
                      const live: SessionLiveness = sv.liveness ?? room.liveness;
                      const isStandby = live === "idle" && room.liveness !== "idle";
                      const bloated =
                        sv.session.is_active &&
                        live !== "idle" &&
                        isSessionBloated(sv, bloatThreshold);
                      const label = labelMap.get(sv.session.id) ?? toolBadge(sv.session.tool);
                      return (
                        <div
                          key={sv.session.id}
                          title={`${label} · ${livenessLabel(live, isStandby)}`}
                          className={`flex flex-col items-center ${
                            isTeam ? getArcOffsetClass(islandAvatars.length, idx) : ""
                          } ${isStandby ? "opacity-85" : ""}`}
                        >
                          <ToolCartoonAvatar
                            tool={sv.session.tool}
                            liveness={live}
                            standby={isStandby}
                            bloated={bloated}
                            size={avatarSize}
                            animDelayMs={(roomIdx * 3 + idx) * 180}
                            className="pet-float-shadow"
                          />
                        </div>
                      );
                    })}
                    {extraAvatars > 0 && (
                      <span className="pet-glass-surface mb-2 ml-0.5 rounded-full px-1 py-[1px] font-mono text-[7.5px] font-semibold leading-none text-neutral-800 ring-1 ring-black/[0.11] dark:text-neutral-100 dark:ring-white/[0.16]">
                        +{extraAvatars}
                      </span>
                    )}
                  </div>

                  {/* Mini Wooden Round Table (2+ AIs) OR Mini Oak Desk (1 AI) */}
                  {isTeam ? (
                    <svg
                      width={isTwoRoomRow ? 114 : 108}
                      height={isTwoRoomRow ? 23 : 21}
                      viewBox="0 0 124 24"
                      fill="none"
                      className="pet-float-shadow pointer-events-none relative z-20 shrink-0"
                      aria-hidden="true"
                    >
                      <ellipse cx="62" cy="20.8" rx="48" ry="2.8" fill="#0F172A" fillOpacity="0.16" />
                      <ellipse cx="62" cy="21" rx="30" ry="1.6" fill="#0F172A" fillOpacity="0.22" />
                      <path
                        d="M56 14H68L71 20.2C71 21 67 21.6 62 21.6C57 21.6 53 21 53 20.2Z"
                        fill="#B45309"
                        stroke="#78350F"
                        strokeWidth="1.15"
                      />
                      <ellipse cx="62" cy="11.2" rx="52" ry="6.8" fill="#D97706" stroke="#78350F" strokeWidth="1.25" />
                      <ellipse cx="62" cy="9.4" rx="51" ry="6.2" fill="#FDE68A" stroke="#78350F" strokeWidth="1.25" />
                      <ellipse cx="62" cy="8.4" rx="42" ry="3.5" fill="#FFFBEB" fillOpacity="0.65" />
                      <rect x="52" y="6" width="20" height="5.4" rx="1.2" fill="#FFFFFF" stroke="#475569" strokeWidth="0.85" />
                      <line x1="55" y1="7.8" x2="65" y2="7.8" stroke="#6366F1" strokeWidth="0.95" strokeLinecap="round" />
                      <line x1="55" y1="9.8" x2="68" y2="9.8" stroke="#10B981" strokeWidth="0.95" strokeLinecap="round" />
                      <circle cx="34" cy="9.2" r="2.1" fill="#FFFFFF" stroke="#78350F" strokeWidth="0.85" />
                      <circle cx="90" cy="9.2" r="2.1" fill="#FFFFFF" stroke="#78350F" strokeWidth="0.85" />
                    </svg>
                  ) : (
                    <svg
                      width={isTwoRoomRow ? 104 : 92}
                      height={isTwoRoomRow ? 26 : 22}
                      viewBox="0 0 104 26"
                      fill="none"
                      className="pet-float-shadow pointer-events-none relative z-20 shrink-0"
                      aria-hidden="true"
                    >
                      <ellipse cx="52" cy="23.2" rx="42" ry="2.4" fill="#0F172A" fillOpacity="0.16" />
                      <ellipse cx="52" cy="23.4" rx="30" ry="1.4" fill="#0F172A" fillOpacity="0.22" />
                      <rect x="16" y="17.2" width="4" height="6" rx="1.2" fill="#B45309" stroke="#78350F" strokeWidth="1.1" />
                      <rect x="84" y="17.2" width="4" height="6" rx="1.2" fill="#B45309" stroke="#78350F" strokeWidth="1.1" />
                      <rect x="8" y="12.2" width="88" height="5.8" rx="2.3" fill="#FDE68A" stroke="#78350F" strokeWidth="1.25" />
                      <line x1="13" y1="14" x2="91" y2="14" stroke="#FFFBEB" strokeWidth="1" strokeLinecap="round" opacity="0.82" />
                      {/* Tiny Potted Plant */}
                      <path d="M18 12.2L17 8.2H22.6L21.6 12.2Z" fill="#FB923C" stroke="#7C2D12" strokeWidth="1" />
                      <rect x="18.3" y="3.8" width="3.2" height="4.6" rx="1.6" fill="#34D399" stroke="#065F46" strokeWidth="0.95" />
                      {/* Tiny Glowing Monitor */}
                      <rect x="72" y="3" width="16.5" height="9" rx="1.8" fill="#1E293B" stroke="#0F172A" strokeWidth="1.1" />
                      <g className={isRunning ? "office-monitor-flicker" : ""}>
                        <line x1="74.5" y1="6" x2="82" y2="6" stroke="#38BDF8" strokeWidth="1" strokeLinecap="round" />
                        <line x1="74.5" y1="8.4" x2="85.5" y2="8.4" stroke="#34D399" strokeWidth="1" strokeLinecap="round" />
                      </g>
                      <circle
                        cx="86.2"
                        cy="9.8"
                        r="0.8"
                        fill={isRunning ? "#34D399" : "#38BDF8"}
                        className="office-led-blink"
                      />
                    </svg>
                  )}
                </div>

                {/* Tiny Bouncing Subagent Mini-Bot Pips Perched Right Beside the Island */}
                {visibleMiniBots.length > 0 && (
                  <div
                    data-island-subagents="true"
                    className="pointer-events-none relative z-30 -ml-3.5 mb-[2px] flex items-end -space-x-1.5"
                  >
                    {visibleMiniBots.map((sub, sIdx) => (
                      <SubagentMiniSprite
                        key={sub.id}
                        name={sub.name}
                        role={sub.role}
                        status={sub.status}
                        size={16}
                        animDelayMs={(roomIdx * 2 + sIdx) * 150}
                        className="pet-minibot-shadow shrink-0"
                      />
                    ))}
                    {extraSubagents > 0 && (
                      <span className="pet-glass-surface mb-0.5 ml-0.5 rounded-full px-1 py-[0.5px] font-mono text-[7px] font-semibold leading-none text-emerald-700 ring-1 ring-emerald-500/35 dark:text-emerald-300 dark:ring-emerald-400/35">
                        +{extraSubagents}
                      </span>
                    )}
                  </div>
                )}
              </div>

              {/* Crisp Floating Frosted Topic + Count Pill Directly Underneath */}
              <div
                data-island-pill="true"
                className={`pet-glass-surface relative z-30 -mt-[2px] flex h-[19px] items-center gap-1 rounded-full px-2 leading-none ring-1 transition-colors group-hover/island:bg-white dark:group-hover/island:bg-[#232532] ${
                  isTwoRoomRow ? "max-w-[150px]" : "max-w-[162px]"
                } ${
                  roomBloated
                    ? "ring-amber-500/55 dark:ring-amber-400/55"
                    : room.is_focused
                      ? "ring-indigo-500/45 dark:ring-indigo-400/50"
                      : "ring-black/[0.11] dark:ring-white/[0.16]"
                }`}
              >
                <NameplateLivenessDot liveness={room.liveness} />
                <span className="truncate text-[8.5px] font-semibold tracking-tight text-neutral-900 group-hover/island:text-indigo-700 dark:text-neutral-50 dark:group-hover/island:text-indigo-300">
                  {room.topic_title}
                </span>
                <span className="shrink-0 text-[8px] text-neutral-400">·</span>
                <span className="shrink-0 font-mono text-[8px] font-semibold tabular-nums text-neutral-700 dark:text-neutral-200">
                  {displaySessions.length} AI
                </span>
                {islandSubagents.length > 0 && (
                  <span
                    className={`shrink-0 font-mono text-[8px] font-semibold tabular-nums ${
                      room.active_subagent_count > 0
                        ? "text-emerald-700 dark:text-emerald-300"
                        : "text-slate-500 dark:text-slate-400"
                    }`}
                  >
                    +{islandSubagents.length}子
                  </span>
                )}
              </div>
            </button>
          );
        })}
      </div>

      {/* Floating `+N 话题` Pill When >4 Live Rooms Exist -> Opens Full Office */}
      {overflowCount > 0 && (
        <button
          type="button"
          data-no-drag="true"
          data-tauri-drag-region="false"
          data-all-hands-overflow="true"
          onClick={(e) => {
            e.stopPropagation();
            onExpandOffice();
          }}
          title={`还有 ${overflowCount} 个活跃话题 · 点击展开悬浮办公室`}
          className="pet-glass-surface mt-1.5 flex h-[19px] shrink-0 cursor-pointer items-center gap-1 rounded-full px-2.5 font-mono text-[8.5px] font-semibold text-neutral-800 ring-1 ring-black/[0.12] transition-colors hover:bg-white hover:text-indigo-700 active:scale-[0.96] focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none dark:text-neutral-100 dark:ring-white/[0.18] dark:hover:bg-[#262834] dark:hover:text-indigo-300"
        >
          <span>+{overflowCount} 话题</span>
        </button>
      )}
    </div>
  );
}

// =============================================================================
// 4. Cozy Empty Office Scene (Zero Active Rooms)
// =============================================================================

export function EmptyOfficeScene({ compact = false }: { compact?: boolean } = {}) {
  if (compact) {
    return (
      <div
        data-pet-scene="empty-standby"
        className="relative flex min-h-0 w-full flex-1 flex-col items-center justify-center bg-transparent text-center"
      >
        <div className="relative z-10 flex items-end justify-center gap-1">
          {/* Curled-up sleeping Space Cat floating directly on desktop with soft rising Zzz */}
          <div className="-mb-1 -mr-1">
            <ToolCartoonAvatar
              tool="antigravity"
              liveness="idle"
              size={52}
              className="pet-float-shadow"
            />
          </div>

          {/* Cozy Tiny Wooden Desk with Lamp, Cactus & Blinking Standby Monitor */}
          <svg
            width="108"
            height="52"
            viewBox="0 0 108 52"
            fill="none"
            className="pet-float-shadow pointer-events-none shrink-0"
            aria-hidden="true"
          >
            {/* Grounded floor shadow ellipse directly beneath desk legs */}
            <ellipse cx="54" cy="48.2" rx="46" ry="3" fill="#0F172A" fillOpacity="0.16" />
            <ellipse cx="54" cy="48.4" rx="34" ry="1.8" fill="#0F172A" fillOpacity="0.22" />

            {/* Warm desk lamp glow */}
            <ellipse
              cx="26"
              cy="24"
              rx="13"
              ry="7.5"
              fill="#FDE68A"
              fillOpacity="0.34"
              className="office-lamp-glow"
            />
            <path
              d="M15 34L19 21L26 24"
              stroke="#334155"
              strokeWidth="1.7"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d="M23 21L30 24.8L25 27.2Z"
              fill="#6366F1"
              stroke="#312E81"
              strokeWidth="1.1"
            />
            <rect x="11.5" y="32" width="8" height="2.2" rx="1" fill="#334155" />

            {/* Sleeping monitor + blinking standby LED */}
            <rect
              x="40"
              y="18.5"
              width="25"
              height="14.5"
              rx="2.6"
              fill="#1E293B"
              stroke="#0F172A"
              strokeWidth="1.3"
            />
            <path
              d="M47.5 25.5H50.5M54.5 25.5H57.5"
              stroke="#64748B"
              strokeWidth="1.45"
              strokeLinecap="round"
            />
            <circle cx="61" cy="29.8" r="1.05" fill="#38BDF8" className="office-led-blink" />
            <rect x="50.5" y="33" width="4" height="1.6" fill="#475569" />

            {/* Steaming resting mug */}
            <rect
              x="71"
              y="28.5"
              width="5.6"
              height="5.4"
              rx="1.3"
              fill="#FFFFFF"
              stroke="#475569"
              strokeWidth="1.1"
            />
            <path
              d="M73.8 26.8C73.3 25.3 74.8 24.3 74.3 23"
              stroke="#94A3B8"
              strokeWidth="1.15"
              strokeLinecap="round"
              className="office-steam-puff-1"
            />

            {/* Tiny potted cactus */}
            <path
              d="M84 34L82.8 28H90.2L89 34Z"
              fill="#FB923C"
              stroke="#7C2D12"
              strokeWidth="1.15"
            />
            <rect
              x="84.5"
              y="21.8"
              width="4"
              height="6.4"
              rx="2"
              fill="#34D399"
              stroke="#065F46"
              strokeWidth="1.1"
            />
            <circle cx="86.5" cy="21" r="1.2" fill="#F472B6" />

            {/* Wooden desk with crisp dark outline */}
            <rect
              x="7"
              y="34"
              width="94"
              height="7.2"
              rx="2.8"
              fill="#FDE68A"
              stroke="#78350F"
              strokeWidth="1.4"
            />
            <line
              x1="12"
              y1="36.2"
              x2="96"
              y2="36.2"
              stroke="#FFFBEB"
              strokeWidth="1.1"
              strokeLinecap="round"
              opacity="0.82"
            />
            <rect
              x="15"
              y="41.2"
              width="4.5"
              height="6.8"
              rx="1.3"
              fill="#B45309"
              stroke="#78350F"
              strokeWidth="1.2"
            />
            <rect
              x="88.5"
              y="41.2"
              width="4.5"
              height="6.8"
              rx="1.3"
              fill="#B45309"
              stroke="#78350F"
              strokeWidth="1.2"
            />
          </svg>
        </div>

        {/* Tiny RPG-style Standby Nameplate directly beneath desk */}
        <div className="pet-glass-surface relative z-20 -mt-0.5 flex h-[18px] items-center gap-1.5 rounded-full px-2.5 text-[9px] font-medium text-neutral-800 ring-1 ring-black/[0.1] dark:text-neutral-100 dark:ring-white/[0.15]">
          <span className="h-[5px] w-[5px] rounded-full bg-indigo-400" />
          <span className="font-mono font-semibold">AGY</span>
          <span className="opacity-45">·</span>
          <span>安静待命中</span>
        </div>
      </div>
    );
  }

  return (
    <div className="office-stage-floor flex flex-col items-center justify-center rounded-xl border border-black/[0.07] px-4 py-5 text-center dark:border-white/[0.09]">
      <svg
        width="124"
        height="68"
        viewBox="0 0 124 68"
        fill="none"
        className="mb-2"
        aria-hidden="true"
      >
        {/* Soft studio window in backdrop */}
        <rect
          x="38"
          y="6"
          width="48"
          height="28"
          rx="5"
          fill="#E0F2FE"
          fillOpacity="0.55"
          stroke="#94A3B8"
          strokeWidth="1.2"
        />
        <line x1="62" y1="6" x2="62" y2="34" stroke="#94A3B8" strokeWidth="1" />
        <line x1="38" y1="20" x2="86" y2="20" stroke="#94A3B8" strokeWidth="1" />
        {/* Warm sun / moon glow */}
        <circle cx="50" cy="13" r="3.4" fill="#FDE047" />

        {/* Cozy wooden desk */}
        <rect
          x="16"
          y="46"
          width="92"
          height="8"
          rx="3"
          fill="#FDE68A"
          stroke="#92400E"
          strokeWidth="1.3"
        />
        <rect x="24" y="54" width="4.5" height="9" rx="1.2" fill="#B45309" />
        <rect x="95.5" y="54" width="4.5" height="9" rx="1.2" fill="#B45309" />

        {/* Desk lamp + warm glow */}
        <ellipse
          cx="40"
          cy="41"
          rx="11"
          ry="5.5"
          fill="#FDE68A"
          fillOpacity="0.34"
          className="office-lamp-glow"
        />
        <path d="M28 46L32 33L39 36" stroke="#475569" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M36 33L43 37L38 39.5Z" fill="#6366F1" stroke="#312E81" strokeWidth="1.1" />
        <rect x="24" y="43.5" width="9" height="2.5" rx="1.2" fill="#475569" />

        {/* Resting sleeping monitor + blinking standby LED */}
        <rect x="51" y="31" width="24" height="14" rx="2.5" fill="#1E293B" stroke="#0F172A" strokeWidth="1.2" />
        <path d="M58 38H61M65 38H68" stroke="#64748B" strokeWidth="1.4" strokeLinecap="round" />
        <circle cx="71.5" cy="42.2" r="1" fill="#38BDF8" className="office-led-blink" />
        <rect x="61" y="45" width="4" height="1.5" fill="#475569" />

        {/* Potted plant */}
        <path d="M88 46L86.5 39H94.5L93 46Z" fill="#FB923C" stroke="#7C2D12" strokeWidth="1.1" />
        <ellipse cx="90.5" cy="36.2" rx="4" ry="2.8" fill="#34D399" stroke="#065F46" strokeWidth="1.1" />

        {/* Steaming resting mug */}
        <rect x="78" y="41" width="5.5" height="5" rx="1.2" fill="#FFFFFF" stroke="#64748B" strokeWidth="1" />
        <path d="M80.5 39.5C80 38 81.5 37 81 35.8" stroke="#94A3B8" strokeWidth="1.1" strokeLinecap="round" className="office-steam-puff-1" />
      </svg>

      <div className="text-[12px] font-semibold tracking-tight text-neutral-800 dark:text-neutral-100">
        办公室安静待命中
      </div>
      <div className="mt-1 max-w-[240px] text-[10.5px] leading-relaxed text-neutral-500 dark:text-neutral-400">
        在 Antigravity / Codex / Claude 对话即刻入驻
      </div>
    </div>
  );
}

// =============================================================================
// 5. State 3 Grafting Courier Sprite (Carrying Distilled Scroll to Clean Desk)
// =============================================================================

export interface GraftingCourierSpriteProps {
  tool: ToolKind;
  phase: "pruning" | "press" | "confirmed";
  isError?: boolean;
}

export function GraftingCourierSprite({
  tool,
  phase,
  isError = false,
}: GraftingCourierSpriteProps) {
  const isConfirmed = phase === "confirmed";

  return (
    <div className="relative flex h-[34px] shrink-0 items-center justify-start">
      {/* Animated Cartoon Character Delivering Fresh Brief */}
      <div className={isConfirmed ? "" : "office-courier-dash"}>
        <ToolCartoonAvatar
          tool={tool}
          liveness={isConfirmed ? "recent" : "running"}
          bloated={Boolean(isError)}
          size={30}
          compact
        />
      </div>

      {/* Fresh Distilled Scroll -> Clean Desk Trail or Checkmark / Error Spark */}
      {isConfirmed ? (
        <svg
          width="18"
          height="18"
          viewBox="0 0 18 18"
          fill="none"
          className="-ml-1 shrink-0"
          aria-hidden="true"
        >
          {isError ? (
            <g>
              <circle cx="9" cy="9" r="7.5" fill="#FFE4E6" stroke="#BE123C" strokeWidth="1.3" />
              <path
                d="M6.3 6.3L11.7 11.7M11.7 6.3L6.3 11.7"
                stroke="#BE123C"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </g>
          ) : (
            <g>
              <circle cx="9" cy="9" r="7.5" fill="#D1FAE5" stroke="#047857" strokeWidth="1.3" />
              <path
                d="M5.6 9.3L8 11.6L12.6 6.4"
                stroke="#047857"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </g>
          )}
        </svg>
      ) : (
        <div className="-ml-1 flex items-center gap-0.5">
          <svg
            width="19"
            height="19"
            viewBox="0 0 20 20"
            fill="none"
            className="office-scroll-bob shrink-0"
            aria-hidden="true"
          >
            {/* Glowing rolled parchment brief */}
            <rect
              x="4"
              y="5.5"
              width="12"
              height="8.5"
              rx="2.5"
              fill="#FEF3C7"
              stroke="#B45309"
              strokeWidth="1.3"
            />
            <ellipse cx="4.5" cy="9.8" rx="1.6" ry="4.2" fill="#FDE68A" stroke="#B45309" strokeWidth="1.2" />
            <line x1="7.8" y1="8.4" x2="13.2" y2="8.4" stroke="#D97706" strokeWidth="1.1" strokeLinecap="round" />
            <line x1="7.8" y1="11.1" x2="11.8" y2="11.1" stroke="#D97706" strokeWidth="1.1" strokeLinecap="round" />
            <circle cx="10.2" cy="9.8" r="1.4" fill="#6366F1" />
          </svg>
          {/* Tiny clean destination desk icon */}
          <svg
            width="18"
            height="16"
            viewBox="0 0 18 16"
            fill="none"
            className="shrink-0 opacity-85"
            aria-hidden="true"
          >
            <path d="M1 8.5H4.2M3 6.8L4.6 8.5L3 10.2" stroke="#10B981" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
            <rect x="7" y="9.5" width="10" height="2.4" rx="1" fill="#FDE68A" stroke="#92400E" strokeWidth="1" />
            <rect x="8.2" y="12" width="1.2" height="2.4" fill="#B45309" />
            <rect x="14.6" y="12" width="1.2" height="2.4" fill="#B45309" />
            <rect x="9.6" y="4.8" width="5.4" height="4.2" rx="1" fill="#1E293B" stroke="#0F172A" strokeWidth="0.9" />
            <path d="M11 6.9H13.6" stroke="#34D399" strokeWidth="1" strokeLinecap="round" />
          </svg>
        </div>
      )}
    </div>
  );
}
