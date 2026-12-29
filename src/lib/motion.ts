import type { Transition } from "motion/react";

/** Crisp mechanical spring for shared-element layout morphs and toggles. */
export const SPRING_SNAPPY: Transition = {
  type: "spring",
  stiffness: 420,
  damping: 32,
  mass: 0.8,
};

/** Tighter spring tuned for the Dynamic Micro-Pill window morphing states. */
export const SPRING_PILL: Transition = {
  type: "spring",
  stiffness: 460,
  damping: 34,
  mass: 0.78,
};

/** Smooth grounded spring for bottom Family Tray & drawers. */
export const SPRING_SHEET: Transition = {
  type: "spring",
  stiffness: 400,
  damping: 36,
  mass: 0.85,
};

/** Micro blur-fade swap (<180ms) for text confirmation and status updates. */
export const BLUR_SWAP_INITIAL = {
  opacity: 0,
  y: 4,
  filter: "blur(4px)",
};

export const BLUR_SWAP_ANIMATE = {
  opacity: 1,
  y: 0,
  filter: "blur(0px)",
};

export const BLUR_SWAP_EXIT = {
  opacity: 0,
  y: -3,
  filter: "blur(4px)",
};

export const BLUR_SWAP_TRANSITION: Transition = {
  duration: 0.16,
  ease: [0.23, 1, 0.32, 1],
};
