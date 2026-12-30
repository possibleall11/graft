//! Dual-window management, native macOS vibrancy surface setup,
//! and screen-clamped geometry helpers for Graft's `"main"` sidebar and `"pill"`
//! floating Desktop Pet AI Office / Micro-Pill window.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, LogicalPosition, LogicalSize, Manager, Position, Size, WebviewWindow};
use tokio::sync::{oneshot, Mutex as AsyncMutex};
use tracing::warn;

fn resize_lock() -> &'static AsyncMutex<()> {
    static LOCK: OnceLock<AsyncMutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| AsyncMutex::new(()))
}

/// Label of the main Reasoning Graph sidebar window.
pub const MAIN_WINDOW_LABEL: &str = "main";

/// Label of the floating Dynamic Micro-Pill window.
pub const PILL_WINDOW_LABEL: &str = "pill";

/// Default logical width of the main sidebar in Reasoning Tree mode.
pub const MAIN_TREE_WIDTH: f64 = 440.0;

/// Expanded logical width of the main sidebar in Causal DAG mode.
pub const MAIN_DAG_WIDTH: f64 = 760.0;

/// Minimum logical width of the main sidebar (matches `tauri.conf.json`).
pub const MAIN_MIN_WIDTH: f64 = 380.0;

/// Minimum logical height of the main sidebar (matches `tauri.conf.json`).
pub const MAIN_MIN_HEIGHT: f64 = 540.0;

/// Minimum logical width allowed when dynamically resizing the Micro-Pill.
pub const PILL_MIN_WIDTH: f64 = 48.0;

/// Minimum logical height allowed when dynamically resizing the Micro-Pill.
pub const PILL_MIN_HEIGHT: f64 = 24.0;

/// Default logical width of the Desktop Pet AI Office floating window at startup (matches `tauri.conf.json`).
pub const PILL_DEFAULT_WIDTH: f64 = 280.0;

/// Default logical height of the Desktop Pet AI Office floating window at startup (matches `tauri.conf.json`).
pub const PILL_DEFAULT_HEIGHT: f64 = 204.0;

/// Right-edge margin (logical pixels) used when placing the Micro-Pill on startup.
const PILL_STARTUP_MARGIN_RIGHT: f64 = 20.0;

/// Top-edge margin (logical pixels) used when placing the Micro-Pill on startup.
const PILL_STARTUP_MARGIN_TOP: f64 = 16.0;

/// Monitor usable work area in logical coordinates (excludes menu bar & Dock).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkArea {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl WorkArea {
    pub fn right(self) -> f64 {
        self.x + self.width
    }

    pub fn bottom(self) -> f64 {
        self.y + self.height
    }

    fn is_valid(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
            && self.right().is_finite()
            && self.bottom().is_finite()
    }
}

/// Window bounds in logical coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Serializable geometry returned by window-resizing IPC commands.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowGeometry {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl From<WindowRect> for WindowGeometry {
    fn from(r: WindowRect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }
    }
}

/// Layout mode of the main companion window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MainPanelMode {
    Tree,
    Dag,
}

impl MainPanelMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tree" => Ok(Self::Tree),
            "dag" => Ok(Self::Dag),
            other => Err(format!(
                "invalid main panel mode `{other}`: expected `tree` or `dag`"
            )),
        }
    }

    pub fn target_width(self) -> f64 {
        match self {
            Self::Tree => MAIN_TREE_WIDTH,
            Self::Dag => MAIN_DAG_WIDTH,
        }
    }
}

/// Compute the clamped logical target rectangle for `"main"` when toggling between
/// `"tree"` (`440px`) and `"dag"` (`760px`) modes within `work_area`.
pub fn compute_main_panel_rect(
    current: WindowRect,
    mode: MainPanelMode,
    work_area: WorkArea,
) -> WindowRect {
    let safe_x = if current.x.is_finite() { current.x } else { 0.0 };
    let safe_y = if current.y.is_finite() { current.y } else { 0.0 };
    let safe_h = if current.height.is_finite() && current.height > 0.0 {
        current.height
    } else {
        780.0
    };

    if !work_area.is_valid() {
        return WindowRect {
            x: safe_x,
            y: safe_y,
            width: mode.target_width().max(MAIN_MIN_WIDTH),
            height: safe_h.max(MAIN_MIN_HEIGHT),
        };
    }

    let min_w = MAIN_MIN_WIDTH.min(work_area.width);
    let min_h = MAIN_MIN_HEIGHT.min(work_area.height);
    let width = mode.target_width().clamp(min_w, work_area.width);
    let height = safe_h.clamp(min_h, work_area.height);

    let max_x = (work_area.right() - width).max(work_area.x);
    let max_y = (work_area.bottom() - height).max(work_area.y);
    let x = safe_x.clamp(work_area.x, max_x);
    let y = safe_y.clamp(work_area.y, max_y);

    WindowRect {
        x: x.round(),
        y: y.round(),
        width: width.round(),
        height: height.round(),
    }
}

/// Compute the clamped logical target rectangle for `"pill"` during dynamic state transitions
/// (Desktop Pet `280×188..236` ↔ Full Office `352×300..396` ↔ Minimized Capsule `188×48` ↔
/// Grafting Toast `256×52`).
///
/// When `anchor_right == true`, preserves the current right edge (`current.x + current.width`)
/// so expanding the pill grows leftward instead of clipping past the right screen edge.
pub fn compute_pill_resize_rect(
    current: WindowRect,
    target_width: f64,
    target_height: f64,
    anchor_right: bool,
    work_area: WorkArea,
) -> Result<WindowRect, String> {
    if !target_width.is_finite() || !target_height.is_finite() {
        return Err("pill target dimensions must be finite numbers".to_string());
    }
    if target_width <= 0.0 || target_height <= 0.0 {
        return Err("pill target dimensions must be positive".to_string());
    }

    let safe_x = if current.x.is_finite() { current.x } else { 0.0 };
    let safe_y = if current.y.is_finite() { current.y } else { 0.0 };
    let safe_cur_w = if current.width.is_finite() && current.width > 0.0 {
        current.width
    } else {
        PILL_DEFAULT_WIDTH
    };

    if !work_area.is_valid() {
        let width = target_width.max(PILL_MIN_WIDTH);
        let height = target_height.max(PILL_MIN_HEIGHT);
        let x = if anchor_right {
            safe_x + safe_cur_w - width
        } else {
            safe_x
        };
        return Ok(WindowRect {
            x: x.round(),
            y: safe_y.round(),
            width: width.round(),
            height: height.round(),
        });
    }

    let min_w = PILL_MIN_WIDTH.min(work_area.width);
    let min_h = PILL_MIN_HEIGHT.min(work_area.height);
    let width = target_width.clamp(min_w, work_area.width);
    let height = target_height.clamp(min_h, work_area.height);

    let desired_x = if anchor_right {
        (safe_x + safe_cur_w) - width
    } else {
        safe_x
    };

    let max_x = (work_area.right() - width).max(work_area.x);
    let max_y = (work_area.bottom() - height).max(work_area.y);
    let x = desired_x.clamp(work_area.x, max_x);
    let y = safe_y.clamp(work_area.y, max_y);

    Ok(WindowRect {
        x: x.round(),
        y: y.round(),
        width: width.round(),
        height: height.round(),
    })
}

/// Compute a clean initial top-right desktop anchor for the Micro-Pill inside `work_area`.
pub fn compute_initial_pill_position(
    pill_width: f64,
    pill_height: f64,
    work_area: WorkArea,
) -> (f64, f64) {
    if !work_area.is_valid() {
        return (20.0, 40.0);
    }
    let safe_w = if pill_width.is_finite() && pill_width > 0.0 {
        pill_width
    } else {
        PILL_DEFAULT_WIDTH
    };
    let safe_h = if pill_height.is_finite() && pill_height > 0.0 {
        pill_height
    } else {
        PILL_DEFAULT_HEIGHT
    };
    let min_w = 1.0_f64.min(work_area.width);
    let min_h = 1.0_f64.min(work_area.height);
    let w = safe_w.clamp(min_w, work_area.width);
    let h = safe_h.clamp(min_h, work_area.height);
    let max_x = (work_area.right() - w).max(work_area.x);
    let max_y = (work_area.bottom() - h).max(work_area.y);
    let x = (work_area.right() - w - PILL_STARTUP_MARGIN_RIGHT).clamp(work_area.x, max_x);
    let y = (work_area.y + PILL_STARTUP_MARGIN_TOP).clamp(work_area.y, max_y);
    (x.round(), y.round())
}

/// Apply native macOS vibrancy (`NSVisualEffectMaterial::UnderWindowBackground`,
/// `NSVisualEffectState::Active`, `radius = 16.0`) to `"main"`, cleanly falling back to
/// `NSVisualEffectMaterial::HudWindow` with `NSVisualEffectState::Active` if unavailable.
///
/// Locking `NSVisualEffectState::Active` keeps the window backdrop consistent across both
/// focused and unfocused states instead of flipping opacity on focus/blur.
pub fn apply_main_window_surface(window: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use window_vibrancy::{apply_vibrancy, NSVisualEffectMaterial, NSVisualEffectState};

        if let Err(err) = apply_vibrancy(
            window,
            NSVisualEffectMaterial::UnderWindowBackground,
            Some(NSVisualEffectState::Active),
            Some(16.0),
        ) {
            tracing::info!(
                error = %err,
                "UnderWindowBackground vibrancy unavailable; falling back to NSVisualEffectMaterial::HudWindow"
            );
            if let Err(v_err) = apply_vibrancy(
                window,
                NSVisualEffectMaterial::HudWindow,
                Some(NSVisualEffectState::Active),
                Some(16.0),
            ) {
                warn!(
                    error = %v_err,
                    "failed to apply macOS HudWindow vibrancy fallback on main window"
                );
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window;
    }
}

/// Configure the `"pill"` window surface and initial desktop position.
///
/// Intentionally does NOT attach `NSGlassEffectView` or `NSVisualEffectView` to `"pill"` so
/// dynamic resizing across Desktop Pet (`280×188..236`), Full Office (`352×300..396`),
/// Minimized Capsule (`188×48`), and Grafting Toast (`256×52`) renders purely via transparent
/// CSS rounding without AppKit square clipping artifacts.
pub fn configure_pill_window(window: &WebviewWindow) {
    if let Err(err) = window.set_visible_on_all_workspaces(true) {
        warn!(error = %err, "failed to set visible_on_all_workspaces on pill window");
    }

    if let Some(work_area) = resolve_work_area(window) {
        let (x, y) =
            compute_initial_pill_position(PILL_DEFAULT_WIDTH, PILL_DEFAULT_HEIGHT, work_area);
        if let Err(err) = window.set_position(Position::Logical(LogicalPosition::new(x, y))) {
            warn!(error = %err, "failed to set initial top-right position for pill window");
        }
    }
}

/// Toggle visibility of `"main"` (shows + focuses when hidden; hides when visible).
/// Returns the resulting visibility (`true` = visible).
pub fn toggle_main_window(app: &AppHandle) -> Result<bool, String> {
    let window = app
        .get_webview_window(MAIN_WINDOW_LABEL)
        .ok_or_else(|| "main window not found".to_string())?;
    let visible = window.is_visible().map_err(|e| e.to_string())?;
    if visible {
        window.hide().map_err(|e| e.to_string())?;
        Ok(false)
    } else {
        let _ = window.unminimize();
        window.show().map_err(|e| e.to_string())?;
        let _ = window.set_focus();
        Ok(true)
    }
}

/// Show and focus `"main"`.
pub fn show_main_window(app: &AppHandle) -> Result<(), String> {
    let window = app
        .get_webview_window(MAIN_WINDOW_LABEL)
        .ok_or_else(|| "main window not found".to_string())?;
    let _ = window.unminimize();
    window.show().map_err(|e| e.to_string())?;
    let _ = window.set_focus();
    Ok(())
}

/// Toggle visibility of `"pill"`. Returns the resulting visibility (`true` = visible).
pub fn toggle_pill_window(app: &AppHandle) -> Result<bool, String> {
    let window = app
        .get_webview_window(PILL_WINDOW_LABEL)
        .ok_or_else(|| "pill window not found".to_string())?;
    let visible = window.is_visible().map_err(|e| e.to_string())?;
    if visible {
        window.hide().map_err(|e| e.to_string())?;
        Ok(false)
    } else {
        window.show().map_err(|e| e.to_string())?;
        Ok(true)
    }
}

/// Hide `"pill"`.
pub fn hide_pill_window(app: &AppHandle) -> Result<(), String> {
    let window = app
        .get_webview_window(PILL_WINDOW_LABEL)
        .ok_or_else(|| "pill window not found".to_string())?;
    window.hide().map_err(|e| e.to_string())
}

/// Show `"pill"`.
pub fn show_pill_window(app: &AppHandle) -> Result<(), String> {
    let window = app
        .get_webview_window(PILL_WINDOW_LABEL)
        .ok_or_else(|| "pill window not found".to_string())?;
    window.show().map_err(|e| e.to_string())
}

/// Resize `"main"` to `"tree"` (`440px`) or `"dag"` (`760px`), clamped to the current
/// monitor's usable work area.
///
/// Serialized via `resize_lock()` and executed atomically (read + `set_size` + `set_position`)
/// inside a single `run_on_main_thread` turn so concurrent IPC calls never interleave.
pub async fn set_main_panel_mode(app: &AppHandle, mode_raw: &str) -> Result<WindowGeometry, String> {
    let mode = MainPanelMode::parse(mode_raw)?;
    let _guard = resize_lock().lock().await;
    let app_handle = app.clone();
    let (tx, rx) = oneshot::channel();

    app.run_on_main_thread(move || {
        let res = (|| {
            let window = app_handle
                .get_webview_window(MAIN_WINDOW_LABEL)
                .ok_or_else(|| "main window not found".to_string())?;
            let current = read_logical_window_rect(&window)?;
            let work_area = resolve_work_area(&window).unwrap_or(WorkArea {
                x: 0.0,
                y: 0.0,
                width: 1440.0,
                height: 900.0,
            });
            let next = compute_main_panel_rect(current, mode, work_area);
            apply_logical_rect(&window, next)?;
            Ok(next.into())
        })();
        let _ = tx.send(res);
    })
    .map_err(|e| format!("failed to schedule main panel resize on main thread: {e}"))?;

    rx.await
        .map_err(|_| "main panel resize task was cancelled".to_string())?
}

/// Dynamically resize `"pill"` to `(width, height)` clamped to the current monitor's
/// work area. When `anchor_right` is `true`, preserves the top-right anchor so expanding
/// the Dynamic Micro-Pill never clips off the right screen edge.
///
/// Serialized via `resize_lock()` and executed atomically (read + `set_size` + `set_position`)
/// inside a single `run_on_main_thread` turn so rapid hover/click transitions never interleave
/// or drift the right-edge anchor.
pub async fn resize_pill_window(
    app: &AppHandle,
    width: f64,
    height: f64,
    anchor_right: bool,
) -> Result<WindowGeometry, String> {
    if !width.is_finite() || !height.is_finite() {
        return Err("pill target dimensions must be finite numbers".to_string());
    }
    if width <= 0.0 || height <= 0.0 {
        return Err("pill target dimensions must be positive".to_string());
    }

    let _guard = resize_lock().lock().await;
    let app_handle = app.clone();
    let (tx, rx) = oneshot::channel();

    app.run_on_main_thread(move || {
        let res = (|| {
            let window = app_handle
                .get_webview_window(PILL_WINDOW_LABEL)
                .ok_or_else(|| "pill window not found".to_string())?;
            let current = read_logical_window_rect(&window)?;
            let work_area = resolve_work_area(&window).unwrap_or(WorkArea {
                x: 0.0,
                y: 0.0,
                width: 1440.0,
                height: 900.0,
            });
            let next = compute_pill_resize_rect(current, width, height, anchor_right, work_area)?;
            apply_logical_rect(&window, next)?;
            Ok(next.into())
        })();
        let _ = tx.send(res);
    })
    .map_err(|e| format!("failed to schedule pill resize on main thread: {e}"))?;

    rx.await
        .map_err(|_| "pill resize task was cancelled".to_string())?
}

fn safe_scale_factor(raw: f64) -> f64 {
    if raw.is_finite() && raw > 0.0 {
        raw
    } else {
        1.0
    }
}

fn resolve_work_area(window: &WebviewWindow) -> Option<WorkArea> {
    let monitor = window
        .current_monitor()
        .ok()
        .flatten()
        .or_else(|| window.primary_monitor().ok().flatten())?;
    let scale = safe_scale_factor(monitor.scale_factor());
    let wa = monitor.work_area();
    Some(WorkArea {
        x: f64::from(wa.position.x) / scale,
        y: f64::from(wa.position.y) / scale,
        width: f64::from(wa.size.width) / scale,
        height: f64::from(wa.size.height) / scale,
    })
}

fn read_logical_window_rect(window: &WebviewWindow) -> Result<WindowRect, String> {
    let scale = safe_scale_factor(window.scale_factor().unwrap_or(1.0));
    let pos = window.outer_position().map_err(|e| e.to_string())?;
    let size = window.outer_size().map_err(|e| e.to_string())?;
    Ok(WindowRect {
        x: f64::from(pos.x) / scale,
        y: f64::from(pos.y) / scale,
        width: f64::from(size.width) / scale,
        height: f64::from(size.height) / scale,
    })
}

trait WindowFrameOps {
    fn set_size(&mut self, width: f64, height: f64) -> Result<(), String>;
    fn set_position(&mut self, x: f64, y: f64) -> Result<(), String>;
}

struct TauriWindowFrameOps<'a> {
    window: &'a WebviewWindow,
}

impl WindowFrameOps for TauriWindowFrameOps<'_> {
    fn set_size(&mut self, width: f64, height: f64) -> Result<(), String> {
        self.window
            .set_size(Size::Logical(LogicalSize::new(width, height)))
            .map_err(|e| e.to_string())
    }

    fn set_position(&mut self, x: f64, y: f64) -> Result<(), String> {
        self.window
            .set_position(Position::Logical(LogicalPosition::new(x, y)))
            .map_err(|e| e.to_string())
    }
}

/// Apply size BEFORE position so macOS `NSWindow::setContentSize:` (which anchors the
/// bottom-left corner and shifts the top-left `y` upward when height grows) NEVER leaves
/// the window drifted vertically. Finalizing with `set_position` (`setFrameTopLeftPoint:`)
/// strictly locks the final top-left origin to `(next.x, next.y)`.
fn apply_logical_rect_with_ops(
    ops: &mut impl WindowFrameOps,
    next: WindowRect,
) -> Result<(), String> {
    ops.set_size(next.width, next.height)?;
    ops.set_position(next.x, next.y)?;
    Ok(())
}

fn apply_logical_rect(window: &WebviewWindow, next: WindowRect) -> Result<(), String> {
    let mut ops = TauriWindowFrameOps { window };
    apply_logical_rect_with_ops(&mut ops, next)
}

#[cfg(test)]
mod tests {
    use super::*;

    const STANDARD_WORK_AREA: WorkArea = WorkArea {
        x: 0.0,
        y: 25.0,
        width: 1440.0,
        height: 875.0,
    };

    #[test]
    fn pill_expand_anchor_right_preserves_right_edge_and_never_clips() {
        // Resting pill 76x30 sitting 20px from right edge of a 1440px screen (right = 1420).
        let current = WindowRect {
            x: 1344.0,
            y: 41.0,
            width: 76.0,
            height: 30.0,
        };
        let expanded =
            compute_pill_resize_rect(current, 268.0, 164.0, true, STANDARD_WORK_AREA).unwrap();

        assert_eq!(expanded.width, 268.0);
        assert_eq!(expanded.height, 164.0);
        assert_eq!(expanded.x + expanded.width, 1420.0);
        assert_eq!(expanded.x, 1152.0);
        assert_eq!(expanded.y, 41.0);
        assert!(expanded.x + expanded.width <= STANDARD_WORK_AREA.right());
    }

    #[test]
    fn pill_collapse_anchor_right_returns_to_same_right_edge() {
        let expanded = WindowRect {
            x: 1152.0,
            y: 41.0,
            width: 268.0,
            height: 164.0,
        };
        let resting =
            compute_pill_resize_rect(expanded, 76.0, 30.0, true, STANDARD_WORK_AREA).unwrap();

        assert_eq!(resting.width, 76.0);
        assert_eq!(resting.height, 30.0);
        assert_eq!(resting.x, 1344.0);
        assert_eq!(resting.x + resting.width, 1420.0);
    }

    #[test]
    fn pill_resize_clamps_left_right_top_bottom_and_negative_secondary_monitor() {
        let left_monitor = WorkArea {
            x: -1920.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        // Pill tucked near left edge of left monitor; expanding with anchor_right must clamp to -1920.
        let near_left = WindowRect {
            x: -1900.0,
            y: 1040.0,
            width: 76.0,
            height: 30.0,
        };
        let expanded = compute_pill_resize_rect(near_left, 268.0, 164.0, true, left_monitor).unwrap();
        assert_eq!(expanded.x, -1920.0);
        assert_eq!(expanded.y, 1080.0 - 164.0);
        assert_eq!(expanded.width, 268.0);
        assert_eq!(expanded.height, 164.0);

        // Non-anchored expansion near right edge still clamps inside work area.
        let near_right = WindowRect {
            x: 1380.0,
            y: 10.0,
            width: 76.0,
            height: 30.0,
        };
        let clamped =
            compute_pill_resize_rect(near_right, 268.0, 164.0, false, STANDARD_WORK_AREA).unwrap();
        assert_eq!(clamped.x, 1440.0 - 268.0);
        assert_eq!(clamped.y, 25.0);
    }

    #[test]
    fn pill_resize_rejects_non_positive_or_non_finite_dimensions() {
        let current = WindowRect {
            x: 100.0,
            y: 100.0,
            width: 76.0,
            height: 30.0,
        };
        assert!(compute_pill_resize_rect(current, 0.0, 30.0, true, STANDARD_WORK_AREA).is_err());
        assert!(compute_pill_resize_rect(current, -10.0, 30.0, true, STANDARD_WORK_AREA).is_err());
        assert!(
            compute_pill_resize_rect(current, f64::NAN, 30.0, true, STANDARD_WORK_AREA).is_err()
        );
        assert!(
            compute_pill_resize_rect(current, 76.0, f64::INFINITY, true, STANDARD_WORK_AREA)
                .is_err()
        );
    }

    #[test]
    fn main_panel_mode_expands_and_clamps_within_small_monitor() {
        let current = WindowRect {
            x: 980.0,
            y: 40.0,
            width: 440.0,
            height: 780.0,
        };
        let dag = compute_main_panel_rect(current, MainPanelMode::Dag, STANDARD_WORK_AREA);
        assert_eq!(dag.width, 760.0);
        assert_eq!(dag.height, 780.0);
        // Must shift left so right edge (x + 760) stays within 1440.
        assert_eq!(dag.x, 1440.0 - 760.0);
        assert_eq!(dag.y, 40.0);

        let tree = compute_main_panel_rect(dag, MainPanelMode::Tree, STANDARD_WORK_AREA);
        assert_eq!(tree.width, 440.0);
        assert_eq!(tree.x, dag.x);

        // Tiny monitor narrower than 760px clamps width to work_area.width.
        let tiny = WorkArea {
            x: 0.0,
            y: 0.0,
            width: 640.0,
            height: 480.0,
        };
        let clamped_dag = compute_main_panel_rect(current, MainPanelMode::Dag, tiny);
        assert_eq!(clamped_dag.width, 640.0);
        assert_eq!(clamped_dag.height, 480.0);
        assert_eq!(clamped_dag.x, 0.0);
        assert_eq!(clamped_dag.y, 0.0);
    }

    #[test]
    fn main_panel_mode_parser_handles_valid_and_invalid_values() {
        assert_eq!(MainPanelMode::parse("tree").unwrap(), MainPanelMode::Tree);
        assert_eq!(MainPanelMode::parse(" DAG ").unwrap(), MainPanelMode::Dag);
        assert!(MainPanelMode::parse("kanban").is_err());
    }

    #[test]
    fn initial_pill_position_sits_top_right_with_margin() {
        assert_eq!(PILL_DEFAULT_WIDTH, 280.0);
        assert_eq!(PILL_DEFAULT_HEIGHT, 204.0);
        let (x, y) = compute_initial_pill_position(
            PILL_DEFAULT_WIDTH,
            PILL_DEFAULT_HEIGHT,
            STANDARD_WORK_AREA,
        );
        assert_eq!(x, 1440.0 - 280.0 - 20.0);
        assert_eq!(y, 25.0 + 16.0);
        assert_eq!(x + PILL_DEFAULT_WIDTH, 1420.0);
        assert!(y + PILL_DEFAULT_HEIGHT <= STANDARD_WORK_AREA.bottom());
    }

    #[test]
    fn tauri_conf_pill_window_matches_desktop_pet_defaults_and_flags() {
        let conf: serde_json::Value =
            serde_json::from_str(include_str!("../tauri.conf.json")).expect("valid tauri.conf.json");
        let windows = conf["app"]["windows"]
            .as_array()
            .expect("app.windows array");
        let pill = windows
            .iter()
            .find(|w| w["label"].as_str() == Some(PILL_WINDOW_LABEL))
            .expect("pill window definition");

        assert_eq!(pill["title"].as_str(), Some("Graft Office Pet"));
        assert_eq!(pill["width"].as_f64(), Some(PILL_DEFAULT_WIDTH));
        assert_eq!(pill["height"].as_f64(), Some(PILL_DEFAULT_HEIGHT));
        assert_eq!(pill["resizable"].as_bool(), Some(false));
        assert_eq!(pill["decorations"].as_bool(), Some(false));
        assert_eq!(pill["transparent"].as_bool(), Some(true));
        assert_eq!(pill["alwaysOnTop"].as_bool(), Some(true));
        assert_eq!(pill["shadow"].as_bool(), Some(false));
        assert_eq!(pill["skipTaskbar"].as_bool(), Some(true));
        assert_eq!(pill["visible"].as_bool(), Some(true));
        assert_eq!(pill["visibleOnAllWorkspaces"].as_bool(), Some(true));
    }

    #[test]
    fn desktop_pet_all_four_modes_transition_right_anchored_and_clamp_bottom_cleanly() {
        // Default Desktop Pet startup position (280x204) anchored 20px from right edge (right = 1420).
        let (init_x, init_y) = compute_initial_pill_position(
            PILL_DEFAULT_WIDTH,
            PILL_DEFAULT_HEIGHT,
            STANDARD_WORK_AREA,
        );
        let pet_default = WindowRect {
            x: init_x,
            y: init_y,
            width: PILL_DEFAULT_WIDTH,
            height: PILL_DEFAULT_HEIGHT,
        };
        assert_eq!(pet_default.x, 1140.0);
        assert_eq!(pet_default.y, 41.0);
        assert_eq!(pet_default.x + pet_default.width, 1420.0);

        // 1. Desktop Pet height adjustments across 280 x 188..236 preserve right edge and origin.
        let pet_standby =
            compute_pill_resize_rect(pet_default, 280.0, 188.0, true, STANDARD_WORK_AREA).unwrap();
        assert_eq!(pet_standby, WindowRect { x: 1140.0, y: 41.0, width: 280.0, height: 188.0 });

        let pet_tall =
            compute_pill_resize_rect(pet_standby, 280.0, 236.0, true, STANDARD_WORK_AREA).unwrap();
        assert_eq!(pet_tall, WindowRect { x: 1140.0, y: 41.0, width: 280.0, height: 236.0 });

        // 2. Desktop Pet -> Full Office (352 x 300..396) grows leftward preserving right edge 1420.
        let office_min =
            compute_pill_resize_rect(pet_tall, 352.0, 300.0, true, STANDARD_WORK_AREA).unwrap();
        assert_eq!(office_min, WindowRect { x: 1068.0, y: 41.0, width: 352.0, height: 300.0 });
        assert_eq!(office_min.x + office_min.width, 1420.0);

        let office_max =
            compute_pill_resize_rect(office_min, 352.0, 396.0, true, STANDARD_WORK_AREA).unwrap();
        assert_eq!(office_max, WindowRect { x: 1068.0, y: 41.0, width: 352.0, height: 396.0 });
        assert_eq!(office_max.x + office_max.width, 1420.0);

        // 3. Full Office -> Minimized Capsule (188 x 48) shrinks right-anchored at 1420.
        let capsule =
            compute_pill_resize_rect(office_max, 188.0, 48.0, true, STANDARD_WORK_AREA).unwrap();
        assert_eq!(capsule, WindowRect { x: 1232.0, y: 41.0, width: 188.0, height: 48.0 });
        assert_eq!(capsule.x + capsule.width, 1420.0);

        // 4. Capsule -> Grafting Toast (256 x 52) stays right-anchored at 1420.
        let toast =
            compute_pill_resize_rect(capsule, 256.0, 52.0, true, STANDARD_WORK_AREA).unwrap();
        assert_eq!(toast, WindowRect { x: 1164.0, y: 41.0, width: 256.0, height: 52.0 });
        assert_eq!(toast.x + toast.width, 1420.0);

        // 5. Grafting Toast -> Desktop Pet (280 x 204) restores exact startup coordinates.
        let restored = compute_pill_resize_rect(
            toast,
            PILL_DEFAULT_WIDTH,
            PILL_DEFAULT_HEIGHT,
            true,
            STANDARD_WORK_AREA,
        )
        .unwrap();
        assert_eq!(restored, pet_default);

        // 6. Bottom-edge clamping across all 4 modes when anchored near bottom of work_area (bottom = 900).
        let pet_near_bottom = WindowRect {
            x: 1140.0,
            y: 696.0,
            width: 280.0,
            height: 204.0,
        };
        let pet_tall_clamped =
            compute_pill_resize_rect(pet_near_bottom, 280.0, 236.0, true, STANDARD_WORK_AREA)
                .unwrap();
        assert_eq!(pet_tall_clamped.y, STANDARD_WORK_AREA.bottom() - 236.0);
        assert_eq!(pet_tall_clamped.x + pet_tall_clamped.width, 1420.0);

        let office_clamped =
            compute_pill_resize_rect(pet_near_bottom, 352.0, 396.0, true, STANDARD_WORK_AREA)
                .unwrap();
        assert_eq!(office_clamped.y, STANDARD_WORK_AREA.bottom() - 396.0);
        assert_eq!(office_clamped.x, 1068.0);
        assert_eq!(office_clamped.x + office_clamped.width, 1420.0);

        let capsule_near_bottom = WindowRect {
            x: 1232.0,
            y: 852.0,
            width: 188.0,
            height: 48.0,
        };
        let restored_from_bottom = compute_pill_resize_rect(
            capsule_near_bottom,
            PILL_DEFAULT_WIDTH,
            PILL_DEFAULT_HEIGHT,
            true,
            STANDARD_WORK_AREA,
        )
        .unwrap();
        assert_eq!(restored_from_bottom.y, STANDARD_WORK_AREA.bottom() - 204.0);
        assert_eq!(restored_from_bottom.x, 1140.0);

        let toast_from_bottom =
            compute_pill_resize_rect(capsule_near_bottom, 256.0, 52.0, true, STANDARD_WORK_AREA)
                .unwrap();
        assert_eq!(toast_from_bottom.y, STANDARD_WORK_AREA.bottom() - 52.0);
        assert_eq!(toast_from_bottom.x + toast_from_bottom.width, 1420.0);
    }

    #[test]
    fn initial_pill_position_and_resize_handle_tiny_subpixel_and_non_finite_work_area() {
        // Sub-1.0 logical work_area (e.g. 1px virtual screen at 2x scale = 0.5) must NEVER panic.
        let subpixel = WorkArea {
            x: 0.0,
            y: 0.0,
            width: 0.5,
            height: 0.5,
        };
        let (sx, sy) =
            compute_initial_pill_position(PILL_DEFAULT_WIDTH, PILL_DEFAULT_HEIGHT, subpixel);
        assert!(sx.is_finite() && sy.is_finite());
        assert_eq!((sx, sy), (0.0, 0.0));

        let pet_cur = WindowRect {
            x: 1140.0,
            y: 41.0,
            width: PILL_DEFAULT_WIDTH,
            height: PILL_DEFAULT_HEIGHT,
        };
        for (tw, th) in [
            (280.0, 188.0),
            (280.0, 236.0),
            (352.0, 300.0),
            (352.0, 396.0),
            (188.0, 48.0),
            (256.0, 52.0),
        ] {
            let r = compute_pill_resize_rect(pet_cur, tw, th, true, subpixel).unwrap();
            assert!(r.x.is_finite() && r.y.is_finite() && r.width.is_finite() && r.height.is_finite());
            assert_eq!(r.x, 0.0);
            assert_eq!(r.y, 0.0);
        }

        // Tiny monitor smaller than Desktop Pet (280x204) clamps both x and y cleanly inside bounds.
        let small = WorkArea {
            x: 10.0,
            y: 20.0,
            width: 100.0,
            height: 80.0,
        };
        let (tx, ty) =
            compute_initial_pill_position(PILL_DEFAULT_WIDTH, PILL_DEFAULT_HEIGHT, small);
        assert_eq!(tx, 10.0);
        assert_eq!(ty, 20.0);

        // Tight vertical monitor just barely taller than Desktop Pet (210px) clamps y so bottom stays inside.
        let tight_height = WorkArea {
            x: 10.0,
            y: 20.0,
            width: 400.0,
            height: 210.0,
        };
        let (hx, hy) =
            compute_initial_pill_position(PILL_DEFAULT_WIDTH, PILL_DEFAULT_HEIGHT, tight_height);
        assert_eq!(hx, 10.0 + 400.0 - 280.0 - 20.0);
        assert_eq!(hy, 20.0 + 6.0);
        assert_eq!(hy + PILL_DEFAULT_HEIGHT, tight_height.bottom());

        // Medium-tiny monitor (220x160): Capsule (188x48) fits; Pet (280x204) and Full Office (352x396) clamp to work_area.
        let medium_tiny = WorkArea {
            x: 10.0,
            y: 20.0,
            width: 220.0,
            height: 160.0,
        };
        let cap_tiny =
            compute_pill_resize_rect(pet_cur, 188.0, 48.0, true, medium_tiny).unwrap();
        assert_eq!(cap_tiny.width, 188.0);
        assert_eq!(cap_tiny.height, 48.0);
        assert!(cap_tiny.x >= medium_tiny.x && cap_tiny.x + cap_tiny.width <= medium_tiny.right());
        assert!(cap_tiny.y >= medium_tiny.y && cap_tiny.y + cap_tiny.height <= medium_tiny.bottom());

        let office_tiny =
            compute_pill_resize_rect(cap_tiny, 352.0, 396.0, true, medium_tiny).unwrap();
        assert_eq!(
            office_tiny,
            WindowRect {
                x: 10.0,
                y: 20.0,
                width: 220.0,
                height: 160.0,
            }
        );

        // Invalid / non-finite WorkAreas never panic and always return safe finite values.
        let invalid_work_areas = [
            WorkArea { x: 0.0, y: 0.0, width: 0.0, height: 800.0 },
            WorkArea { x: 0.0, y: 0.0, width: 1440.0, height: -10.0 },
            WorkArea { x: f64::NAN, y: 25.0, width: 1440.0, height: 875.0 },
            WorkArea { x: 0.0, y: f64::INFINITY, width: 1440.0, height: 875.0 },
            WorkArea { x: 0.0, y: 0.0, width: f64::INFINITY, height: 875.0 },
            WorkArea { x: 0.0, y: 0.0, width: 1440.0, height: f64::NEG_INFINITY },
            WorkArea { x: f64::MAX, y: 0.0, width: f64::MAX, height: 875.0 },
        ];
        for bad_wa in invalid_work_areas {
            let (ix, iy) =
                compute_initial_pill_position(PILL_DEFAULT_WIDTH, PILL_DEFAULT_HEIGHT, bad_wa);
            assert_eq!((ix, iy), (20.0, 40.0));

            let resized =
                compute_pill_resize_rect(pet_cur, 352.0, 396.0, true, bad_wa).unwrap();
            assert!(
                resized.x.is_finite()
                    && resized.y.is_finite()
                    && resized.width.is_finite()
                    && resized.height.is_finite()
            );
            assert_eq!(resized.width, 352.0);
            assert_eq!(resized.height, 396.0);
            assert_eq!(resized.x + resized.width, pet_cur.x + pet_cur.width);
        }

        // Non-finite or non-positive pill dimensions sanitize to defaults without emitting NaN.
        for (w, h) in [
            (f64::NAN, 204.0),
            (280.0, f64::INFINITY),
            (-10.0, 0.0),
            (f64::NEG_INFINITY, f64::NAN),
        ] {
            let (nx, ny) = compute_initial_pill_position(w, h, STANDARD_WORK_AREA);
            assert!(nx.is_finite() && ny.is_finite());
            assert_eq!(nx, 1440.0 - PILL_DEFAULT_WIDTH - 20.0);
            assert_eq!(ny, 25.0 + 16.0);
        }
    }

    /// Simulates macOS AppKit / `tao` window geometry semantics:
    /// - `set_size` (`NSWindow::setContentSize:`) keeps bottom-left fixed, shifting top `y`
    ///   upward whenever `height` increases (`new_y = (y + height) - new_height`).
    /// - `set_position` (`setFrameTopLeftPoint:`) sets top-left `(x, y)` directly.
    struct MockMacOsWindow {
        rect: WindowRect,
    }

    impl WindowFrameOps for MockMacOsWindow {
        fn set_size(&mut self, width: f64, height: f64) -> Result<(), String> {
            let bottom = self.rect.y + self.rect.height;
            self.rect.y = bottom - height;
            self.rect.width = width;
            self.rect.height = height;
            Ok(())
        }

        fn set_position(&mut self, x: f64, y: f64) -> Result<(), String> {
            self.rect.x = x;
            self.rect.y = y;
            Ok(())
        }
    }

    #[test]
    fn macos_bottom_left_set_content_size_never_drifts_pill_or_dag_top_edge() {
        // 1. Right-anchored pill expand 76x30 -> 268x164 near top of screen:
        // must land on exact (1152, 41, 268, 164), NOT y = -93.
        let resting = WindowRect {
            x: 1344.0,
            y: 41.0,
            width: 76.0,
            height: 30.0,
        };
        let mut pill = MockMacOsWindow { rect: resting };
        let expanded =
            compute_pill_resize_rect(resting, 268.0, 164.0, true, STANDARD_WORK_AREA).unwrap();
        apply_logical_rect_with_ops(&mut pill, expanded).unwrap();
        assert_eq!(pill.rect, expanded);
        assert_eq!(pill.rect.x, 1152.0);
        assert_eq!(pill.rect.y, 41.0);

        // Collapse back to 76x30 lands on exact original coordinates.
        let collapsed =
            compute_pill_resize_rect(pill.rect, 76.0, 30.0, true, STANDARD_WORK_AREA).unwrap();
        apply_logical_rect_with_ops(&mut pill, collapsed).unwrap();
        assert_eq!(pill.rect, resting);

        // 2. Bottom-clamped pill expand near bottom of screen lands on exact clamped y.
        let near_bottom = WindowRect {
            x: 1344.0,
            y: 860.0,
            width: 76.0,
            height: 30.0,
        };
        let mut bottom_pill = MockMacOsWindow { rect: near_bottom };
        let bottom_expanded =
            compute_pill_resize_rect(near_bottom, 268.0, 164.0, true, STANDARD_WORK_AREA).unwrap();
        apply_logical_rect_with_ops(&mut bottom_pill, bottom_expanded).unwrap();
        assert_eq!(bottom_pill.rect, bottom_expanded);
        assert_eq!(bottom_pill.rect.y, STANDARD_WORK_AREA.bottom() - 164.0);

        // 3. Main panel DAG expand with both x clamp and height clamp lands on exact rect.
        let small_work = WorkArea {
            x: 0.0,
            y: 25.0,
            width: 1280.0,
            height: 700.0,
        };
        let main_start = WindowRect {
            x: 820.0,
            y: 30.0,
            width: 440.0,
            height: 780.0,
        };
        let mut main_win = MockMacOsWindow { rect: main_start };
        let dag_rect = compute_main_panel_rect(main_start, MainPanelMode::Dag, small_work);
        apply_logical_rect_with_ops(&mut main_win, dag_rect).unwrap();
        assert_eq!(main_win.rect, dag_rect);
        assert_eq!(main_win.rect.x, 1280.0 - 760.0);
        assert_eq!(main_win.rect.y, 25.0);
        assert_eq!(main_win.rect.height, 700.0);
    }

    #[tokio::test]
    async fn serialized_concurrent_pill_resizes_never_interleave_or_drift_right_anchor() {
        use std::sync::{Arc, Mutex};

        let resting = WindowRect {
            x: 1344.0,
            y: 41.0,
            width: 76.0,
            height: 30.0,
        };
        let win = Arc::new(Mutex::new(MockMacOsWindow { rect: resting }));
        let serial = Arc::new(AsyncMutex::new(()));

        // Simulate rapid concurrent expand / toast / collapse IPC invocations.
        let ops = [
            (268.0, 164.0),
            (224.0, 38.0),
            (268.0, 164.0),
            (76.0, 30.0),
        ];

        let mut tasks = Vec::new();
        for (w, h) in ops {
            let win_c = Arc::clone(&win);
            let serial_c = Arc::clone(&serial);
            tasks.push(tokio::spawn(async move {
                let _guard = serial_c.lock().await;
                // Yield inside critical section to stress ordering; atomic read+size+pos runs together.
                tokio::task::yield_now().await;
                let mut locked = win_c.lock().unwrap();
                let cur = locked.rect;
                let next = compute_pill_resize_rect(cur, w, h, true, STANDARD_WORK_AREA).unwrap();
                apply_logical_rect_with_ops(&mut *locked, next).unwrap();
                // Every completed transition MUST preserve the exact right edge (1420) and y (41).
                assert_eq!(locked.rect.x + locked.rect.width, 1420.0);
                assert_eq!(locked.rect.y, 41.0);
            }));
        }

        for t in tasks {
            t.await.unwrap();
        }

        let final_rect = win.lock().unwrap().rect;
        assert_eq!(final_rect.x + final_rect.width, 1420.0);
        assert_eq!(final_rect.y, 41.0);
    }

    #[test]
    fn macos_set_content_size_preserves_right_anchor_and_top_y_across_all_desktop_pet_modes() {
        let (init_x, init_y) = compute_initial_pill_position(
            PILL_DEFAULT_WIDTH,
            PILL_DEFAULT_HEIGHT,
            STANDARD_WORK_AREA,
        );
        let startup = WindowRect {
            x: init_x,
            y: init_y,
            width: PILL_DEFAULT_WIDTH,
            height: PILL_DEFAULT_HEIGHT,
        };
        let mut pet_win = MockMacOsWindow { rect: startup };

        // Cycle through Desktop Pet (280x188..236), Full Office (352x300..396),
        // Minimized Capsule (188x48), Grafting Toast (256x52), and back to Desktop Pet (280x204).
        for (w, h) in [
            (280.0, 236.0),
            (352.0, 300.0),
            (352.0, 396.0),
            (188.0, 48.0),
            (256.0, 52.0),
            (280.0, 188.0),
            (PILL_DEFAULT_WIDTH, PILL_DEFAULT_HEIGHT),
        ] {
            let next =
                compute_pill_resize_rect(pet_win.rect, w, h, true, STANDARD_WORK_AREA).unwrap();
            apply_logical_rect_with_ops(&mut pet_win, next).unwrap();
            assert_eq!(pet_win.rect, next);
            assert_eq!(pet_win.rect.x + pet_win.rect.width, 1420.0);
            assert_eq!(pet_win.rect.y, 41.0);
        }
        assert_eq!(pet_win.rect, startup);
    }

    #[test]
    fn wider_borderless_team_pet_dimensions_right_anchor_and_clamp_cleanly() {
        // Default startup anchor (280x204) sitting 20px from right edge of 1440px screen (right = 1420).
        let (init_x, init_y) = compute_initial_pill_position(
            PILL_DEFAULT_WIDTH,
            PILL_DEFAULT_HEIGHT,
            STANDARD_WORK_AREA,
        );
        let startup = WindowRect {
            x: init_x,
            y: init_y,
            width: PILL_DEFAULT_WIDTH,
            height: PILL_DEFAULT_HEIGHT,
        };
        let mut mac_win = MockMacOsWindow { rect: startup };

        // 1. Top-right anchored transitions across wider borderless team pet sizes
        //    (explicitly covering 308x232, 348x238, 376x248 as well as All-Hands 368x256).
        let team_pet_sizes = [
            (308.0, 232.0),
            (348.0, 238.0),
            (376.0, 248.0),
            (368.0, 256.0),
            (304.0, 236.0),
            (352.0, 244.0),
            (PILL_DEFAULT_WIDTH, PILL_DEFAULT_HEIGHT),
        ];
        for (w, h) in team_pet_sizes {
            let next =
                compute_pill_resize_rect(mac_win.rect, w, h, true, STANDARD_WORK_AREA).unwrap();
            apply_logical_rect_with_ops(&mut mac_win, next).unwrap();
            assert_eq!(mac_win.rect.width, w);
            assert_eq!(mac_win.rect.height, h);
            assert_eq!(mac_win.rect.x, 1420.0 - w);
            assert_eq!(mac_win.rect.x + mac_win.rect.width, 1420.0);
            assert_eq!(mac_win.rect.y, 41.0);
            assert!(mac_win.rect.x >= STANDARD_WORK_AREA.x);
            assert!(mac_win.rect.x + mac_win.rect.width <= STANDARD_WORK_AREA.right());
            assert!(mac_win.rect.y + mac_win.rect.height <= STANDARD_WORK_AREA.bottom());
        }
        assert_eq!(mac_win.rect, startup);

        // 2. Bottom-edge clamping inside STANDARD_WORK_AREA (bottom = 900) for all wider sizes.
        let near_bottom = WindowRect {
            x: 1140.0,
            y: 696.0,
            width: PILL_DEFAULT_WIDTH,
            height: PILL_DEFAULT_HEIGHT,
        };
        for (w, h) in [(308.0, 232.0), (348.0, 238.0), (376.0, 248.0), (368.0, 256.0)] {
            let clamped =
                compute_pill_resize_rect(near_bottom, w, h, true, STANDARD_WORK_AREA).unwrap();
            assert_eq!(clamped.width, w);
            assert_eq!(clamped.height, h);
            assert_eq!(clamped.x, 1420.0 - w);
            assert_eq!(clamped.x + clamped.width, 1420.0);
            assert_eq!(clamped.y, STANDARD_WORK_AREA.bottom() - h);
            assert_eq!(clamped.y + clamped.height, STANDARD_WORK_AREA.bottom());
        }

        // 3. Negative secondary monitor left + bottom clamping for widest team pet (376x248).
        let left_monitor = WorkArea {
            x: -1920.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let near_left_bottom = WindowRect {
            x: -1900.0,
            y: 880.0,
            width: PILL_DEFAULT_WIDTH,
            height: PILL_DEFAULT_HEIGHT,
        };
        let left_clamped =
            compute_pill_resize_rect(near_left_bottom, 376.0, 248.0, true, left_monitor).unwrap();
        assert_eq!(left_clamped.x, -1920.0);
        assert_eq!(left_clamped.y, 1080.0 - 248.0);
        assert_eq!(left_clamped.width, 376.0);
        assert_eq!(left_clamped.height, 248.0);

        // 4. Tiny monitor (320x240): 308x232 fits cleanly, 348x238 clamps width, 376x248 clamps both.
        let tiny_320 = WorkArea {
            x: 10.0,
            y: 20.0,
            width: 320.0,
            height: 240.0,
        };
        let r_308 = compute_pill_resize_rect(startup, 308.0, 232.0, true, tiny_320).unwrap();
        assert_eq!(r_308.width, 308.0);
        assert_eq!(r_308.height, 232.0);
        assert!(r_308.x >= tiny_320.x && r_308.x + r_308.width <= tiny_320.right());
        assert!(r_308.y >= tiny_320.y && r_308.y + r_308.height <= tiny_320.bottom());

        let r_348 = compute_pill_resize_rect(r_308, 348.0, 238.0, true, tiny_320).unwrap();
        assert_eq!(r_348.width, 320.0);
        assert_eq!(r_348.height, 238.0);
        assert_eq!(r_348.x, 10.0);
        assert!(r_348.y >= tiny_320.y && r_348.y + r_348.height <= tiny_320.bottom());

        let r_376 = compute_pill_resize_rect(r_348, 376.0, 248.0, true, tiny_320).unwrap();
        assert_eq!(
            r_376,
            WindowRect {
                x: 10.0,
                y: 20.0,
                width: 320.0,
                height: 240.0,
            }
        );

        // 5. Ultra-tiny monitor (240x180): all wider team pet sizes clamp strictly inside bounds.
        let ultra_tiny = WorkArea {
            x: 0.0,
            y: 25.0,
            width: 240.0,
            height: 180.0,
        };
        for (w, h) in [(308.0, 232.0), (348.0, 238.0), (376.0, 248.0)] {
            let clamped = compute_pill_resize_rect(startup, w, h, true, ultra_tiny).unwrap();
            assert_eq!(
                clamped,
                WindowRect {
                    x: 0.0,
                    y: 25.0,
                    width: 240.0,
                    height: 180.0,
                }
            );
        }
    }
}
