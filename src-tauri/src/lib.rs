//! Graft Tauri 2 desktop companion shell for macOS 27+.
//!
//! Coordinates:
//! - Dual windows: `"main"` (Reasoning Graph Side Panel with native macOS Liquid Glass /
//!   HudWindow fallback) and `"pill"` (always-on-top transparent Desktop Pet AI Office / Micro-Pill).
//! - System Tray (`tray-icon`) with instant window toggles, lossless Antigravity handoff,
//!   and clean background-service teardown on Quit.
//! - Live `SessionWatcher` and `ProxyServer` orchestration with Tauri event forwarding.

pub mod commands;
pub mod handoff;
pub mod integrations;
pub mod office;
pub mod state;
pub mod window;

use tauri::image::Image;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, WindowEvent};
use tracing::{info, warn};

use crate::handoff::HandoffTarget;
use crate::state::AppState;
use crate::window::{MAIN_WINDOW_LABEL, PILL_WINDOW_LABEL};

const TRAY_ID: &str = "graft-tray";
const TRAY_TOGGLE_MAIN_ID: &str = "tray_toggle_main";
const TRAY_TOGGLE_PILL_ID: &str = "tray_toggle_pill";
const TRAY_HANDOFF_ANTIGRAVITY_ID: &str = "tray_handoff_antigravity";
const TRAY_QUIT_ID: &str = "tray_quit";

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let app_state = AppState::new().expect("failed to initialize Graft application state");

    let app = tauri::Builder::default()
        .manage(app_state)
        .setup(|app| {
            // 1. Apply native macOS 27 Liquid Glass (with HudWindow fallback) on "main".
            if let Some(main_win) = app.get_webview_window(MAIN_WINDOW_LABEL) {
                window::apply_main_window_surface(&main_win);
            }

            // 2. Keep "pill" cleanly transparent across all workspaces and anchor top-right.
            if let Some(pill_win) = app.get_webview_window(PILL_WINDOW_LABEL) {
                window::configure_pill_window(&pill_win);
            }

            // 3. Build system tray icon & menu.
            setup_system_tray(app.handle())?;

            // 4. Launch SessionWatcher, local Sawtooth ProxyServer, and event forwarders.
            state::start_background_services(app.handle().clone());

            info!("Graft desktop companion initialized");
            Ok(())
        })
        .on_window_event(|win, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let label = win.label();
                if label == MAIN_WINDOW_LABEL || label == PILL_WINDOW_LABEL {
                    let app_state = win.app_handle().state::<AppState>();
                    if !app_state.is_quitting() {
                        api.prevent_close();
                        let _ = win.hide();
                    }
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_runtime_info,
            commands::get_dashboard_state,
            commands::list_workspaces,
            commands::create_workspace,
            commands::set_active_workspace,
            commands::list_topics,
            commands::create_topic,
            commands::set_active_topic,
            commands::rebind_session_topic,
            commands::archive_topic,
            commands::get_topic_graph,
            commands::create_node,
            commands::update_node,
            commands::delete_node,
            commands::create_edge,
            commands::delete_edge,
            commands::accept_node,
            commands::reject_node,
            commands::check_redlines,
            commands::get_causal_chain,
            commands::compile_brief,
            commands::export_topic_to_project,
            commands::handoff_antigravity,
            commands::handoff_to_tool,
            commands::check_accessibility_permission,
            commands::open_accessibility_settings,
            commands::toggle_main_window,
            commands::show_main_window,
            commands::hide_pill_window,
            commands::show_pill_window,
            commands::set_main_panel_mode,
            commands::resize_pill_window,
            commands::get_proxy_status,
            commands::update_sawtooth_config,
            commands::trigger_manual_fold,
            commands::toggle_proxy,
            commands::get_settings,
            commands::update_settings,
            commands::translate_topic_now,
            commands::clear_topic_auto_nodes,
            commands::list_topic_translations,
            commands::detect_cli_distillers,
            commands::distill_session_now,
            commands::detect_integrations,
            commands::toggle_mcp_integration,
            commands::toggle_codex_graft_profile,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Graft desktop shell");

    app.run(|app_handle, event| match event {
        RunEvent::ExitRequested { api, .. } => {
            let app_state = app_handle.state::<AppState>();
            if !app_state.is_shutdown_complete() {
                api.prevent_exit();
                trigger_graceful_quit(app_handle.clone());
            }
        }
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { .. } => {
            let app_state = app_handle.state::<AppState>();
            if !app_state.is_quitting() {
                if let Err(err) = window::show_main_window(app_handle) {
                    warn!(error = %err, "failed to show main window on Dock reopen");
                }
            }
        }
        _ => {}
    });
}

fn setup_system_tray(app: &AppHandle) -> tauri::Result<()> {
    let toggle_main = MenuItem::with_id(
        app,
        TRAY_TOGGLE_MAIN_ID,
        "显示/隐藏推理图谱",
        true,
        None::<&str>,
    )?;
    let toggle_pill = MenuItem::with_id(
        app,
        TRAY_TOGGLE_PILL_ID,
        "显示/隐藏桌宠办公室",
        true,
        None::<&str>,
    )?;
    let handoff_ag = MenuItem::with_id(
        app,
        TRAY_HANDOFF_ANTIGRAVITY_ID,
        "Antigravity 无损开新窗",
        true,
        None::<&str>,
    )?;
    let separator = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, TRAY_QUIT_ID, "彻底退出 Graft", true, None::<&str>)?;

    let menu = Menu::with_items(
        app,
        &[&toggle_main, &toggle_pill, &handoff_ag, &separator, &quit],
    )?;

    let mut builder = TrayIconBuilder::with_id(TRAY_ID)
        .menu(&menu)
        .tooltip("Graft — Reasoning Graph & Sawtooth Companion")
        .show_menu_on_left_click(false)
        .on_menu_event(|app_handle, event| match event.id().as_ref() {
            TRAY_TOGGLE_MAIN_ID => {
                if let Err(err) = window::toggle_main_window(app_handle) {
                    warn!(error = %err, "tray toggle_main_window failed");
                }
            }
            TRAY_TOGGLE_PILL_ID => {
                if let Err(err) = window::toggle_pill_window(app_handle) {
                    warn!(error = %err, "tray toggle_pill_window failed");
                }
            }
            TRAY_HANDOFF_ANTIGRAVITY_ID => {
                let handle = app_handle.clone();
                tauri::async_runtime::spawn(async move {
                    let app_state = handle.state::<AppState>();
                    if let Err(err) = commands::perform_handoff(
                        &handle,
                        &app_state,
                        HandoffTarget::Antigravity,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await
                    {
                        warn!(error = %err, "tray Antigravity handoff failed");
                    }
                });
            }
            TRAY_QUIT_ID => {
                trigger_graceful_quit(app_handle.clone());
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                if let Err(err) = window::toggle_main_window(tray.app_handle()) {
                    warn!(error = %err, "tray left-click toggle_main_window failed");
                }
            }
        });

    if let Ok(icon) = Image::from_bytes(include_bytes!("../icons/32x32.png")) {
        builder = builder.icon(icon);
    } else if let Some(default_icon) = app.default_window_icon() {
        builder = builder.icon(default_icon.clone());
    }

    builder.build(app)?;
    Ok(())
}

/// Shut down `SessionWatcher` and `ProxyServer` cleanly once, then exit the application.
fn trigger_graceful_quit(app: AppHandle) {
    let app_state = app.state::<AppState>();
    if !app_state.begin_shutdown() {
        return;
    }

    tauri::async_runtime::spawn(async move {
        info!("shutting down Graft background services before exit");
        let app_state = app.state::<AppState>();
        app_state.shutdown_services().await;
        app_state.mark_shutdown_complete();
        app.exit(0);
    });
}
