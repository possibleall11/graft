use std::io::Write;
use std::process::ExitCode;

use graft_mcp::{
    open_store_from_config, parse_cli_args, McpServer, DB_PATH_ENV_VAR, SERVER_NAME, VERSION,
};
use tracing_subscriber::EnvFilter;

fn print_usage() {
    let mut stderr = std::io::stderr().lock();
    let _ = writeln!(
        stderr,
        "{SERVER_NAME} {VERSION}\n\
         Standalone stdio MCP JSON-RPC 2.0 server for Graft.\n\n\
         USAGE:\n\
             {SERVER_NAME} [--db <path>]\n\n\
         OPTIONS:\n\
             --db <path>       Path to SQLite database (overrides {DB_PATH_ENV_VAR} and ~/.graft/graft.db)\n\
             -h, --help        Print help information\n\
             -V, --version     Print version information"
    );
}

fn main() -> ExitCode {
    let cli = match parse_cli_args(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(err) => {
            let _ = writeln!(std::io::stderr(), "error: {err}");
            return ExitCode::from(2);
        }
    };

    if cli.show_help {
        print_usage();
        return ExitCode::SUCCESS;
    }

    if cli.show_version {
        let _ = writeln!(std::io::stderr(), "{SERVER_NAME} {VERSION}");
        return ExitCode::SUCCESS;
    }

    // All diagnostic output MUST go strictly to stderr — stdout is reserved exclusively for JSON-RPC.
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_env_filter(filter)
        .init();

    let env_db = std::env::var(DB_PATH_ENV_VAR).ok();
    let store = match open_store_from_config(cli.db_path.as_deref(), env_db.as_deref()) {
        Ok(store) => store,
        Err(err) => {
            tracing::error!(error = %err, "failed to open Graft store");
            let _ = writeln!(std::io::stderr(), "error: failed to open Graft store: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut server = McpServer::new(store);
    if let Err(err) = server.serve_stdio() {
        tracing::error!(error = %err, "MCP stdio transport failed");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
