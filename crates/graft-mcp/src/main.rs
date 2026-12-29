fn main() {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();

    tracing::info!(
        server = graft_mcp::SERVER_NAME,
        version = graft_mcp::VERSION,
        "graft-mcp scaffold initialized"
    );
}
