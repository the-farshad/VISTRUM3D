//! Desktop app: runs the VISTRUM3D interface server on a free local port and
//! shows the interface in a native window.
//!
//! Usage: vistrum-desktop [PROJECT_DIR]
//! Without an argument the project directory is ~/VISTRUM (created if needed).
//! Runs use the `vistrum` executable next to this program, or from PATH.

use std::path::PathBuf;

fn solver_path() -> PathBuf {
    let name = if cfg!(windows) {
        "vistrum.exe"
    } else {
        "vistrum"
    };
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join(name)))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(name))
}

fn project_dir() -> PathBuf {
    if let Some(arg) = std::env::args_os().nth(1) {
        let dir = PathBuf::from(arg);
        let _ = std::fs::create_dir_all(&dir);
        return dir;
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from);
    let dir = home.unwrap_or_else(|| PathBuf::from(".")).join("VISTRUM");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn main() {
    let rt = tokio::runtime::Runtime::new().expect("starting the async runtime");
    let listener = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .expect("opening a local port for the interface");
    let addr = listener.local_addr().expect("local address");
    let cfg = vistrum::server::ServerConfig {
        root: project_dir(),
        addr,
        localhost_only: true,
        launcher: "mpirun -np {n}".into(),
        solver: solver_path(),
    };
    rt.spawn(async move {
        if let Err(e) = vistrum::server::serve_on(listener, cfg).await {
            eprintln!("interface server stopped: {e:#}");
        }
    });
    let url = format!("http://{addr}/");
    tauri::Builder::default()
        .setup(move |app| {
            tauri::WebviewWindowBuilder::new(
                app,
                "main",
                tauri::WebviewUrl::External(url.parse()?),
            )
            .title("VISTRUM³ᴰ")
            .inner_size(1500.0, 950.0)
            .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("running the desktop app");
}
