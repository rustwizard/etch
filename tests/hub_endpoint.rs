//! End-to-end check that the Hub client honours `HF_ENDPOINT` and `HF_TOKEN`.
//!
//! `hf_hub::api::sync::Api::new()` ignores both variables, so `hub::client`
//! builds the client through `ApiBuilder::from_env` and passes `HF_TOKEN`
//! explicitly. A local HTTP endpoint stands in for the Hub: it must receive the
//! repository/file URL and the bearer token, and the CLI must report the
//! contextualized fetch failure.
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::TcpListener;
use std::process::Command;
use std::time::{Duration, Instant};

/// Accepts connections until the endpoint has been idle for two seconds,
/// answering every request with 404 and returning the raw request text.
fn serve(listener: TcpListener) -> Vec<String> {
    listener
        .set_nonblocking(true)
        .expect("set listener nonblocking");
    let mut requests = Vec::new();
    let mut idle_deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < idle_deadline {
        match listener.accept() {
            Ok((mut stream, _)) => {
                stream.set_nonblocking(false).expect("set stream blocking");
                let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
                let mut request = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).expect("read request") == 0 || line == "\r\n" {
                        break;
                    }
                    request.push_str(&line);
                }
                stream
                    .write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .expect("write response");
                requests.push(request);
                idle_deadline = Instant::now() + Duration::from_secs(2);
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(err) => panic!("accept failed: {err}"),
        }
    }
    requests
}

#[test]
fn cli_sends_requests_to_hf_endpoint_with_token() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind local endpoint");
    let addr = listener.local_addr().expect("local address");
    let server = std::thread::spawn(move || serve(listener));

    let dir = std::env::temp_dir().join(format!("etch-hub-endpoint-{}", std::process::id()));
    let output = Command::new(env!("CARGO_BIN_EXE_etch"))
        .args([
            "--model",
            "schnell",
            "--prompt",
            "x",
            "--n-steps",
            "1",
            "--cpu",
            "--no-cache",
            "--output",
        ])
        .arg(dir.join("out.png"))
        .env("HF_ENDPOINT", format!("http://{addr}"))
        .env("HF_TOKEN", "test-token")
        .env("HF_HOME", dir.join("hf-home"))
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost")
        .output()
        .expect("run the etch binary");

    let requests = server.join().expect("server thread");
    assert!(
        !requests.is_empty(),
        "the CLI never contacted HF_ENDPOINT; stderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    // Text encoders load in parallel, so several repos may be requested; every
    // request must target the configured endpoint and carry the token.
    let mut repo_ids = Vec::new();
    for request in &requests {
        let mut lines = request.lines();
        let request_line = lines.next().expect("request line");
        let path = request_line
            .split_whitespace()
            .nth(1)
            .expect("request path");
        let repo_id = path
            .strip_prefix('/')
            .and_then(|rest| rest.strip_suffix("/resolve/main/model.safetensors"))
            .unwrap_or_else(|| panic!("unexpected request line: {request_line}"));
        assert!(!repo_id.is_empty(), "request path has no repo id: {path}");
        repo_ids.push(repo_id.to_string());
        let has_auth = lines.any(|line| {
            line.split_once(':').is_some_and(|(name, value)| {
                name.eq_ignore_ascii_case("authorization") && value.trim() == "Bearer test-token"
            })
        });
        assert!(
            has_auth,
            "request to '{repo_id}' carried no Authorization header:\n{request}"
        );
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "CLI unexpectedly succeeded");
    let named = repo_ids.iter().any(|repo_id| {
        stderr.contains(&format!(
            "failed to fetch 'model.safetensors' from '{repo_id}'"
        ))
    });
    assert!(
        named,
        "no contextualized error naming one of {repo_ids:?}:\n{stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
