use super::*;
use std::net::Ipv4Addr;
use tokio::net::TcpStream;

fn ip(last: u8) -> IpAddr {
    IpAddr::V4(Ipv4Addr::new(10, 0, 0, last))
}

#[test]
fn a_token_is_128_random_bits_registered_under_its_label() {
    let tokens = Tokens::default();
    let a = tokens.mint("sub-1");
    let b = tokens.mint("sub-2");
    assert_eq!(a.len(), 32);
    assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    assert_ne!(a, b);
    assert_eq!(tokens.label(&a).as_deref(), Some("sub-1"));
    tokens.remove(&a);
    assert!(!tokens.contains(&a));
    assert!(tokens.contains(&b));
}

/// A token with no 3-character run that a label, address or seq could
/// also contain.
const TOKEN: &str = "abcdefabcdefabcdefabcdefabcdefab";

/// Every run of 3 or more characters of `TOKEN` found in `text`.
fn token_slices_in(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    for len in 3..=TOKEN.len() {
        for start in 0..=TOKEN.len() - len {
            let slice = &TOKEN[start..start + len];
            if text.contains(slice) {
                found.push(slice.to_string());
            }
        }
    }
    found
}

fn callback_on_token() -> Callback {
    let mut headers = HeaderMap::new();
    headers.insert(NOTIFY_SEQ_HEADER, "42".parse().unwrap());
    Callback {
        token: TOKEN.to_string(),
        label: "sub-9".to_string(),
        peer: "10.0.0.9:7777".parse().unwrap(),
        headers,
        body: Bytes::from_static(b"{}"),
    }
}

#[test]
fn no_log_line_carries_any_part_of_the_token() {
    let cb = callback_on_token();
    for outcome in [
        "accepted",
        "answered 413",
        "answered 400",
        "refused: not a notification",
    ] {
        let line = notification_line("[test] notify", &cb, outcome);
        assert!(
            line.contains("sub-9") && line.contains("seq=42") && line.contains(outcome),
            "{line}"
        );
        assert_eq!(token_slices_in(&line), Vec::<String>::new(), "{line}");
    }
}

#[test]
fn debug_output_carries_no_part_of_a_token() {
    let cb = callback_on_token();
    assert_eq!(token_slices_in(&format!("{cb:?}")), Vec::<String>::new());
    let tokens = Tokens::default();
    tokens.insert(TOKEN, "sub-9");
    assert_eq!(format!("{tokens:?}"), "Tokens { count: 1 }");
}

#[test]
fn seq_is_the_header_or_a_dash() {
    let mut h = HeaderMap::new();
    assert_eq!(seq_field(&h), "seq=-");
    h.insert(NOTIFY_SEQ_HEADER, "42".parse().unwrap());
    assert_eq!(seq_of(&h), Some(42));
    assert_eq!(seq_field(&h), "seq=42");
    h.insert(NOTIFY_SEQ_HEADER, "x".parse().unwrap());
    assert_eq!(seq_field(&h), "seq=-");
}

#[test]
fn only_a_known_token_posted_under_the_prefix_routes() {
    let tokens = Tokens::default();
    let t = tokens.mint("s");
    let p = "/d443b/notify/";
    assert_eq!(
        route(&Method::POST, &format!("{p}{t}"), p, &tokens),
        Ok(t.clone())
    );
    assert_eq!(
        route(&Method::POST, &format!("/other/{t}"), p, &tokens),
        Err(StatusCode::NOT_FOUND)
    );
    assert_eq!(
        route(&Method::POST, &format!("{p}{t}x"), p, &tokens),
        Err(StatusCode::NOT_FOUND)
    );
    assert_eq!(
        route(&Method::GET, &format!("{p}{t}"), p, &tokens),
        Err(StatusCode::METHOD_NOT_ALLOWED)
    );
}

fn registry(total: usize, per_source: usize) -> Registry {
    let mut cfg = ListenerConfig::new("/p/", "test");
    cfg.max_connections = total;
    cfg.max_connections_per_source = per_source;
    Registry::new(&cfg)
}

/// Admit a connection from `source` that has finished opening.
fn admit_open(r: &mut Registry, source: IpAddr) -> ConnState {
    let (_, c) = r.admit(source);
    c.opening.store(false, Ordering::SeqCst);
    c
}

#[test]
fn a_source_past_its_cap_evicts_only_its_own_idle_connection() {
    let mut r = registry(64, 2);
    let other = admit_open(&mut r, ip(9));
    let first = admit_open(&mut r, ip(1));
    let _second = admit_open(&mut r, ip(1));
    assert!(r.make_room(ip(1)));
    assert!(
        lock(&first.draining).is_some(),
        "its idle-longest connection drains"
    );
    assert!(
        lock(&other.draining).is_none(),
        "another source's is untouched"
    );
}

#[test]
fn a_source_whose_connections_are_busy_or_opening_is_refused() {
    let mut r = registry(64, 2);
    let busy = admit_open(&mut r, ip(1));
    busy.busy.store(1, Ordering::SeqCst);
    let (_, opening) = r.admit(ip(1));
    assert!(!r.make_room(ip(1)));
    assert!(lock(&busy.draining).is_none());
    assert!(lock(&opening.draining).is_none());
}

#[test]
fn at_the_total_cap_a_newcomer_never_evicts_a_peer_holding_one() {
    let mut r = registry(3, 8);
    let nf = admit_open(&mut r, ip(1));
    let _a = admit_open(&mut r, ip(2));
    let _b = admit_open(&mut r, ip(3));
    // Every source holds one: no one holds two more than the newcomer.
    assert!(!r.make_room(ip(4)));
    assert!(lock(&nf.draining).is_none());
}

#[test]
fn at_the_total_cap_the_source_holding_most_gives_way() {
    let mut r = registry(3, 8);
    let nf = admit_open(&mut r, ip(1));
    let f1 = admit_open(&mut r, ip(2));
    let _f2 = admit_open(&mut r, ip(2));
    // ip(2) holds two, ip(1) one: a newcomer holding none takes from ip(2).
    assert!(r.make_room(ip(3)));
    assert!(lock(&f1.draining).is_some());
    assert!(lock(&nf.draining).is_none());
}

#[tokio::test]
async fn a_closed_list_permits_its_addresses_and_their_mapped_form() {
    let allow = SourceAllowList::only([ip(31)]);
    assert!(!allow.is_open());
    assert!(allow.permits(ip(31)).await);
    assert!(!allow.permits(ip(32)).await);
    let mapped = IpAddr::V6(Ipv4Addr::new(10, 0, 0, 31).to_ipv6_mapped());
    assert!(allow.permits(mapped).await);
    assert!(SourceAllowList::any().permits(ip(99)).await);
}

#[tokio::test]
async fn names_are_re_resolved_on_an_unlisted_source_at_most_once_per_period() {
    let allow = SourceAllowList::only(Vec::new())
        .with_names(["localhost".to_string()], Duration::from_secs(3600));
    assert!(!allow.permits(ip(5)).await);
    assert_eq!(allow.resolutions(), 1);
    // Unlisted again within the period: no second lookup.
    assert!(!allow.permits(ip(6)).await);
    assert_eq!(allow.resolutions(), 1);
    // What the lookup found is permitted without one.
    assert!(allow.permits(IpAddr::V4(Ipv4Addr::LOCALHOST)).await);
    assert_eq!(allow.resolutions(), 1);
}

#[tokio::test]
async fn a_resolved_name_admits_a_source_that_was_unlisted() {
    let allow =
        SourceAllowList::only([ip(1)]).with_names(["localhost".to_string()], Duration::ZERO);
    assert!(allow.permits(IpAddr::V4(Ipv4Addr::LOCALHOST)).await);
    assert!(allow.permits(ip(1)).await);
}

/// What the test listener forwards.
#[derive(Debug)]
struct Got {
    label: String,
    peer: IpAddr,
    seq: Option<u64>,
    body: Bytes,
}

async fn start(allow: SourceAllowList, cap: usize) -> (SocketAddr, Tokens, mpsc::Receiver<Got>) {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let tokens = Tokens::default();
    let (tx, rx) = mpsc::channel(8);
    let cfg = ListenerConfig::new("/n/", "[test] notify").with_max_body(cap);
    tokio::spawn(serve(
        l,
        cfg,
        tokens.clone(),
        allow,
        |cb: &Callback| {
            if cb.body.as_ref() == b"bad" {
                return Err("not a notification".to_string());
            }
            Ok(Got {
                label: cb.label.clone(),
                peer: cb.peer.ip(),
                seq: cb.seq(),
                body: cb.body.clone(),
            })
        },
        tx,
    ));
    (addr, tokens, rx)
}

async fn send(
    addr: SocketAddr,
    method: Method,
    path: &str,
    seq: Option<&str>,
    body: &[u8],
) -> StatusCode {
    let tcp = TcpStream::connect(addr).await.unwrap();
    let (send, conn) = h2::client::handshake(tcp).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let mut send = send.ready().await.unwrap();
    let mut req = http::Request::builder()
        .method(method)
        .uri(format!("http://{addr}{path}"))
        .header("content-type", "application/json");
    if let Some(k) = seq {
        req = req.header(NOTIFY_SEQ_HEADER, k);
    }
    let (resp, mut stream) = send
        .send_request(req.body(()).unwrap(), body.is_empty())
        .unwrap();
    if !body.is_empty() {
        stream
            .send_data(Bytes::copy_from_slice(body), true)
            .unwrap();
    }
    tokio::time::timeout(Duration::from_secs(5), resp)
        .await
        .expect("an answer within 5 s")
        .unwrap()
        .status()
}

#[tokio::test]
async fn a_notification_on_a_known_token_is_forwarded_and_answered_204() {
    let (addr, tokens, mut rx) = start(SourceAllowList::any(), 1024).await;
    let t = tokens.mint("sub-7");
    let status = send(addr, Method::POST, &format!("/n/{t}"), Some("12"), b"{}").await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let got = rx.recv().await.unwrap();
    assert_eq!(got.label, "sub-7");
    assert_eq!(got.peer, IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(got.seq, Some(12));
    assert_eq!(got.body.as_ref(), b"{}");
}

#[tokio::test]
async fn unknown_tokens_other_methods_and_paths_are_refused() {
    let (addr, tokens, mut rx) = start(SourceAllowList::any(), 1024).await;
    let t = tokens.mint("s");
    assert_eq!(
        send(addr, Method::POST, "/n/0000", None, b"{}").await,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        send(addr, Method::POST, &format!("/x/{t}"), None, b"{}").await,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        send(addr, Method::GET, &format!("/n/{t}"), None, b"").await,
        StatusCode::METHOD_NOT_ALLOWED
    );
    tokens.remove(&t);
    assert_eq!(
        send(addr, Method::POST, &format!("/n/{t}"), None, b"{}").await,
        StatusCode::NOT_FOUND
    );
    assert!(rx.try_recv().is_err(), "nothing was forwarded");
}

#[tokio::test]
async fn an_oversize_body_is_413_and_a_refused_one_400() {
    let (addr, tokens, mut rx) = start(SourceAllowList::any(), 16).await;
    let t = tokens.mint("s");
    let big = vec![b'x'; 17];
    assert_eq!(
        send(addr, Method::POST, &format!("/n/{t}"), None, &big).await,
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert_eq!(
        send(addr, Method::POST, &format!("/n/{t}"), None, b"bad").await,
        StatusCode::BAD_REQUEST
    );
    let at_cap = vec![b'x'; 16];
    assert_eq!(
        send(addr, Method::POST, &format!("/n/{t}"), None, &at_cap).await,
        StatusCode::NO_CONTENT
    );
    assert_eq!(rx.recv().await.unwrap().body.len(), 16);
}

#[tokio::test]
async fn an_unlisted_source_is_403_even_with_a_known_token() {
    let (addr, tokens, mut rx) = start(SourceAllowList::only([ip(31)]), 1024).await;
    let t = tokens.mint("s");
    assert_eq!(
        send(addr, Method::POST, &format!("/n/{t}"), None, b"{}").await,
        StatusCode::FORBIDDEN
    );
    // Before the path: an unknown token is 403 too, so tokens cannot be probed.
    assert_eq!(
        send(addr, Method::POST, "/n/0000", None, b"{}").await,
        StatusCode::FORBIDDEN
    );
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn a_listed_source_is_served() {
    let allow = SourceAllowList::only([IpAddr::V4(Ipv4Addr::LOCALHOST)]);
    let (addr, tokens, mut rx) = start(allow, 1024).await;
    let t = tokens.mint("s");
    assert_eq!(
        send(addr, Method::POST, &format!("/n/{t}"), None, b"{}").await,
        StatusCode::NO_CONTENT
    );
    assert!(rx.recv().await.is_some());
}

#[tokio::test]
async fn with_the_consumer_gone_a_notification_is_503() {
    let (addr, tokens, rx) = start(SourceAllowList::any(), 1024).await;
    drop(rx);
    let t = tokens.mint("s");
    assert_eq!(
        send(addr, Method::POST, &format!("/n/{t}"), None, b"{}").await,
        StatusCode::SERVICE_UNAVAILABLE
    );
}
