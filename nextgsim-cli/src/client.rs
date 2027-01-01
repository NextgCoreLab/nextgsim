//! CLI client for connecting to running nextgsim instances
//!
//! The client uses UDP to communicate with running gNB/UE instances.
//! It discovers instances via the process table and sends commands
//! to the instance's command port.
//!
//! # Reference
//!
//! Based on UERANSIM's `src/cli.cpp` implementation.

use std::io::Read;
use std::net::{SocketAddr, TcpStream, UdpSocket};
use std::time::Duration;

use anyhow::{Context, Result};

use crate::protocol::{CliMessage, MessageType};

/// Default command server IP (localhost)
pub const CMD_SERVER_IP: &str = "127.0.0.1";

/// Maximum buffer size for receiving messages
const CMD_BUFFER_SIZE: usize = 8192;

/// Receive timeout in milliseconds
const CMD_RCV_TIMEOUT_MS: u64 = 2500;

/// CLI client for communicating with running instances
pub struct CliClient {
    /// UDP socket for communication
    socket: UdpSocket,
    /// Target address (instance's command port)
    target_addr: SocketAddr,
    /// Node name we're connected to
    node_name: String,
}

impl CliClient {
    /// Creates a new CLI client connected to the specified port
    ///
    /// # Arguments
    ///
    /// * `port` - The command port of the target instance
    /// * `node_name` - The name of the node we're connecting to
    pub fn connect(port: u16, node_name: impl Into<String>) -> Result<Self> {
        let node_name = node_name.into();

        // Bind to any available port on localhost
        let socket =
            UdpSocket::bind(format!("{CMD_SERVER_IP}:0")).context("Failed to bind UDP socket")?;

        // Set receive timeout
        socket
            .set_read_timeout(Some(Duration::from_millis(CMD_RCV_TIMEOUT_MS)))
            .context("Failed to set socket timeout")?;

        let target_addr: SocketAddr = format!("{CMD_SERVER_IP}:{port}")
            .parse()
            .context("Failed to parse target address")?;

        Ok(Self {
            socket,
            target_addr,
            node_name,
        })
    }

    /// Sends a command to the connected instance
    pub fn send_command(&self, command: &str) -> Result<()> {
        let msg = CliMessage::command(&self.node_name, command);
        let data = msg.encode();
        if data.len() > CMD_BUFFER_SIZE {
            anyhow::bail!("The command is too long: {CMD_BUFFER_SIZE} octets are the most");
        }

        self.socket
            .send_to(&data, self.target_addr)
            .context("Failed to send command")?;

        Ok(())
    }

    /// Receives a message from the instance
    ///
    /// Returns `None` if the receive times out or an empty message is received.
    pub fn receive_message(&self) -> Result<Option<CliMessage>> {
        let mut buffer = [0u8; CMD_BUFFER_SIZE];

        match self.socket.recv_from(&mut buffer) {
            Ok((size, _addr)) => {
                if size == 0 {
                    return Ok(None);
                }

                let msg = CliMessage::decode(&buffer[..size])?;
                if msg.msg_type == MessageType::Empty {
                    return Ok(None);
                }

                Ok(Some(msg))
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                // Timeout
                Ok(None)
            }
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => {
                // Timeout (Windows)
                Ok(None)
            }
            Err(e) => Err(e).context("Failed to receive message"),
        }
    }

    /// Sends a command and waits for the response
    ///
    /// This method handles the response loop, collecting all echo messages
    /// and returning when a result or error is received.
    ///
    /// # Returns
    ///
    /// A tuple of (output, `is_error`) where output is the collected response
    /// and `is_error` indicates if the final message was an error.
    pub fn execute_command(&self, command: &str) -> Result<(String, bool)> {
        self.send_command(command)?;

        let mut output = String::new();

        loop {
            match self.receive_message()? {
                Some(msg) => {
                    match msg.msg_type {
                        MessageType::Echo => {
                            if !output.is_empty() {
                                output.push('\n');
                            }
                            output.push_str(&msg.value);
                        }
                        MessageType::Result => {
                            if !output.is_empty() {
                                output.push('\n');
                            }
                            output.push_str(&msg.value);
                            return Ok((output, false));
                        }
                        MessageType::Error => {
                            return Ok((msg.value, true));
                        }
                        MessageType::Stream => return self.fetch_stream(&msg.value),
                        _ => {
                            // Ignore other message types
                        }
                    }
                }
                None => {
                    // Timeout - return what we have
                    if output.is_empty() {
                        anyhow::bail!("No response from instance (timeout)");
                    }
                    return Ok((output, false));
                }
            }
        }
    }

    /// Fetches a reply that is too long for a datagram from the TCP port that `offer`
    /// (`<port> <length> <result|error>`) names. A reply that is not complete is an error.
    fn fetch_stream(&self, offer: &str) -> Result<(String, bool)> {
        let fields: Vec<&str> = offer.split(' ').collect();
        let (port, length, is_error) = match fields[..] {
            [port, length, "result"] => (port, length, false),
            [port, length, "error"] => (port, length, true),
            _ => anyhow::bail!("Malformed offer of a long reply: {offer:?}"),
        };
        let port: u16 = port.parse().context("Malformed port of a long reply")?;
        let length: usize = length.parse().context("Malformed length of a long reply")?;

        let timeout = Duration::from_millis(CMD_RCV_TIMEOUT_MS);
        let addr = SocketAddr::new(self.target_addr.ip(), port);
        let mut stream =
            TcpStream::connect_timeout(&addr, timeout).context("Failed to fetch a long reply")?;
        stream
            .set_read_timeout(Some(timeout))
            .context("Failed to set socket timeout")?;
        let mut reply = Vec::new();
        stream
            .read_to_end(&mut reply)
            .context("Failed to read a long reply")?;
        if reply.len() != length {
            anyhow::bail!(
                "Incomplete reply from instance: {} of {length} bytes",
                reply.len()
            );
        }
        let reply = String::from_utf8(reply).context("Invalid UTF-8 in reply")?;
        Ok((reply, is_error))
    }

    /// Returns the node name this client is connected to
    pub fn node_name(&self) -> &str {
        &self.node_name
    }

    /// Returns the target address
    #[allow(dead_code)]
    pub fn target_addr(&self) -> SocketAddr {
        self.target_addr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_client_creation() {
        // This test just verifies the client can be created
        // Actual communication tests would require a running server
        let result = CliClient::connect(0, "test-node");
        // Port 0 should fail since there's nothing listening
        // But the socket binding should succeed
        assert!(result.is_ok());
    }

    /// The server reads no more, and would not answer.
    #[test]
    fn a_command_that_is_too_long_is_not_sent() {
        let server = UdpSocket::bind("127.0.0.1:0").unwrap();
        let client = CliClient::connect(server.local_addr().unwrap().port(), "node").unwrap();
        let sent = |length| {
            let sent = client.send_command(&"a".repeat(length));
            sent.map_err(|error| error.to_string())
        };
        assert_eq!(sent(8000), Ok(()));
        let error = sent(8192).unwrap_err();
        assert!(error.contains("too long"), "{error}");
    }

    /// The real server's answer to one command, as the real client gives it.
    fn ask(reply: &str, is_error: bool) -> (String, bool) {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let server = runtime
            .block_on(nextgsim_common::cli_server::CliServer::new())
            .unwrap();
        let client = CliClient::connect(server.port(), "node").unwrap();
        let message = reply.to_string();
        runtime.spawn(async move {
            let command = server.receive_command().await.unwrap().unwrap();
            server
                .send_response(nextgsim_common::cli_server::CliResponse {
                    message,
                    is_error,
                    client_addr: command.client_addr,
                })
                .await
                .unwrap();
        });
        client.execute_command("ue-list").unwrap()
    }

    /// nextgsim#904: a reply arrives complete whatever its length. A message has 12
    /// octets around the value, so 8180 octets are the most for one datagram.
    #[test]
    fn a_reply_of_any_length_arrives_complete() {
        for length in [0, 1, 8179, 8180, 8181, 70_000, 5_000_000] {
            let reply: String = ('a'..='z').cycle().take(length).collect();
            for is_error in [false, true] {
                let (got, error) = ask(&reply, is_error);
                assert!(got == reply, "{length}: got {} octets", got.len());
                assert_eq!(error, is_error, "{length}");
            }
        }
        // Characters of several octets, at every offset to the datagram limit.
        for pad in 0..3 {
            let reply = "x".repeat(pad) + &"\u{20ac}\n".repeat(5000);
            assert!(ask(&reply, false).0 == reply, "{pad}");
        }
    }

    /// Answers one command with `offer`, and one TCP connection with `sent`.
    fn ask_stub(offer: impl Fn(u16) -> String, sent: &'static [u8]) -> Result<(String, bool)> {
        use std::io::Write;
        let udp = UdpSocket::bind("127.0.0.1:0").unwrap();
        let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = CliClient::connect(udp.local_addr().unwrap().port(), "node").unwrap();
        let msg = CliMessage {
            msg_type: MessageType::Stream,
            node_name: String::new(),
            value: offer(tcp.local_addr().unwrap().port()),
            client_addr: None,
        };
        std::thread::spawn(move || {
            let (_, addr) = udp.recv_from(&mut [0; 100]).unwrap();
            udp.send_to(&msg.encode(), addr).unwrap();
            if let Ok((mut stream, _)) = tcp.accept() {
                let _ = stream.write_all(sent);
            }
        });
        client.execute_command("status")
    }

    /// A long reply that is cut, too long, not text or badly announced is an error, never
    /// a shorter reply.
    #[test]
    fn an_incomplete_long_reply_is_an_error() {
        assert_eq!(
            ask_stub(|p| format!("{p} 3 result"), b"abc").unwrap(),
            ("abc".to_string(), false)
        );
        assert_eq!(
            ask_stub(|p| format!("{p} 3 error"), b"abc").unwrap(),
            ("abc".to_string(), true)
        );
        for (length, sent) in [("4", &b"abc"[..]), ("2", b"abc"), ("2", b"\xff\xff")] {
            let got = ask_stub(|p| format!("{p} {length} result"), sent);
            assert!(got.is_err(), "{length} {sent:?}: {got:?}");
        }
        for offer in ["", "1", "1 2", "x 3 result", "1 x result", "1 3 other"] {
            let got = ask_stub(|_| offer.to_string(), b"abc");
            assert!(got.is_err(), "{offer:?}: {got:?}");
        }
    }
}
