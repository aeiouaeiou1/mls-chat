use mls_chat::protocol::{ClientToServer, ServerToClient};
// `HashMap` — like `map[K]V` in Go, `HashMap<K,V>` in Java, or
// `std::unordered_map<K,V>` in C++. A hash table with O(1) average lookup.
use std::collections::HashMap;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;

// `type` creates a type alias — like `typedef` in C or `type X = Y` in Go.
// This doesn't create a new type — it's just a shorter name for a long type.
//
// `ClientSenders` is a thread-safe map from client ID to a channel sender.
// Breaking it down from the inside out:
//   - `UnboundedSender<ServerToClient>` — the sending half of an async channel
//   - `HashMap<String, ...>` — maps client IDs to their senders
//   - `Mutex<...>` — only one task can access the map at a time
//   - `Arc<...>` — shared ownership across multiple async tasks (ref-counted)
//
// This is the standard Rust pattern for shared state in async code.
// In Go you'd use a `sync.Mutex` protecting a `map[string]chan<- ServerToClient`.
// In Java you'd use a `ConcurrentHashMap` or `synchronized` block.
type ClientSenders = Arc<Mutex<HashMap<String, tokio::sync::mpsc::UnboundedSender<ServerToClient>>>>;

// Same pattern for storing key packages — a shared, mutex-protected map.
type KeyPackageStore = Arc<Mutex<HashMap<String, Vec<u8>>>>;

// Receive a length-prefixed JSON message from a TCP stream.
// Same framing protocol as the client: 4-byte big-endian length, then JSON payload.
async fn recv_msg(stream: &mut tokio::net::tcp::OwnedReadHalf) -> anyhow::Result<ClientToServer> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).await?;
    let len = u32::from_be_bytes(len_buf) as usize;
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).await?;
    Ok(serde_json::from_slice(&buf)?)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // `TcpListener::bind(...)` — like `net.Listen("tcp", addr)` in Go or
    // `ServerSocket(port)` in Java. Creates a TCP server socket.
    let listener = TcpListener::bind("127.0.0.1:9009").await?;
    println!("Server listening on 127.0.0.1:9009");

    // Create the shared state that all client handlers will access.
    // `HashMap::new()` — creates an empty map (like `make(map[...])` in Go).
    let clients: ClientSenders = Arc::new(Mutex::new(HashMap::new()));
    let key_packages: KeyPackageStore = Arc::new(Mutex::new(HashMap::new()));

    // Accept loop — runs forever, handling one new connection per iteration.
    // Like `for { conn, err := listener.Accept(); ... }` in Go.
    loop {
        // `.accept().await?` — waits for a new TCP connection. Returns the
        // socket and the remote address. The `?` propagates any I/O error.
        let (socket, addr) = listener.accept().await?;
        println!("New connection from {addr}");

        // `.clone()` on `Arc` is cheap — just increments the reference count.
        // Each spawned task gets its own `Arc` handle pointing to the same
        // underlying `Mutex<HashMap<...>>`. When the task finishes and its
        // `Arc` is dropped, the ref count decrements. When it reaches 0,
        // the data is freed (like `shared_ptr` in C++).
        let clients = clients.clone();
        let key_packages = key_packages.clone();

        // `tokio::spawn(async move { ... })` — spawns a new async task for
        // this client. Like `go func() { ... }()` in Go. Each client gets
        // its own concurrent handler.
        //
        // `move` — the closure takes ownership of `socket`, `clients`, and
        // `key_packages`. Without `move`, these would be borrowed, but the
        // spawned task might outlive the current loop iteration (it almost
        // certainly will), so the compiler requires ownership transfer.
        tokio::spawn(async move {
            // `if let Err(e) = ...` — only runs the body if the result is an error.
            // Equivalent to `if err != nil { ... }` in Go.
            if let Err(e) = handle_client(socket, clients, key_packages).await {
                eprintln!("Client error: {e}");
            }
        });
    }
}

// Handles one client's entire session. Takes ownership of the socket and
// shared references to the global state.
//
// Note: `socket: TcpStream` — no `&`, so this function takes OWNERSHIP of
// the socket. The caller (the spawned task) gives up the socket and can't
// use it afterward. This is appropriate because the client handler owns
// the connection for its entire lifetime.
async fn handle_client(
    socket: TcpStream,
    clients: ClientSenders,
    key_packages: KeyPackageStore,
) -> anyhow::Result<()> {
    // Split the socket into independent read/write halves so we can read
    // and write concurrently (from different tasks) without a mutex on the socket.
    let (mut reader, mut writer) = socket.into_split();

    // Create a channel for this client. The reader loop will put messages into
    // `tx`, and the writer task will pull from `rx` and send over TCP.
    // This decouples "deciding what to send" from "actually writing bytes".
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ServerToClient>();

    // `Option<String>` — starts as `None`, set to `Some(id)` once the client
    // registers. Tracks which client this connection belongs to.
    let mut client_id: Option<String> = None;

    // Writer task: forwards messages from the channel to the TCP socket.
    // This runs concurrently with the reader loop below — like having two
    // goroutines: one reading, one writing.
    let write_handle = tokio::spawn(async move {
        // `while let Some(msg) = rx.recv().await` — keeps looping as long as
        // the channel produces messages. When all `tx` senders are dropped,
        // `recv()` returns `None` and the loop exits.
        // This is like `for msg := range ch { ... }` in Go.
        while let Some(msg) = rx.recv().await {
            // `.unwrap()` — like `.expect()` but with a generic panic message.
            // Panics if serialization fails. In production code you'd handle
            // this more gracefully, but for a simple server this is fine.
            let data = serde_json::to_vec(&msg).unwrap();
            let len = (data.len() as u32).to_be_bytes();

            // `.is_err()` — checks if the Result is an Err variant without
            // unwrapping. Like `if err != nil` in Go but without extracting
            // the error value. If the write fails, we break out of the loop
            // (the TCP connection is dead).
            if writer.write_all(&len).await.is_err() {
                break;
            }
            if writer.write_all(&data).await.is_err() {
                break;
            }
        }
    });

    // Reader loop: process incoming messages from this client.
    loop {
        let msg = match recv_msg(&mut reader).await {
            Ok(m) => m,
            // `Err(_)` — the `_` discards the error value. We don't care what
            // the error was — any read failure means the client disconnected.
            Err(_) => break,
        };

        // Big `match` on the protocol message enum — handles every possible
        // message type the client can send. The compiler guarantees every
        // variant of `ClientToServer` is covered (exhaustive matching).
        match msg {
            // `client_id: id` — this is pattern matching with field renaming.
            // The enum field is named `client_id`, but we bind it to a local
            // variable called `id` to avoid shadowing the outer `client_id`.
            // In Go, this would be `id := msg.ClientId`.
            ClientToServer::Register { client_id: id } => {
                println!("Client registered: {id}");

                // `client_id = Some(id.clone())` — stores the client's ID.
                // We `.clone()` because we also need `id` on the next line.
                // Remember: in Rust, using a value without `&` or `.clone()`
                // moves it, making the original variable unusable.
                client_id = Some(id.clone());

                // `.lock().await` — acquire the mutex. `.insert(k, v)` adds
                // to the map, like `m[k] = v` in Go or `map.put(k, v)` in Java.
                // `tx.clone()` — channels can have multiple senders. Cloning
                // `tx` creates another sender handle to the same channel.
                clients.lock().await.insert(id, tx.clone());

                // `let _ = tx.send(...)` — send an `Ok` response back to
                // the client via the channel. The writer task will pick it up
                // and write it to TCP. `let _ =` discards the Result.
                let _ = tx.send(ServerToClient::Ok);
            }
            ClientToServer::RegisterKeyPackage {
                client_id: id,
                key_package_bytes,
            } => {
                println!("KeyPackage registered for: {id}");
                // Store the key package bytes in the shared map.
                key_packages.lock().await.insert(id, key_package_bytes);
                let _ = tx.send(ServerToClient::Ok);
            }
            ClientToServer::FetchKeyPackage { client_id: id } => {
                // `let store = ...lock().await` — the lock is held for as long
                // as `store` is in scope. It's automatically released when
                // `store` is dropped at the end of this match arm's block.
                // This is RAII — same as C++ lock guards, but Rust enforces it.
                let store = key_packages.lock().await;

                // `.get(&id)` — look up by key. Returns `Option<&Vec<u8>>`:
                //   - `Some(&value)` if the key exists (gives a reference to the value)
                //   - `None` if the key doesn't exist
                // In Go this would be `kp, ok := store[id]`.
                if let Some(kp) = store.get(&id) {
                    let _ = tx.send(ServerToClient::KeyPackageResponse {
                        // `.clone()` — deep-copy the bytes. We need to because
                        // `kp` is a `&Vec<u8>` (borrowed from the map), but
                        // the message needs to own its data.
                        key_package_bytes: kp.clone(),
                    });
                } else {
                    let _ = tx.send(ServerToClient::Error {
                        // `format!` — like `fmt.Sprintf` in Go or `String.format`
                        // in Java. Creates a formatted owned `String`.
                        message: format!("No KeyPackage for {id}"),
                    });
                }
            }
            ClientToServer::SendMlsMessage {
                recipient_id,
                mls_message_bytes,
            } => {
                // `.clone().unwrap_or_else(|| "unknown".into())` — chain of operations:
                //   1. `.clone()` — copy the `Option<String>` (because we don't
                //      want to move it out, we still need it for future messages)
                //   2. `.unwrap_or_else(|| ...)` — if `Some`, unwrap the value.
                //      If `None`, call the closure to produce a default.
                //      Like `if x != nil { return *x } else { return "unknown" }` in Go.
                //   3. `"unknown".into()` — converts the `&str` literal into
                //      an owned `String`. `.into()` calls the `From` trait conversion.
                let sender = client_id.clone().unwrap_or_else(|| "unknown".into());

                let cls = clients.lock().await;

                // Look up the recipient's channel sender in the clients map.
                if let Some(recipient_tx) = cls.get(&recipient_id) {
                    // Send the MLS message to the specific recipient via their channel.
                    // `mls_message_bytes` is moved here (no `.clone()` needed because
                    // we won't use it again in this arm).
                    let _ = recipient_tx.send(ServerToClient::MlsMessage {
                        sender_id: sender,
                        mls_message_bytes,
                    });
                    let _ = tx.send(ServerToClient::Ok);
                } else {
                    let _ = tx.send(ServerToClient::Error {
                        message: format!("Recipient {recipient_id} not connected"),
                    });
                }
            }
            ClientToServer::Broadcast {
                sender_id,
                mls_message_bytes,
            } => {
                let cls = clients.lock().await;

                // `.iter()` — iterates over `(key, value)` pairs.
                // Like `for id, tx := range clients { ... }` in Go.
                // Returns `(&String, &UnboundedSender)` — borrowed references.
                for (id, other_tx) in cls.iter() {
                    // `*id` — dereferences `&String` to `String` for comparison.
                    // `!=` compares by value (string content), not by pointer.
                    // In Java you'd need `.equals()`, but Rust's `==`/`!=`
                    // operators call the `PartialEq` trait (value comparison).
                    if *id != sender_id {
                        // `.clone()` on both — each recipient gets its own copy
                        // of the sender_id and message bytes. We need copies because
                        // we're sending to multiple recipients in a loop, and each
                        // `.send()` takes ownership of the data it's given.
                        let _ = other_tx.send(ServerToClient::MlsMessage {
                            sender_id: sender_id.clone(),
                            mls_message_bytes: mls_message_bytes.clone(),
                        });
                    }
                }
                let _ = tx.send(ServerToClient::Ok);
            }
        }
    }

    // Cleanup — runs when the reader loop breaks (client disconnected).
    //
    // `if let Some(id) = &client_id` — if the client had registered (client_id
    // is `Some`), remove them from the shared clients map.
    // `&client_id` — borrows the Option. We use `&` because we just want to
    // peek inside, not consume it.
    if let Some(id) = &client_id {
        println!("Client disconnected: {id}");
        // `.remove(id)` — removes the entry from the HashMap. Like `delete(m, k)` in Go.
        clients.lock().await.remove(id);
    }

    // `.abort()` — cancels the writer task. Like calling `cancel()` on a
    // Go context, but more forceful — it immediately stops the task.
    // This is safe here because the client is disconnected, so there's
    // nothing more to write.
    write_handle.abort();

    Ok(())
}
