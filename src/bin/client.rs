// `use` is like `import` in Java/Go or `#include` + `using` in C++.
// The `::` is Rust's namespace separator (like `.` in Java/Go or `::` in C++).
use clap::Parser;
use mls_chat::protocol::{ClientToServer, ServerToClient};
use openmls::framing::{MlsMessageBodyIn, MlsMessageIn, ProcessedMessageContent};
use openmls::group::{MlsGroup, MlsGroupCreateConfig, MlsGroupJoinConfig};
// `as TlsSerialize` is like a type alias for the import — renames to avoid
// colliding with other traits named `Serialize`/`Deserialize` already in scope.
use openmls::prelude::tls_codec::{Deserialize as TlsDeserialize, Serialize as TlsSerialize};
// Glob import — like `import static foo.*` in Java. Pulls all public names
// from `openmls::prelude` into this file's scope.
use openmls::prelude::*;
use openmls_basic_credential::SignatureKeyPair;
use openmls_rust_crypto::OpenMlsRustCrypto;
// Traits in Rust are like interfaces in Java/Go. You must `use` a trait to
// call its methods, even if the concrete type already implements it.
use openmls_traits::OpenMlsProvider;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, Mutex};

// `const` is a compile-time constant (like `constexpr` in C++ or `const` in Go).
// `Ciphersuite` is an enum — but Rust enums are "tagged unions" / "sum types",
// way more powerful than Java/C++ enums. Each variant can hold data.
// This particular one is just a simple variant (no data), picking the crypto suite.
const CIPHERSUITE: Ciphersuite =
    Ciphersuite::MLS_128_DHKEMX25519_AES128GCM_SHA256_Ed25519;

// `#[derive(Parser)]` is an attribute macro — similar to Java annotations like
// `@Data` from Lombok. At compile time, the `Parser` derive macro generates
// code that implements command-line argument parsing for this struct.
#[derive(Parser)]
struct Args {
    // `#[arg(long)]` means this becomes `--name <value>` on the command line.
    // `String` in Rust is a heap-allocated, owned, growable UTF-8 string —
    // similar to `std::string` in C++ or `String` in Java. (Not a reference.)
    #[arg(long)]
    name: String,
}

// A plain struct — like a class with only public fields (no methods yet) in
// C++/Java, or a struct in Go. No inheritance in Rust; composition + traits instead.
struct ClientState {
    provider: OpenMlsRustCrypto,
    signer: SignatureKeyPair,
    credential_with_key: CredentialWithKey,
    // `Option<T>` is Rust's way of saying "might be null". Like `Optional<T>`
    // in Java, or a pointer that can be `nil` in Go. It's an enum with two
    // variants: `Some(value)` or `None`. The compiler forces you to handle
    // the `None` case — no null pointer exceptions.
    group: Option<MlsGroup>,
    name: String,
}

// `async fn` — same concept as in other languages. Under the hood, Rust turns
// this into a state machine (like a coroutine). You need a runtime (tokio) to
// actually execute it — Rust has no built-in runtime like Go's goroutine scheduler.
//
// Parameters explained:
//   `writer: &Arc<Mutex<...>>` —
//     - `Arc` = "Atomic Reference Count" — like `std::shared_ptr` in C++.
//       Lets multiple owners share the same heap-allocated data. Thread-safe.
//     - `Mutex` = mutual exclusion lock, like `sync.Mutex` in Go or
//       `synchronized` in Java. You must `.lock()` before accessing the inner value.
//     - `&` = a borrowed reference (read-only by default). Like a `const&` in C++
//       or passing a pointer in Go. The caller still owns the `Arc`; we just
//       borrow it temporarily. Rust's borrow checker enforces at compile time
//       that this reference won't outlive the data it points to.
//
//   `msg: &ClientToServer` — a borrowed reference to the message. We only
//     need to read it, not take ownership, so `&` (borrow) suffices.
//
// Return type: `anyhow::Result<()>` —
//   `Result<T, E>` is Rust's error handling. Like returning `(T, error)` in Go,
//   but enforced by the type system — you can't ignore errors. `anyhow::Result`
//   is shorthand where the error type is `anyhow::Error` (a boxed, dynamic error
//   type — similar to `error` interface in Go). `()` is the "unit" type, like
//   `void` in C++/Java.
async fn send_to_server(
    writer: &Arc<Mutex<tokio::net::tcp::OwnedWriteHalf>>,
    msg: &ClientToServer,
) -> anyhow::Result<()> {
    // `serde_json::to_vec` serializes to JSON bytes. Returns `Result<Vec<u8>>`.
    // The `?` operator is Rust's error propagation — like `if err != nil { return err }`
    // in Go, but as a single character. If the Result is Err, return early with
    // that error. If Ok, unwrap the value and continue.
    let data = serde_json::to_vec(msg)?;

    // `as u32` is a type cast — like `(uint32_t)` in C or `(int)` in Java.
    // `.to_be_bytes()` converts to big-endian byte array — returns `[u8; 4]`,
    // a fixed-size array (like `[4]byte` in Go or `std::array<uint8_t, 4>` in C++).
    let len = (data.len() as u32).to_be_bytes();

    // `.lock().await` — acquire the mutex asynchronously. In sync code you'd
    // just call `.lock()`, but since this is async, we `.await` it.
    // `let mut w` — the `mut` keyword means this variable binding is mutable.
    // In Rust, variables are immutable by default (opposite of most languages).
    let mut w = writer.lock().await;

    // `&len` — pass a reference (borrow) to the array. The `&` here is the
    // same as `&` in C++ — "address of" / "reference to" — but Rust's compiler
    // guarantees safety (no dangling references, no data races).
    w.write_all(&len).await?;
    w.write_all(&data).await?;

    // `Ok(())` — return success with the unit value. Every function with a
    // `Result` return type must explicitly return `Ok(value)` or `Err(error)`.
    // There's no implicit "fall off the end returns success" — you must be explicit.
    Ok(())
}

async fn recv_from_server(
    // `&mut` is a mutable borrow — like a non-const reference in C++ or a
    // pointer in Go. Only ONE mutable borrow can exist at a time (enforced at
    // compile time). This prevents data races without needing a mutex for
    // single-threaded access.
    reader: &mut tokio::net::tcp::OwnedReadHalf,
) -> anyhow::Result<ServerToClient> {
    // `[0u8; 4]` — array literal: 4 bytes, all initialized to 0.
    // `u8` is `uint8_t` in C++ / `byte` in Go/Java.
    let mut len_buf = [0u8; 4];

    // `read_exact` fills the entire buffer or returns an error. The `&mut`
    // lets the function write into our buffer.
    reader.read_exact(&mut len_buf).await?;
    let len = u32::from_be_bytes(len_buf) as usize;

    // `vec![0u8; len]` — creates a heap-allocated `Vec<u8>` (like `std::vector<uint8_t>`
    // in C++ or `make([]byte, len)` in Go). `vec!` is a macro (macros end with `!`).
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await?;

    // `serde_json::from_slice(&buf)?` — deserialize JSON bytes into `ServerToClient`.
    // The `?` propagates any error. The `Ok(...)` wraps the success value.
    // Rust infers the target type `ServerToClient` from the function's return type.
    Ok(serde_json::from_slice(&buf)?)
}

// `#[tokio::main]` — this attribute macro transforms `main` into a regular
// `fn main()` that creates a tokio async runtime and blocks on this async fn.
// Similar to how Go has a built-in goroutine runtime, but here it's opt-in
// via this macro. Without this, Rust has no async runtime by default.
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // `Args::parse()` — calls the derived CLI parser. Like `flag.Parse()` in Go
    // but type-safe and auto-generates `--help`.
    let args = Args::parse();

    // `.clone()` — makes a deep copy. In Rust, assignment normally MOVES the value
    // (transfers ownership). If you want to keep the original AND give a copy to
    // someone else, you must explicitly `.clone()`. This is unlike C++ (which
    // copies by default) and unlike Java/Go (where reference types share the
    // same underlying data). Rust makes the cost of copying visible and intentional.
    let name = args.name.clone();

    // Initialize MLS state
    // `::default()` is like a zero-value constructor — similar to `T{}` in Go
    // or a default constructor in C++. It comes from the `Default` trait.
    let provider = OpenMlsRustCrypto::default();

    // `.as_bytes()` gives `&[u8]` — a "slice" (borrowed view into a byte array).
    // `.to_vec()` copies those bytes into an owned `Vec<u8>`.
    // A slice `&[u8]` is like Go's `[]byte` — a fat pointer with (ptr, length).
    let credential = BasicCredential::new(name.as_bytes().to_vec());

    // `.expect("msg")` unwraps a `Result` — if it's `Ok(value)`, returns the value.
    // If it's `Err`, panics (crashes) with the given message. Like calling
    // `log.Fatal(err)` in Go. Use `.expect()` when failure is truly unrecoverable,
    // or `?` when you want to propagate the error up the call stack.
    let signer =
        SignatureKeyPair::new(CIPHERSUITE.signature_algorithm()).expect("Failed to create signer");

    // `.store(...)` — saves the key pair to the provider's storage.
    // This consumes nothing — `signer` is borrowed internally. The method
    // returns `Result`, and `.expect()` crashes if it fails.
    signer
        .store(provider.storage())
        .expect("Failed to store signer");

    // Struct literal initialization — like Go's `Foo{field: value}`.
    // `.into()` converts between types — Rust's `From`/`Into` traits are like
    // implicit conversion operators in C++, but explicit. `credential.into()`
    // converts `BasicCredential` into the more general `Credential` type.
    // `.to_public_vec().into()` — extracts the public key as `Vec<u8>`, then
    // converts it into whatever type `signature_key` expects.
    let credential_with_key = CredentialWithKey {
        credential: credential.into(),
        signature_key: signer.to_public_vec().into(),
    };

    // `Arc::new(Mutex::new(...))` — this is THE pattern for shared mutable state
    // across async tasks (or threads). Think of it as:
    //   - Go equivalent: a struct behind a `sync.Mutex`, shared via pointers
    //   - C++ equivalent: `std::shared_ptr<std::mutex>` wrapping your data
    //   - Java equivalent: a `synchronized` object with `AtomicReference`
    //
    // Rust's ownership system won't let two tasks both hold `&mut ClientState`,
    // so you MUST wrap it in `Arc` (shared ownership) + `Mutex` (exclusive access).
    let state = Arc::new(Mutex::new(ClientState {
        provider,       // shorthand: field name matches variable name (like Go)
        signer,
        credential_with_key,
        group: None,    // `None` is like `nil` or `null` — the `Option` is empty
        name: name.clone(),
    }));

    // Connect to server
    let socket = TcpStream::connect("127.0.0.1:9009").await?;
    println!("Connected to server");

    // `.into_split()` splits the TCP connection into separate read/write halves.
    // This lets us read and write concurrently without locking the whole socket.
    // Destructuring assignment — like `r, w := ...` in Go.
    let (mut reader, writer) = socket.into_split();
    let writer = Arc::new(Mutex::new(writer));

    // `mpsc::unbounded_channel()` — creates an async multi-producer, single-consumer
    // channel. Like Go's `make(chan ServerToClient)` but unbounded (no capacity limit).
    // Returns a (sender, receiver) pair. The sender can be cloned and shared;
    // the receiver is single-owner.
    // The `::<ServerToClient>` is a "turbofish" — it's how you specify generic
    // type parameters on function calls. Like `new ArrayList<String>()` in Java.
    let (resp_tx, mut resp_rx) = mpsc::unbounded_channel::<ServerToClient>();

    // Register with server.
    // `ClientToServer::Register { ... }` — this is constructing an enum variant
    // with named fields. Rust enums can hold data — they're tagged unions / sum types.
    // Think of it like a Go interface where each variant is a different concrete type,
    // but it's all one type with exhaustive pattern matching enforced by the compiler.
    send_to_server(
        &writer,
        &ClientToServer::Register {
            client_id: name.clone(),
        },
    )
    .await?;
    let resp = recv_from_server(&mut reader).await?;

    // `println!` is a macro (note the `!`). `{name}` inside the string is
    // inline variable interpolation (like f-strings in Python). `{resp:?}` uses
    // the `Debug` trait formatter — like `%v` in Go's `fmt.Printf` or
    // `toString()` in Java but for debug output.
    println!("Registered as '{name}': {resp:?}");

    // Generate and register KeyPackage
    // The bare `{ ... }` block creates a new scope. When the block ends, any
    // variables created inside are dropped (destructors run, locks released).
    // Here, `st` (which holds the mutex lock) is automatically released when
    // this block ends — like `defer mu.Unlock()` in Go, but handled by Rust's
    // RAII / Drop system (same concept as C++ destructors).
    {
        let st = state.lock().await;

        // Builder pattern — common in Rust (and Java). Chain method calls to
        // configure, then `.build()` to construct the final object.
        let key_package = KeyPackage::builder()
            .build(
                CIPHERSUITE,
                &st.provider,
                &st.signer,
                st.credential_with_key.clone(),
            )
            .expect("Failed to build KeyPackage");

        let kp_serialized = key_package
            .key_package()
            .tls_serialize_detached()
            .expect("Failed to serialize KeyPackage");

        send_to_server(
            &writer,
            &ClientToServer::RegisterKeyPackage {
                client_id: name.clone(),
                key_package_bytes: kp_serialized,
            },
        )
        .await?;
    } // <-- `st` (the mutex guard) is dropped here, releasing the lock
    let resp = recv_from_server(&mut reader).await?;
    println!("KeyPackage registered: {resp:?}");

    println!("\nCommands:");
    println!("  /create              - Create a new MLS group");
    println!("  /add <name>          - Add a member to the group");
    println!("  /msg <text>          - Send an encrypted message");
    println!("  /quit                - Quit");
    println!();

    // Spawn receiver task
    // `.clone()` on an `Arc` is cheap — it just increments the reference count
    // (like copying a `shared_ptr` in C++). Both `state` and `state_rx` now
    // point to the same `Mutex<ClientState>` on the heap.
    let state_rx = state.clone();

    // `tokio::spawn(async move { ... })` — spawns a new async task (like `go func() {...}`
    // in Go, or `std::thread::spawn` in C++ but lighter — it's a green thread).
    //
    // `move` before the closure means the closure TAKES OWNERSHIP of any captured
    // variables (`reader`, `state_rx`, `resp_tx`). Without `move`, the closure
    // would try to borrow them, but the borrow might not live long enough
    // (the spawned task could outlive the current function). This is a compile-time
    // safety check — Go doesn't have this and can cause subtle goroutine bugs.
    tokio::spawn(async move {
        loop {
            // `match` is Rust's pattern matching — like a `switch` on steroids.
            // It works with enums, tuples, structs, etc. The compiler enforces
            // that ALL variants are handled (exhaustiveness checking).
            //
            // Here we match on `Result<ServerToClient, Error>`:
            //   - `Ok(ServerToClient::MlsMessage { sender_id, mls_message_bytes })` —
            //     destructures the enum variant, binding its fields to local variables.
            //     Like a type assertion + destructure in one step.
            //   - `Ok(other)` — catches any other `Ok` variant; `other` binds the value.
            //   - `Err(e)` — catches the error case.
            match recv_from_server(&mut reader).await {
                Ok(ServerToClient::MlsMessage {
                    sender_id,
                    mls_message_bytes,
                }) => {
                    let mut st = state_rx.lock().await;
                    handle_incoming_mls(&mut st, &sender_id, &mls_message_bytes);
                }
                Ok(other) => {
                    // Forward non-MLS responses to the command loop.
                    // `let _ = ...` — the `_` discards the Result. We don't care
                    // if the channel send fails (means receiver was dropped).
                    let _ = resp_tx.send(other);
                }
                Err(e) => {
                    // `eprintln!` prints to stderr (like `fmt.Fprintln(os.Stderr, ...)`
                    // in Go, or `std::cerr` in C++).
                    eprintln!("Connection lost: {e}");
                    break;
                }
            }
        }
    });

    // Stdin command loop
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();

    // `while let` — a loop that keeps going as long as the pattern matches.
    // `Ok(Some(line))` destructures a `Result<Option<String>>`:
    //   - `Ok(Some(line))` — got a line successfully
    //   - `Ok(None)` — EOF (would not match, loop exits)
    //   - `Err(_)` — I/O error (would not match, loop exits)
    // This is like `for scanner.Scan()` in Go but with explicit error handling.
    while let Ok(Some(line)) = lines.next_line().await {
        // `.trim()` returns a `&str` (borrowed string slice — like Go's `string`
        // or `std::string_view` in C++17). `.to_string()` copies it into an
        // owned `String` (heap-allocated, like `std::string` in C++).
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }

        if line == "/quit" {
            break;
        } else if line == "/create" {
            let mut st = state.lock().await;
            create_group(&mut st);
        } else if line.starts_with("/add ") {
            // `line[5..]` — byte-index slicing. Like `line[5:]` in Go.
            // This gives a `&str` (borrowed view into the original string).
            // Safe only because we know character 5 is on an ASCII boundary.
            let peer = line[5..].trim().to_string();
            add_member(&state, &peer, &writer, &mut resp_rx).await;
        } else if line.starts_with("/msg ") {
            let text = line[5..].trim().to_string();
            let mut st = state.lock().await;
            send_message(&mut st, &text, &writer).await;
        } else {
            println!("Unknown command. Use /create, /add <name>, /msg <text>, or /quit");
        }
    }

    Ok(())
}

// `fn` without `async` — a synchronous function. `st: &mut ClientState` takes
// a mutable borrow of ClientState. This is like receiving `*ClientState` in Go
// (a pointer you can modify through), or `ClientState&` in C++.
// No return type specified → returns `()` (void).
fn create_group(st: &mut ClientState) {
    let config = MlsGroupCreateConfig::builder()
        .ciphersuite(CIPHERSUITE)
        .use_ratchet_tree_extension(true)
        .build();

    // `MlsGroup::new(...)` — `::` calls an associated function (like a static
    // method in Java/C++). Contrast with `.method()` which is an instance method.
    let group = MlsGroup::new(&st.provider, &st.signer, &config, st.credential_with_key.clone())
        .expect("Failed to create group");

    // `hex::encode(...)` — converts bytes to hex string.
    // `.group_id().as_slice()` — `.as_slice()` converts to `&[u8]` (a byte slice).
    println!(
        "Group created (id: {})",
        hex::encode(group.group_id().as_slice())
    );

    // `st.group = Some(group)` — moves `group` into the `Option`, making it `Some`.
    // After this line, the local `group` variable is no longer usable — ownership
    // has been transferred (moved) into `st.group`. This is unique to Rust;
    // C++/Java/Go would let you keep using the variable.
    st.group = Some(group);
}

async fn add_member(
    state: &Arc<Mutex<ClientState>>,
    // `&str` is a borrowed string slice — the most common way to pass strings
    // you only need to read. Like `const std::string&` in C++ or just `string`
    // in Go (Go strings are already immutable references). It's a "fat pointer":
    // (pointer to data, length) — no heap allocation, no ownership.
    peer: &str,
    writer: &Arc<Mutex<tokio::net::tcp::OwnedWriteHalf>>,
    resp_rx: &mut mpsc::UnboundedReceiver<ServerToClient>,
) {
    // Fetch peer's KeyPackage from server
    send_to_server(
        writer,
        &ClientToServer::FetchKeyPackage {
            // `.to_string()` converts `&str` (borrowed) to `String` (owned).
            // The enum variant needs to OWN the string, so we must allocate a copy.
            client_id: peer.to_string(),
        },
    )
    .await
    .expect("Failed to send fetch request");

    // Wait for response
    // `match` on an `Option` — `Some(r)` extracts the value, `None` means
    // the channel is closed (all senders dropped).
    let resp = match resp_rx.recv().await {
        Some(r) => r,
        None => {
            eprintln!("Channel closed");
            return; // early return — like `return` in Go, but void functions
                    // don't need an explicit return value.
        }
    };

    // Pattern matching the response enum to extract the key package bytes.
    // Each arm `=>` handles one variant. The compiler ensures all variants
    // are covered (the `other` arm is a catch-all).
    let kp_bytes = match resp {
        ServerToClient::KeyPackageResponse { key_package_bytes } => key_package_bytes,
        ServerToClient::Error { message } => {
            eprintln!("Server error: {message}");
            return;
        }
        other => {
            eprintln!("Unexpected response: {other:?}");
            return;
        }
    };

    let mut st = state.lock().await;

    let key_package_in = KeyPackageIn::tls_deserialize_exact(&kp_bytes)
        .expect("Failed to deserialize KeyPackage");

    let key_package = key_package_in
        .validate(st.provider.crypto(), ProtocolVersion::Mls10)
        .expect("Failed to validate KeyPackage");

    // IMPORTANT RUST CONCEPT: Struct destructuring to work around the borrow checker.
    //
    // Why can't we just write `st.group.add_members(&st.provider, &st.signer, ...)`?
    // Because `st.group` borrows `st` mutably (`&mut`), and `&st.provider`
    // borrows `st` immutably (`&`). Rust forbids having both `&mut` and `&`
    // to the same value simultaneously (this prevents data races at compile time).
    //
    // The workaround: destructure the struct into individual field references.
    // `ref` means "borrow this field" (gives `&`), `ref mut` means "borrow mutably"
    // (gives `&mut`). Since each field is a separate memory location, Rust can
    // verify they don't overlap and allows it.
    //
    // `..` means "ignore the remaining fields" (like `_` in Go switch cases).
    //
    // In C++ this isn't needed because C++ doesn't track borrows.
    // In Go this isn't needed because Go uses garbage collection + no borrow rules.
    let ClientState {
        ref provider,
        ref signer,
        ref mut group,
        ref name,
        ..
    } = *st; // `*st` dereferences the MutexGuard to access the ClientState inside

    // `match` on `&mut Option<MlsGroup>` — `Some(g)` gives us `&mut MlsGroup`.
    let group = match group {
        Some(g) => g,
        None => {
            eprintln!("No group. Use /create first.");
            return;
        }
    };

    // Add member — returns a tuple `(MlsMessageOut, MlsMessageOut, Option<GroupInfo>)`.
    // Destructuring the tuple is like Go's `a, b, c := f()`.
    // `_group_info` — prefixing with `_` tells the compiler "I know this is
    // unused, don't warn me." (Like `_ = groupInfo` in Go.)
    let (commit_msg, welcome_msg, _group_info) = group
        .add_members(provider, signer, &[key_package])
        .expect("Failed to add member");

    group
        .merge_pending_commit(provider)
        .expect("Failed to merge pending commit");

    println!("Added {peer} to group. Sending Welcome...");

    // Send commit to existing members (broadcast)
    let commit_bytes = commit_msg
        .tls_serialize_detached()
        .expect("Failed to serialize commit");
    send_to_server(
        writer,
        &ClientToServer::Broadcast {
            sender_id: name.clone(),
            mls_message_bytes: commit_bytes,
        },
    )
    .await
    .expect("Failed to broadcast commit");

    // Send Welcome directly to new member
    let welcome_bytes = welcome_msg
        .tls_serialize_detached()
        .expect("Failed to serialize welcome");
    send_to_server(
        writer,
        &ClientToServer::SendMlsMessage {
            recipient_id: peer.to_string(),
            mls_message_bytes: welcome_bytes,
        },
    )
    .await
    .expect("Failed to send welcome");

    println!("Welcome sent to {peer}");
}

fn handle_incoming_mls(st: &mut ClientState, sender_id: &str, mls_bytes: &[u8]) {
    // `&[u8]` is a byte slice — a borrowed view into a contiguous block of bytes.
    // Like `[]byte` in Go or `std::span<const uint8_t>` in C++20.
    // It's a fat pointer: (data pointer, length). No ownership, no allocation.
    let mls_msg_in: MlsMessageIn =
        match MlsMessageIn::tls_deserialize_exact(mls_bytes) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[mls] Failed to parse message: {e}");
                return;
            }
        };

    // `if let` — a shorthand for `match` when you only care about one variant.
    // Like `if value, ok := x.(WelcomeType); ok { ... }` (type assertion) in Go.
    // If the pattern matches, the body runs. If not, execution continues below.
    //
    // `.extract()` consumes `mls_msg_in` (moves ownership into the method).
    // After this call, `mls_msg_in` is no longer usable — that's why we have
    // to re-parse from `mls_bytes` below if it wasn't a Welcome.
    if let MlsMessageBodyIn::Welcome(welcome) = mls_msg_in.extract() {
        println!("[mls] Received Welcome from {sender_id}, joining group...");
        let join_config = MlsGroupJoinConfig::builder()
            .use_ratchet_tree_extension(true)
            .build();

        // Nested `match` — Rust makes it natural to handle deeply nested
        // Result/Option chains. Each level of nesting handles one possible
        // failure point.
        match StagedWelcome::new_from_welcome(&st.provider, &join_config, welcome, None) {
            Ok(staged) => match staged.into_group(&st.provider) {
                Ok(group) => {
                    println!("[mls] Joined group successfully!");
                    st.group = Some(group);
                }
                Err(e) => eprintln!("[mls] Failed to join group: {e}"),
            },
            Err(e) => eprintln!("[mls] Failed to process Welcome: {e}"),
        }
        return;
    }

    // Re-parse because `.extract()` above consumed the original message
    // (ownership was moved). This is a tradeoff of Rust's move semantics —
    // sometimes you end up re-doing work because you can't use a value after
    // it's been moved. In C++/Go/Java, you'd just reuse the original variable.
    let mls_msg_in: MlsMessageIn =
        MlsMessageIn::tls_deserialize_exact(mls_bytes).expect("Already parsed once");

    // `.try_into_protocol_message()` attempts a conversion — returns `Result`.
    // `try_into` is from the `TryInto` trait (like a fallible type conversion).
    let protocol_msg = match mls_msg_in.try_into_protocol_message() {
        Ok(pm) => pm,
        Err(e) => {
            eprintln!("[mls] Not a protocol message: {e}");
            return;
        }
    };

    // Same destructuring trick as in `add_member` to satisfy the borrow checker.
    let ClientState {
        ref provider,
        ref mut group,
        ..
    } = *st;

    let group = match group {
        Some(g) => g,
        None => {
            eprintln!("[mls] No group yet, ignoring message");
            return;
        }
    };

    // `.process_message(...)` returns `Result<ProcessedMessage>`.
    // `.into_content()` consumes it (moves) and returns the inner enum.
    // Then we match on `ProcessedMessageContent` which has several variants —
    // this is classic Rust pattern matching on an enum (tagged union).
    match group.process_message(provider, protocol_msg) {
        Ok(processed) => match processed.into_content() {
            // Application message — actual chat text
            ProcessedMessageContent::ApplicationMessage(app_msg) => {
                // `.into_bytes()` consumes `app_msg` and returns its byte payload.
                let bytes = app_msg.into_bytes();
                // `String::from_utf8_lossy` — converts bytes to string, replacing
                // invalid UTF-8 with the replacement character. Returns a
                // `Cow<str>` ("clone on write") — either borrows the bytes
                // directly (if valid UTF-8) or allocates a new string (if not).
                // Think of `Cow` as a smart pointer that avoids allocation when possible.
                let text = String::from_utf8_lossy(&bytes);
                println!("[{sender_id}] {text}");
            }
            // A group membership change (add/remove) committed by someone
            ProcessedMessageContent::StagedCommitMessage(staged_commit) => {
                println!("[mls] Processing commit from {sender_id}");
                // `*staged_commit` — dereferences the `Box<StagedCommit>`.
                // `Box<T>` is a heap-allocated owned pointer — like `unique_ptr<T>`
                // in C++ or `new T()` in Java. Dereferencing with `*` moves the
                // value out of the box.
                group
                    .merge_staged_commit(provider, *staged_commit)
                    .expect("Failed to merge commit");
                println!("[mls] Group updated");
            }
            // A pending proposal (not yet committed)
            ProcessedMessageContent::ProposalMessage(proposal) => {
                group
                    .store_pending_proposal(provider.storage(), *proposal)
                    .expect("Failed to store proposal");
                println!("[mls] Stored proposal from {sender_id}");
            }
            // `_` is the catch-all pattern (like `default:` in C++/Java switch,
            // or the default case in Go). Handles any variant not listed above.
            _ => {
                println!("[mls] Other message type from {sender_id}");
            }
        },
        Err(e) => eprintln!("[mls] Failed to process message: {e}"),
    }
}

async fn send_message(
    st: &mut ClientState,
    text: &str,
    writer: &Arc<Mutex<tokio::net::tcp::OwnedWriteHalf>>,
) {
    // Same borrow-checker destructuring pattern as above.
    let ClientState {
        ref provider,
        ref signer,
        ref mut group,
        ref name,
        ..
    } = *st;

    let group = match group {
        Some(g) => g,
        None => {
            eprintln!("No group. Use /create first.");
            return;
        }
    };

    // `.as_bytes()` — borrows the string's underlying bytes as `&[u8]`.
    // No allocation, just a view into the existing string data.
    let mls_out = group
        .create_message(provider, signer, text.as_bytes())
        .expect("Failed to create MLS message");

    let mls_bytes = mls_out
        .tls_serialize_detached()
        .expect("Failed to serialize MLS message");

    send_to_server(
        writer,
        &ClientToServer::Broadcast {
            sender_id: name.clone(),
            mls_message_bytes: mls_bytes,
        },
    )
    .await
    .expect("Failed to send broadcast");

    println!("[you] {text}");
}
