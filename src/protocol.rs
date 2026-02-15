use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub enum ClientToServer {
    Register {
        client_id: String,
    },
    RegisterKeyPackage {
        client_id: String,
        key_package_bytes: Vec<u8>,
    },
    FetchKeyPackage {
        client_id: String,
    },
    SendMlsMessage {
        recipient_id: String,
        mls_message_bytes: Vec<u8>,
    },
    Broadcast {
        sender_id: String,
        mls_message_bytes: Vec<u8>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
pub enum ServerToClient {
    Ok,
    KeyPackageResponse {
        key_package_bytes: Vec<u8>,
    },
    MlsMessage {
        sender_id: String,
        mls_message_bytes: Vec<u8>,
    },
    Error {
        message: String,
    },
}
