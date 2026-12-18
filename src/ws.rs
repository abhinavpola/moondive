use anyhow::{Context, Result, anyhow, bail};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use std::io::Write;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::header::{AUTHORIZATION, HeaderValue};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

use crate::protocol::{
    ReasoningConfig, ResponseCreateEvent, ResponseObject, ResponseSteerEvent, ToolDef,
    default_tools,
};

pub const DEFAULT_WS_URL: &str = "wss://api.openai.com/v1/responses";
const MAX_WS_AGE: Duration = Duration::from_secs(55 * 60);
const TURN_STALL_TIMEOUT: Duration = Duration::from_secs(12);

pub struct TurnResult {
    pub response: ResponseObject,
    pub ttft_ms: f64,
    pub model_ms: f64,
    pub streamed_text: bool,
}

#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub ws_url: String,
    pub api_key: String,
    pub model: String,
    pub service_tier: Option<String>,
    pub reasoning_effort: Option<String>,
    pub instructions: String,
    pub stream_id: String,
    pub tools: Vec<ToolDef>,
}

impl SessionConfig {
    pub fn with_default_tools(
        ws_url: String,
        api_key: String,
        model: String,
        service_tier: Option<String>,
        reasoning_effort: Option<String>,
        instructions: String,
    ) -> Self {
        Self {
            ws_url,
            api_key,
            model,
            service_tier,
            reasoning_effort,
            instructions,
            stream_id: "main".to_string(),
            tools: default_tools(),
        }
    }
}

pub struct ResponsesWsClient {
    config: SessionConfig,
    socket: WebSocketStream<MaybeTlsStream<TcpStream>>,
    connected_at: Instant,
}

impl ResponsesWsClient {
    pub async fn connect(config: SessionConfig) -> Result<Self> {
        let socket = open_socket(&config.ws_url, &config.api_key).await?;
        Ok(Self {
            config,
            socket,
            connected_at: Instant::now(),
        })
    }

    pub fn set_instructions(&mut self, instructions: String) {
        self.config.instructions = instructions;
    }

    pub fn needs_reconnect(&self) -> bool {
        self.connected_at.elapsed() >= MAX_WS_AGE
    }

    pub async fn reconnect(&mut self) -> Result<()> {
        let _ = self.socket.close(None).await;
        self.socket = open_socket(&self.config.ws_url, &self.config.api_key).await?;
        self.connected_at = Instant::now();
        Ok(())
    }

    pub async fn warmup(&mut self, initial_input: Option<Value>) -> Result<(String, f64)> {
        let event = self.build_create_event(
            None,
            initial_input.unwrap_or_else(|| serde_json::json!([])),
            Some(false),
        );
        eprintln!("[ws] send warmup response.create model={}", event.model);
        let t0 = Instant::now();
        self.send_json(&event).await?;
        let turn = self.read_until_completed(t0, None, None).await?;
        eprintln!("[ws] warmup done id={} ({:.0}ms)", turn.response.id, turn.model_ms);
        Ok((turn.response.id, turn.model_ms))
    }

    pub async fn run_turn(
        &mut self,
        previous_response_id: Option<String>,
        input: Value,
        steer_rx: Option<&mut UnboundedReceiver<String>>,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TurnResult> {
        eprintln!(
            "[ws] send response.create model={} prev={:?}",
            self.config.model, previous_response_id
        );
        let event = self.build_create_event(previous_response_id, input, None);
        let t0 = Instant::now();
        self.send_json(&event).await?;
        self.read_until_completed(t0, steer_rx, on_delta).await
    }

    pub async fn close(&mut self) {
        let _ = self.socket.close(None).await;
    }

    fn build_create_event(
        &self,
        previous_response_id: Option<String>,
        input: Value,
        generate: Option<bool>,
    ) -> ResponseCreateEvent {
        ResponseCreateEvent {
            kind: "response.create",
            stream_id: self.config.stream_id.clone(),
            model: self.config.model.clone(),
            store: false,
            generate,
            service_tier: self.config.service_tier.clone(),
            reasoning: self
                .config
                .reasoning_effort
                .clone()
                .map(|effort| ReasoningConfig { effort }),
            instructions: Some(self.config.instructions.clone()),
            tools: self.config.tools.clone(),
            previous_response_id,
            input,
        }
    }

    async fn send_json<T: serde::Serialize>(&mut self, payload: &T) -> Result<()> {
        let text = serde_json::to_string(payload).context("failed to serialize WS event")?;
        self.socket
            .send(Message::Text(text.into()))
            .await
            .context("failed to send WebSocket message")
    }

    async fn read_until_completed(
        &mut self,
        mut sent_at: Instant,
        mut steer_rx: Option<&mut UnboundedReceiver<String>>,
        mut on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TurnResult> {
        let mut active_response_id: Option<String> = None;
        let mut first_token_ms: Option<f64> = None;
        let mut streamed_text = false;
        let mut pending_steer = false;
        let mut steer_accepted_awaiting_continuation = false;
        let mut steered_from_id: Option<String> = None;
        let mut queued_steers: Vec<String> = Vec::new();
        let mut deferred_completed: Option<(TurnResult, Instant)> = None;

        loop {
            let next_msg = if let Some((_, seen_at)) = &deferred_completed {
                let remaining = Duration::from_millis(350)
                    .saturating_sub(seen_at.elapsed());
                if remaining.is_zero() {
                    let (turn, _) = deferred_completed.take().unwrap();
                    eprintln!(
                        "[ws] no steered continuation after 350ms; completing response id={}",
                        turn.response.id
                    );
                    if turn.streamed_text && on_delta.is_none() {
                        println!();
                    }
                    return Ok(turn);
                }
                match tokio::time::timeout(remaining, self.socket.next()).await {
                    Ok(ws_item) => WsOrSteer::Ws(ws_item),
                    Err(_) => {
                        let (turn, _) = deferred_completed.take().unwrap();
                        eprintln!(
                            "[ws] no steered continuation after 350ms; completing response id={}",
                            turn.response.id
                        );
                        if turn.streamed_text && on_delta.is_none() {
                            println!();
                        }
                        return Ok(turn);
                    }
                }
            } else if let Some(rx) = steer_rx.as_deref_mut() {
                match tokio::time::timeout(TURN_STALL_TIMEOUT, async {
                    tokio::select! {
                        biased;
                        ws_item = self.socket.next() => WsOrSteer::Ws(ws_item),
                        steer_line = rx.recv() => WsOrSteer::Steer(steer_line),
                    }
                })
                .await
                {
                    Ok(item) => item,
                    Err(_) => {
                        eprintln!(
                            "[ws] turn stalled (no server event for {}s)",
                            TURN_STALL_TIMEOUT.as_secs()
                        );
                        bail!(
                            "WebSocket turn stalled (no server event for {}s)",
                            TURN_STALL_TIMEOUT.as_secs()
                        );
                    }
                }
            } else {
                match tokio::time::timeout(TURN_STALL_TIMEOUT, self.socket.next()).await {
                    Ok(ws_item) => WsOrSteer::Ws(ws_item),
                    Err(_) => {
                        eprintln!(
                            "[ws] turn stalled (no server event for {}s)",
                            TURN_STALL_TIMEOUT.as_secs()
                        );
                        bail!(
                            "WebSocket turn stalled (no server event for {}s)",
                            TURN_STALL_TIMEOUT.as_secs()
                        );
                    }
                }
            };

            match next_msg {
                WsOrSteer::Steer(Some(text)) => {
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Some(resp_id) = active_response_id.clone() {
                        let steer = ResponseSteerEvent {
                            kind: "response.steer",
                            previous_response_id: resp_id.clone(),
                            input: Value::String(trimmed.to_string()),
                        };
                        self.send_json(&steer).await?;
                        pending_steer = true;
                        steered_from_id = Some(resp_id.clone());
                        eprintln!("[ws] send response.steer prev={resp_id} text={trimmed:?}");
                    } else {
                        eprintln!("[ws] buffering steer until response.created: {trimmed:?}");
                        queued_steers.push(trimmed.to_string());
                    }
                }
                WsOrSteer::Steer(None) => {
                    steer_rx = None;
                }
                WsOrSteer::Ws(None) => {
                    eprintln!("[ws] socket closed before response completed");
                    bail!("WebSocket closed before response completed");
                }
                WsOrSteer::Ws(Some(Err(err))) => {
                    eprintln!("[ws] receive error: {err}");
                    return Err(anyhow!("WebSocket receive error: {err}"));
                }
                WsOrSteer::Ws(Some(Ok(Message::Ping(payload)))) => {
                    let _ = self.socket.send(Message::Pong(payload)).await;
                }
                WsOrSteer::Ws(Some(Ok(Message::Close(frame)))) => {
                    eprintln!("[ws] close frame from server: {frame:?}");
                    bail!("WebSocket closed by server: {frame:?}");
                }
                WsOrSteer::Ws(Some(Ok(Message::Text(text)))) => {
                    let event: Value = serde_json::from_str(text.as_str())
                        .with_context(|| format!("invalid JSON from server: {text}"))?;
                    let ev_type = event.get("type").and_then(Value::as_str).unwrap_or("");

                    match ev_type {
                        "response.created" => {
                            if let Some(id) = event
                                .get("response")
                                .and_then(|r| r.get("id"))
                                .and_then(Value::as_str)
                            {
                                eprintln!("[ws] recv response.created id={id}");
                                if steer_accepted_awaiting_continuation
                                    && steered_from_id.as_deref() != Some(id)
                                {
                                    eprintln!("[ws] steered continuation started id={id}");
                                    steer_accepted_awaiting_continuation = false;
                                    steered_from_id = None;
                                    deferred_completed = None;
                                    sent_at = Instant::now();
                                    first_token_ms = None;
                                    streamed_text = false;
                                }
                                active_response_id = Some(id.to_string());
                                if !queued_steers.is_empty() {
                                    let combined = std::mem::take(&mut queued_steers).join(" ");
                                    let steer = ResponseSteerEvent {
                                        kind: "response.steer",
                                        previous_response_id: id.to_string(),
                                        input: Value::String(combined.clone()),
                                    };
                                    self.send_json(&steer).await?;
                                    pending_steer = true;
                                    steered_from_id = Some(id.to_string());
                                    eprintln!("[ws] flushed queued response.steer prev={id} text={combined:?}");
                                }
                            }
                        }
                        "response.output_text.delta" => {
                            if first_token_ms.is_none() {
                                first_token_ms = Some(sent_at.elapsed().as_secs_f64() * 1000.0);
                            }
                            if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                                if let Some(cb) = on_delta.as_deref_mut() {
                                    cb(delta);
                                    streamed_text = true;
                                } else {
                                    print!("{delta}");
                                    let _ = std::io::stdout().flush();
                                    streamed_text = true;
                                }
                            }
                        }
                        "response.output_item.added" | "response.output_item.done" => {
                            if first_token_ms.is_none() {
                                first_token_ms = Some(sent_at.elapsed().as_secs_f64() * 1000.0);
                            }
                        }
                        "response.steer.accepted" => {
                            pending_steer = false;
                            steer_accepted_awaiting_continuation = true;
                            eprintln!("[ws] recv response.steer.accepted (awaiting continuation)");
                        }
                        "response.steer.failed" => {
                            pending_steer = false;
                            steer_accepted_awaiting_continuation = false;
                            steered_from_id = None;
                            eprintln!("[ws] recv response.steer.failed: {event}");
                        }
                        "response.incomplete" => {
                            let resp: ResponseObject = serde_json::from_value(
                                event.get("response").cloned().unwrap_or(Value::Null),
                            )
                            .context("failed to parse incomplete response")?;
                            eprintln!(
                                "[ws] recv response.incomplete id={} reason={:?}",
                                resp.id,
                                resp.incomplete_details.as_ref().and_then(|d| d.reason.as_deref())
                            );
                            if resp.is_steered()
                                || pending_steer
                                || steer_accepted_awaiting_continuation
                            {
                                pending_steer = false;
                                steer_accepted_awaiting_continuation = true;
                                sent_at = Instant::now();
                                first_token_ms = None;
                                streamed_text = false;
                                continue;
                            }
                            bail!(
                                "response incomplete: {:?}",
                                resp.incomplete_details.and_then(|d| d.reason)
                            );
                        }
                        "response.failed" => {
                            let detail = event
                                .get("response")
                                .and_then(|r| r.get("error"))
                                .unwrap_or(&event);
                            eprintln!("[ws] recv response.failed: {detail}");
                            bail!("response failed: {detail}");
                        }
                        "error" => {
                            eprintln!("[ws] recv error: {event}");
                            bail!("WebSocket API error: {event}");
                        }
                        "response.completed" => {
                            let model_ms = sent_at.elapsed().as_secs_f64() * 1000.0;
                            let ttft_ms = first_token_ms.unwrap_or(model_ms);
                            let resp: ResponseObject = serde_json::from_value(
                                event.get("response").cloned().unwrap_or(Value::Null),
                            )
                            .context("failed to parse completed response")?;
                            let rsn_tokens = resp
                                .usage
                                .as_ref()
                                .map(|u| u.output_tokens_details.reasoning_tokens)
                                .unwrap_or(0);
                            let out_tokens = resp
                                .usage
                                .as_ref()
                                .map(|u| u.output_tokens)
                                .unwrap_or(0);
                            eprintln!(
                                "[ws] recv response.completed id={} items={} out={} rsn={} model_ms={:.0} ttft_ms={:.0}",
                                resp.id,
                                resp.output.len(),
                                out_tokens,
                                rsn_tokens,
                                model_ms,
                                ttft_ms
                            );
                            if steer_accepted_awaiting_continuation
                                && steered_from_id.as_deref() == Some(resp.id.as_str())
                            {
                                eprintln!(
                                    "[ws] response.completed id={} after steer.accepted; waiting up to 350ms for continuation",
                                    resp.id
                                );
                                deferred_completed = Some((
                                    TurnResult {
                                        response: resp,
                                        ttft_ms,
                                        model_ms,
                                        streamed_text,
                                    },
                                    Instant::now(),
                                ));
                                continue;
                            }
                            if streamed_text && on_delta.is_none() {
                                println!();
                            }
                            return Ok(TurnResult {
                                response: resp,
                                ttft_ms,
                                model_ms,
                                streamed_text,
                            });
                        }
                        _ => {}
                    }
                }
                WsOrSteer::Ws(Some(Ok(_))) => {}
            }
        }
    }
}

enum WsOrSteer {
    Ws(Option<std::result::Result<Message, tokio_tungstenite::tungstenite::Error>>),
    Steer(Option<String>),
}

async fn open_socket(
    ws_url: &str,
    api_key: &str,
) -> Result<WebSocketStream<MaybeTlsStream<TcpStream>>> {
    let mut request = ws_url
        .into_client_request()
        .with_context(|| format!("invalid WebSocket URL: {ws_url}"))?;
    let auth_val = HeaderValue::from_str(&format!("Bearer {api_key}"))
        .context("invalid characters in OPENAI_API_KEY")?;
    request.headers_mut().insert(AUTHORIZATION, auth_val);

    let (socket, _resp) = connect_async(request)
        .await
        .with_context(|| format!("failed to connect to {ws_url}"))?;
    Ok(socket)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;
    use tokio_tungstenite::accept_async;

    #[tokio::test]
    async fn ws_warmup_turn_and_mid_turn_steer_roundtrip() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();

            let msg = ws.next().await.unwrap().unwrap().into_text().unwrap();
            let v: Value = serde_json::from_str(&msg).unwrap();
            assert_eq!(v["type"], "response.create");
            assert_eq!(v["generate"], false);
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.completed",
                    "response": { "id": "resp_warm", "output": [] }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();

            let msg = ws.next().await.unwrap().unwrap().into_text().unwrap();
            let v: Value = serde_json::from_str(&msg).unwrap();
            assert_eq!(v["previous_response_id"], "resp_warm");
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.created",
                    "response": { "id": "resp_1" }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();

            let msg = ws.next().await.unwrap().unwrap().into_text().unwrap();
            let v: Value = serde_json::from_str(&msg).unwrap();
            assert_eq!(v["type"], "response.steer");
            assert_eq!(v["previous_response_id"], "resp_1");
            assert_eq!(v["input"], "click cancel instead");

            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.steer.accepted",
                    "steer": { "id": "steer_1", "previous_response_id": "resp_1" }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.incomplete",
                    "response": {
                        "id": "resp_1",
                        "incomplete_details": { "reason": "steered" },
                        "output": []
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_2",
                        "service_tier": "fast",
                        "output": [{
                            "type": "computer_call",
                            "call_id": "call_cancel",
                            "actions": [{ "type": "click", "button": "left", "x": 50, "y": 60 }]
                        }],
                        "usage": {
                            "input_tokens": 1000,
                            "output_tokens": 20,
                            "input_tokens_details": { "cached_tokens": 800 },
                            "output_tokens_details": { "reasoning_tokens": 0 }
                        }
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        });

        let cfg = SessionConfig::with_default_tools(
            format!("ws://{addr}"),
            "test-key".into(),
            "gpt-6.1-terra".into(),
            Some("fast".into()),
            Some("none".into()),
            "test".into(),
        );
        let mut client = ResponsesWsClient::connect(cfg).await.unwrap();
        let (warm_id, _) = client.warmup(None).await.unwrap();
        assert_eq!(warm_id, "resp_warm");

        let (tx, mut rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            let _ = tx.send("click cancel instead".into());
        });

        let turn = client
            .run_turn(
                Some(warm_id),
                serde_json::json!("click save"),
                Some(&mut rx),
                None,
            )
            .await
            .unwrap();
        assert_eq!(turn.response.id, "resp_2");
        assert_eq!(turn.response.computer_calls().len(), 1);
        assert_eq!(turn.response.computer_calls()[0].call_id, "call_cancel");
        client.close().await;
        server.await.unwrap();
    }

    #[tokio::test]
    async fn ws_steer_accepted_after_pre_steer_completed_awaits_continuation() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();

            let _ = ws.next().await.unwrap().unwrap();
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.created",
                    "response": { "id": "resp_old" }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();

            let steer_msg = ws.next().await.unwrap().unwrap().into_text().unwrap();
            let sv: Value = serde_json::from_str(&steer_msg).unwrap();
            assert_eq!(sv["type"], "response.steer");

            ws.send(Message::Text(
                serde_json::json!({ "type": "response.steer.accepted" })
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.completed",
                    "response": { "id": "resp_old", "output": [] }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.created",
                    "response": { "id": "resp_steered" }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.completed",
                    "response": { "id": "resp_steered", "output": [] }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        });

        let cfg = SessionConfig::with_default_tools(
            format!("ws://{addr}"),
            "test-key".into(),
            "gpt-6.1-terra".into(),
            Some("fast".into()),
            Some("none".into()),
            "test".into(),
        );
        let mut client = ResponsesWsClient::connect(cfg).await.unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            let _ = tx.send("actually search OpenRouter".into());
        });

        let turn = client
            .run_turn(None, serde_json::json!("go to twitter"), Some(&mut rx), None)
            .await
            .unwrap();
        assert_eq!(turn.response.id, "resp_steered");
        client.close().await;
        server.await.unwrap();
    }

    #[tokio::test]
    async fn ws_steer_buffered_before_created_and_inplace_completion_does_not_hang() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();

            let _ = ws.next().await.unwrap().unwrap();
            tokio::time::sleep(Duration::from_millis(30)).await;
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.created",
                    "response": { "id": "resp_inplace" }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();

            let steer_msg: Value =
                serde_json::from_str(&ws.next().await.unwrap().unwrap().into_text().unwrap())
                    .unwrap();
            assert_eq!(steer_msg["type"], "response.steer");
            assert_eq!(steer_msg["previous_response_id"], "resp_inplace");
            assert_eq!(steer_msg["input"], "go to my profile");

            ws.send(Message::Text(
                serde_json::json!({ "type": "response.steer.accepted" })
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            // Server completes the steered response in-place with the same id (no second response.created).
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_inplace",
                        "service_tier": "fast",
                        "output": [],
                        "usage": {
                            "input_tokens": 500,
                            "output_tokens": 12,
                            "input_tokens_details": { "cached_tokens": 400 },
                            "output_tokens_details": { "reasoning_tokens": 0 }
                        }
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            tokio::time::sleep(Duration::from_millis(600)).await;
        });

        let cfg = SessionConfig::with_default_tools(
            format!("ws://{addr}"),
            "test-key".into(),
            "gpt-6.1-terra".into(),
            Some("fast".into()),
            Some("none".into()),
            "test".into(),
        );
        let mut client = ResponsesWsClient::connect(cfg).await.unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        // Send steer BEFORE response.created arrives
        let _ = tx.send("go to my profile".into());

        let turn = tokio::time::timeout(
            Duration::from_secs(2),
            client.run_turn(None, serde_json::json!("find post"), Some(&mut rx), None),
        )
        .await
        .expect("must not hang on in-place steer completion")
        .unwrap();
        assert_eq!(turn.response.id, "resp_inplace");
        client.close().await;
        server.await.unwrap();
    }
}
