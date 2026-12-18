use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize)]
pub struct ReasoningConfig {
    pub effort: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolDef {
    Computer,
    Function {
        name: String,
        description: String,
        parameters: Value,
    },
}

pub fn default_tools() -> Vec<ToolDef> {
    vec![
        ToolDef::Computer,
        ToolDef::Function {
            name: "browser".into(),
            description: "Control the user's live macOS browser (Brave, Chrome, Arc, or Safari) directly at the DOM/tab level. PREFERRED over pixel-clicking for web apps, React/search inputs, reading page text, and navigating URLs. Actions: `tabs` (list open tabs), `navigate` (go to URL, optionally new_tab), `select_tab` (switch window/tab index), `snapshot` (returns active URL, title, page text excerpt, and numbered interactive DOM refs e1..e90), `click` (click by ref, selector, or text), `fill` (React-safe input fill by ref or selector with readback verification and optional submit=true), `eval_js` (run JS expression in active tab).".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["tabs", "navigate", "select_tab", "snapshot", "click", "fill", "eval_js"]
                    },
                    "browser": {
                        "type": "string",
                        "description": "Optional browser name ('Brave Browser', 'Google Chrome', 'Arc', 'Safari'). Auto-detected if omitted."
                    },
                    "url": { "type": "string", "description": "Target URL for action='navigate'" },
                    "new_tab": { "type": "boolean", "description": "Open in a new tab for action='navigate'" },
                    "window_index": { "type": "integer", "description": "1-based window index for action='select_tab'" },
                    "tab_index": { "type": "integer", "description": "1-based tab index for action='select_tab'" },
                    "ref": { "type": "string", "description": "Element ref from snapshot (e.g. 'e12') for click/fill" },
                    "selector": { "type": "string", "description": "Optional CSS selector fallback for click/fill" },
                    "text": { "type": "string", "description": "Visible text substring fallback for action='click'" },
                    "value": { "type": "string", "description": "Text value to enter for action='fill'" },
                    "submit": { "type": "boolean", "description": "Press Enter / submit form after fill (default false)" },
                    "js": { "type": "string", "description": "JavaScript expression to evaluate for action='eval_js'" }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
        },
        ToolDef::Function {
            name: "run_shell".into(),
            description: "Run a macOS zsh command directly (fast, <300ms). PREFERRED for querying public web APIs (curl), searching/reading local files & PDFs (rg, pdftotext, python3), opening apps/URLs (`open -a ...`, `open https://...`), and reading/writing clipboard (`pbpaste`, `pbcopy`). Destructive commands require user confirmation.".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command to run via /bin/zsh -lc" },
                    "timeout_secs": { "type": "integer", "description": "Timeout in seconds (default 15, max 60)" }
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        },
        ToolDef::Function {
            name: "ax_ui".into(),
            description: "Inspect and directly drive native macOS app Accessibility (AX) trees & windows. Actions: `list_windows` (all visible windows front-to-back), `focus_window` (activate an app or window by name/title), `snapshot` (enables Chromium/Electron AX tree and returns numbered refs e1..eN with roles, labels, values, and image coordinates), `press` (AXPress a ref directly without moving mouse), `set_value` (set AXValue on a text field ref with readback).".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["snapshot", "press", "set_value", "list_windows", "focus_window"]
                    },
                    "ref": { "type": "string", "description": "Element ref from snapshot (e.g. 'e7') for press/set_value" },
                    "value": { "type": "string", "description": "Text value for action='set_value'" },
                    "target": { "type": "string", "description": "App name or window title substring for action='focus_window'" },
                    "max_nodes": { "type": "integer", "description": "Max elements for action='snapshot' (default 100, max 200)" }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
        },
        ToolDef::Function {
            name: "inspect_crop".into(),
            description: "Capture a crisp 1:1 native-resolution zoomed crop around a region of the screen (specified in screenshot image pixel coordinates) to read tiny text or dense menus.".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "x": { "type": "number", "description": "Left edge in screenshot pixels" },
                    "y": { "type": "number", "description": "Top edge in screenshot pixels" },
                    "width": { "type": "number", "description": "Width in screenshot pixels" },
                    "height": { "type": "number", "description": "Height in screenshot pixels" }
                },
                "required": ["x", "y", "width", "height"],
                "additionalProperties": false
            }),
        },
        ToolDef::Function {
            name: "save_note".into(),
            description: "Save a short durable preference or fact to the user's persistent ~/.moondive/memory.md file for future sessions.".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "note": { "type": "string", "description": "Concise note to remember" }
                },
                "required": ["note"],
                "additionalProperties": false
            }),
        },
    ]
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponseCreateEvent {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub stream_id: String,
    pub model: String,
    pub store: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generate: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    pub tools: Vec<ToolDef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    pub input: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponseSteerEvent {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub previous_response_id: String,
    pub input: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SafetyCheck {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ComputerScreenshotOutput {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub image_url: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ComputerCallOutputItem {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub call_id: String,
    pub output: ComputerScreenshotOutput,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acknowledged_safety_checks: Option<Vec<SafetyCheck>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl<'de> Deserialize<'de> for Point {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum RawPoint {
            Obj { x: f64, y: f64 },
            Pair([f64; 2]),
        }

        match RawPoint::deserialize(deserializer)? {
            RawPoint::Obj { x, y } => Ok(Point { x, y }),
            RawPoint::Pair([x, y]) => Ok(Point { x, y }),
        }
    }
}

fn default_left_button() -> String {
    "left".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ComputerAction {
    Click {
        #[serde(default = "default_left_button")]
        button: String,
        x: f64,
        y: f64,
        #[serde(default)]
        keys: Option<Vec<String>>,
    },
    DoubleClick {
        x: f64,
        y: f64,
        #[serde(default)]
        keys: Option<Vec<String>>,
    },
    Drag {
        path: Vec<Point>,
        #[serde(default)]
        keys: Option<Vec<String>>,
    },
    Move {
        x: f64,
        y: f64,
        #[serde(default)]
        keys: Option<Vec<String>>,
    },
    Scroll {
        x: f64,
        y: f64,
        #[serde(default)]
        scroll_x: f64,
        #[serde(default)]
        scroll_y: f64,
        #[serde(default)]
        keys: Option<Vec<String>>,
    },
    Keypress {
        keys: Vec<String>,
    },
    Type {
        text: String,
    },
    Wait {},
    Screenshot {},
}

#[derive(Debug, Clone, Deserialize)]
pub struct ComputerCall {
    pub call_id: String,
    #[serde(default)]
    pub actions: Option<Vec<ComputerAction>>,
    #[serde(default)]
    pub action: Option<ComputerAction>,
    #[serde(default)]
    pub pending_safety_checks: Vec<SafetyCheck>,
}

impl ComputerCall {
    pub fn resolved_actions(&self) -> Vec<ComputerAction> {
        if let Some(actions) = &self.actions {
            return actions.clone();
        }
        if let Some(action) = &self.action {
            return vec![action.clone()];
        }
        Vec::new()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct FunctionCall {
    pub call_id: String,
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct InputTokenDetails {
    #[serde(default)]
    pub cached_tokens: u64,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct OutputTokenDetails {
    #[serde(default)]
    pub reasoning_tokens: u64,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ResponseUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub input_tokens_details: InputTokenDetails,
    #[serde(default)]
    pub output_tokens_details: OutputTokenDetails,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IncompleteDetails {
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponseObject {
    pub id: String,
    #[serde(default)]
    pub service_tier: Option<String>,
    #[serde(default)]
    pub output: Vec<Value>,
    #[serde(default)]
    pub usage: Option<ResponseUsage>,
    #[serde(default)]
    pub incomplete_details: Option<IncompleteDetails>,
}

impl ResponseObject {
    pub fn computer_calls(&self) -> Vec<ComputerCall> {
        self.output
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("computer_call"))
            .filter_map(|item| serde_json::from_value::<ComputerCall>(item.clone()).ok())
            .collect()
    }

    pub fn function_calls(&self) -> Vec<FunctionCall> {
        self.output
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
            .filter_map(|item| serde_json::from_value::<FunctionCall>(item.clone()).ok())
            .collect()
    }

    pub fn output_text(&self) -> String {
        let mut out = String::new();
        for item in &self.output {
            if item.get("type").and_then(Value::as_str) != Some("message") {
                continue;
            }
            if let Some(content) = item.get("content").and_then(Value::as_array) {
                for part in content {
                    if part.get("type").and_then(Value::as_str) == Some("output_text")
                        && let Some(text) = part.get("text").and_then(Value::as_str)
                    {
                        out.push_str(text);
                    }
                }
            }
        }
        out
    }

    pub fn is_steered(&self) -> bool {
        self.incomplete_details
            .as_ref()
            .and_then(|d| d.reason.as_deref())
            == Some("steered")
    }
}

pub fn user_text_message(text: &str) -> Value {
    serde_json::json!([
        {
            "type": "message",
            "role": "user",
            "content": [
                { "type": "input_text", "text": text }
            ]
        }
    ])
}

pub fn computer_call_output_item(
    call_id: &str,
    data_url: &str,
    detail: &str,
    acknowledged_safety_checks: Vec<SafetyCheck>,
) -> Value {
    let item = ComputerCallOutputItem {
        kind: "computer_call_output",
        call_id: call_id.to_string(),
        output: ComputerScreenshotOutput {
            kind: "computer_screenshot",
            image_url: data_url.to_string(),
            detail: detail.to_string(),
        },
        acknowledged_safety_checks: if acknowledged_safety_checks.is_empty() {
            None
        } else {
            Some(acknowledged_safety_checks)
        },
    };
    serde_json::to_value(item).unwrap_or(Value::Null)
}

pub fn function_call_output_text_item(call_id: &str, output: &str) -> Value {
    serde_json::json!({
        "type": "function_call_output",
        "call_id": call_id,
        "output": output
    })
}

pub fn function_call_output_image_item(call_id: &str, caption: &str, data_url: &str) -> Value {
    serde_json::json!({
        "type": "function_call_output",
        "call_id": call_id,
        "output": [
            { "type": "input_text", "text": caption },
            { "type": "input_image", "image_url": data_url, "detail": "original" }
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_batched_computer_call_with_both_drag_point_shapes() {
        let raw = serde_json::json!({
            "id": "cu_1",
            "call_id": "call_001",
            "type": "computer_call",
            "status": "completed",
            "pending_safety_checks": [],
            "actions": [
                { "type": "click", "x": 405, "y": 157 },
                { "type": "type", "text": "hello" },
                { "type": "keypress", "keys": ["CMD", "ENTER"] },
                { "type": "drag", "path": [[10, 20], { "x": 30, "y": 40 }] },
                { "type": "scroll", "x": 100, "y": 200, "scroll_x": 0, "scroll_y": 300 },
                { "type": "wait" },
                { "type": "screenshot" }
            ]
        });
        let call: ComputerCall = serde_json::from_value(raw).unwrap();
        let actions = call.resolved_actions();
        assert_eq!(actions.len(), 7);
        assert_eq!(
            actions[0],
            ComputerAction::Click {
                button: "left".into(),
                x: 405.0,
                y: 157.0,
                keys: None
            }
        );
        assert_eq!(
            actions[3],
            ComputerAction::Drag {
                path: vec![Point { x: 10.0, y: 20.0 }, Point { x: 30.0, y: 40.0 }],
                keys: None
            }
        );
    }

    #[test]
    fn parses_legacy_single_action_computer_call() {
        let raw = serde_json::json!({
            "id": "cu_2",
            "call_id": "call_002",
            "type": "computer_call",
            "action": { "type": "double_click", "x": 120, "y": 80 }
        });
        let call: ComputerCall = serde_json::from_value(raw).unwrap();
        assert_eq!(call.resolved_actions().len(), 1);
    }

    #[test]
    fn parses_function_call_item() {
        let resp: ResponseObject = serde_json::from_value(serde_json::json!({
            "id": "resp_fn",
            "output": [{
                "type": "function_call",
                "call_id": "fc_1",
                "name": "inspect_ui",
                "arguments": "{\"max_nodes\": 80}"
            }]
        }))
        .unwrap();
        let fns = resp.function_calls();
        assert_eq!(fns.len(), 1);
        assert_eq!(fns[0].name, "inspect_ui");
    }
}
