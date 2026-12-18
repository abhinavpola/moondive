use anyhow::{Result, bail};
use std::ffi::c_void;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};

use crate::capture::CoordMapper;
use crate::protocol::ComputerAction;

#[derive(Debug, Clone, Copy)]
pub struct DisplayBounds {
    pub origin_x: f64,
    pub origin_y: f64,
    pub width: f64,
    pub height: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

const K_CG_HID_EVENT_TAP: u32 = 0;
const K_CG_EVENT_SOURCE_STATE_HID_SYSTEM_STATE: i32 = 1;
const K_CG_SCROLL_EVENT_UNIT_PIXEL: u32 = 0;
const K_CG_MOUSE_EVENT_CLICK_STATE: u32 = 1;

const K_CG_EVENT_LEFT_MOUSE_DOWN: u32 = 1;
const K_CG_EVENT_LEFT_MOUSE_UP: u32 = 2;
const K_CG_EVENT_RIGHT_MOUSE_DOWN: u32 = 3;
const K_CG_EVENT_RIGHT_MOUSE_UP: u32 = 4;
const K_CG_EVENT_MOUSE_MOVED: u32 = 5;
const K_CG_EVENT_LEFT_MOUSE_DRAGGED: u32 = 6;
const K_CG_EVENT_OTHER_MOUSE_DOWN: u32 = 25;
const K_CG_EVENT_OTHER_MOUSE_UP: u32 = 26;

const K_CG_MOUSE_BUTTON_LEFT: u32 = 0;
const K_CG_MOUSE_BUTTON_RIGHT: u32 = 1;
const K_CG_MOUSE_BUTTON_CENTER: u32 = 2;

const FLAG_SHIFT: u64 = 1 << 17;
const FLAG_CONTROL: u64 = 1 << 18;
const FLAG_ALTERNATE: u64 = 1 << 19;
const FLAG_COMMAND: u64 = 1 << 20;

const KEYCODE_ESCAPE: u16 = 0x35;

#[cfg(target_os = "macos")]
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGMainDisplayID() -> u32;
    fn CGDisplayBounds(display: u32) -> CGRect;
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGEventCreate(source: *const c_void) -> *mut c_void;
    fn CGEventGetLocation(event: *const c_void) -> CGPoint;
    fn CGEventCreateMouseEvent(
        source: *const c_void,
        mouse_type: u32,
        mouse_cursor_position: CGPoint,
        mouse_button: u32,
    ) -> *mut c_void;
    fn CGEventCreateKeyboardEvent(
        source: *const c_void,
        virtual_key: u16,
        key_down: bool,
    ) -> *mut c_void;
    fn CGEventKeyboardSetUnicodeString(
        event: *mut c_void,
        string_length: usize,
        unicode_string: *const u16,
    );
    fn CGEventCreateScrollWheelEvent(
        source: *const c_void,
        units: u32,
        wheel_count: u32,
        wheel1: i32,
        wheel2: i32,
    ) -> *mut c_void;
    fn CGEventSetFlags(event: *mut c_void, flags: u64);
    fn CGEventSetIntegerValueField(event: *mut c_void, field: u32, value: i64);
    fn CGEventPost(tap: u32, event: *mut c_void);
    fn CGEventSourceKeyState(state_id: i32, key: u16) -> bool;
}

#[cfg(target_os = "macos")]
#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXIsProcessTrusted() -> bool;
}

#[cfg(target_os = "macos")]
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(cf: *const c_void);
}

#[cfg(target_os = "macos")]
pub fn main_display_bounds() -> DisplayBounds {
    let rect = unsafe { CGDisplayBounds(CGMainDisplayID()) };
    DisplayBounds {
        origin_x: rect.origin.x,
        origin_y: rect.origin.y,
        width: rect.size.width,
        height: rect.size.height,
    }
}

#[cfg(target_os = "macos")]
pub fn has_screen_recording_permission() -> bool {
    unsafe { CGPreflightScreenCaptureAccess() }
}

#[cfg(target_os = "macos")]
pub fn has_accessibility_permission() -> bool {
    unsafe { AXIsProcessTrusted() }
}

#[cfg(target_os = "macos")]
pub fn cursor_location() -> (f64, f64) {
    unsafe {
        let ev = CGEventCreate(std::ptr::null());
        if ev.is_null() {
            return (0.0, 0.0);
        }
        let pt = CGEventGetLocation(ev);
        CFRelease(ev);
        (pt.x, pt.y)
    }
}

#[cfg(target_os = "macos")]
fn is_escape_pressed() -> bool {
    unsafe { CGEventSourceKeyState(K_CG_EVENT_SOURCE_STATE_HID_SYSTEM_STATE, KEYCODE_ESCAPE) }
}

#[cfg(not(target_os = "macos"))]
pub fn main_display_bounds() -> DisplayBounds {
    DisplayBounds {
        origin_x: 0.0,
        origin_y: 0.0,
        width: 1920.0,
        height: 1080.0,
    }
}

#[cfg(not(target_os = "macos"))]
pub fn has_screen_recording_permission() -> bool {
    false
}

#[cfg(not(target_os = "macos"))]
pub fn has_accessibility_permission() -> bool {
    false
}

#[cfg(not(target_os = "macos"))]
pub fn cursor_location() -> (f64, f64) {
    (0.0, 0.0)
}

#[cfg(not(target_os = "macos"))]
fn is_escape_pressed() -> bool {
    false
}

#[derive(Clone)]
pub struct PreemptionGuard {
    aborted: Arc<AtomicBool>,
    reason: Arc<Mutex<Option<String>>>,
    stop_thread: Arc<AtomicBool>,
    expected_cursor: Arc<Mutex<Option<(f64, f64, Instant)>>>,
}

impl PreemptionGuard {
    pub fn start(watch_mouse: bool) -> Self {
        let aborted = Arc::new(AtomicBool::new(false));
        let reason = Arc::new(Mutex::new(None));
        let stop_thread = Arc::new(AtomicBool::new(false));
        let expected_cursor: Arc<Mutex<Option<(f64, f64, Instant)>>> = Arc::new(Mutex::new(None));

        let a = aborted.clone();
        let r = reason.clone();
        let s = stop_thread.clone();
        let ec = expected_cursor.clone();

        thread::spawn(move || {
            let mut prev_esc = false;
            let mut last_esc_press: Option<Instant> = None;
            while !s.load(Ordering::Relaxed) {
                if a.load(Ordering::Relaxed) {
                    prev_esc = is_escape_pressed();
                    thread::sleep(Duration::from_millis(25));
                    continue;
                }
                let esc = is_escape_pressed();
                if esc && !prev_esc {
                    let now = Instant::now();
                    if let Some(prev) = last_esc_press
                        && now.duration_since(prev) <= Duration::from_millis(800)
                    {
                        a.store(true, Ordering::SeqCst);
                        if let Ok(mut guard) = r.lock() {
                            *guard = Some("double-Esc pressed".to_string());
                        }
                        last_esc_press = None;
                        continue;
                    }
                    last_esc_press = Some(now);
                }
                prev_esc = esc;

                if watch_mouse
                    && let Ok(guard) = ec.lock()
                    && let Some((ex, ey, ts)) = *guard
                    && ts.elapsed() > Duration::from_millis(60)
                {
                    let (cx, cy) = cursor_location();
                    let dist = ((cx - ex).powi(2) + (cy - ey).powi(2)).sqrt();
                    if dist > 45.0 {
                        a.store(true, Ordering::SeqCst);
                        if let Ok(mut rg) = r.lock() {
                            *rg = Some("physical mouse movement".to_string());
                        }
                        continue;
                    }
                }
                thread::sleep(Duration::from_millis(20));
            }
        });

        Self {
            aborted,
            reason,
            stop_thread,
            expected_cursor,
        }
    }

    pub fn record_injected_cursor(&self, x: f64, y: f64) {
        if let Ok(mut guard) = self.expected_cursor.lock() {
            *guard = Some((x, y, Instant::now()));
        }
    }

    pub fn clear_expected_cursor(&self) {
        if let Ok(mut guard) = self.expected_cursor.lock() {
            *guard = None;
        }
    }

    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }

    pub fn abort_reason(&self) -> Option<String> {
        self.reason.lock().ok().and_then(|g| g.clone())
    }

    pub fn trigger_abort(&self, why: &str) {
        self.aborted.store(true, Ordering::SeqCst);
        if let Ok(mut g) = self.reason.lock() {
            *g = Some(why.to_string());
        }
    }

    pub fn reset(&self) {
        self.aborted.store(false, Ordering::SeqCst);
        if let Ok(mut g) = self.reason.lock() {
            *g = None;
        }
        self.clear_expected_cursor();
    }

    pub fn stop(&self) {
        self.stop_thread.store(true, Ordering::Relaxed);
    }
}

impl Drop for PreemptionGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn is_potentially_destructive(action: &ComputerAction) -> Option<&'static str> {
    if let ComputerAction::Keypress { keys } = action {
        let upper: Vec<String> = keys.iter().map(|k| k.to_uppercase()).collect();
        let has_cmd = upper
            .iter()
            .any(|k| matches!(k.as_str(), "CMD" | "COMMAND" | "META" | "SUPER"));
        if has_cmd {
            if upper.iter().any(|k| k == "Q") {
                return Some("Cmd+Q (quit application)");
            }
            if upper.iter().any(|k| k == "W") {
                return Some("Cmd+W (close window)");
            }
            if upper
                .iter()
                .any(|k| matches!(k.as_str(), "BACKSPACE" | "DELETE"))
            {
                return Some("Cmd+Delete (delete/trash item)");
            }
            if upper
                .iter()
                .any(|k| matches!(k.as_str(), "ENTER" | "RETURN"))
            {
                return Some("Cmd+Return (send/submit)");
            }
        }
    }
    None
}

pub struct ExecOptions {
    pub dry_run: bool,
    pub wait_ms: u64,
    pub step_delay_ms: u64,
}

pub fn execute_action(
    action: &ComputerAction,
    mapper: &CoordMapper,
    opts: &ExecOptions,
    guard: &PreemptionGuard,
) -> Result<String> {
    if guard.is_aborted() {
        bail!(
            "aborted by user ({})",
            guard.abort_reason().unwrap_or_else(|| "preempted".into())
        );
    }

    let summary = format_action(action, mapper);
    if opts.dry_run {
        return Ok(format!("[dry-run] {summary}"));
    }

    #[cfg(target_os = "macos")]
    {
        match action {
            ComputerAction::Move { x, y, keys } => {
                let (sx, sy) = mapper.to_screen(*x, *y);
                let flags = modifier_flags(keys.as_deref());
                guard.record_injected_cursor(sx, sy);
                post_mouse(K_CG_EVENT_MOUSE_MOVED, sx, sy, K_CG_MOUSE_BUTTON_LEFT, flags, 0);
            }
            ComputerAction::Click {
                button,
                x,
                y,
                keys,
            } => {
                let (sx, sy) = mapper.to_screen(*x, *y);
                let flags = modifier_flags(keys.as_deref());
                let (down_t, up_t, btn) = map_mouse_button(button);
                guard.record_injected_cursor(sx, sy);
                post_mouse(K_CG_EVENT_MOUSE_MOVED, sx, sy, btn, flags, 0);
                thread::sleep(Duration::from_millis(8));
                post_mouse(down_t, sx, sy, btn, flags, 1);
                thread::sleep(Duration::from_millis(12));
                post_mouse(up_t, sx, sy, btn, flags, 1);
            }
            ComputerAction::DoubleClick { x, y, keys } => {
                let (sx, sy) = mapper.to_screen(*x, *y);
                let flags = modifier_flags(keys.as_deref());
                guard.record_injected_cursor(sx, sy);
                post_mouse(K_CG_EVENT_MOUSE_MOVED, sx, sy, K_CG_MOUSE_BUTTON_LEFT, flags, 0);
                thread::sleep(Duration::from_millis(8));
                for click_state in [1, 2] {
                    post_mouse(
                        K_CG_EVENT_LEFT_MOUSE_DOWN,
                        sx,
                        sy,
                        K_CG_MOUSE_BUTTON_LEFT,
                        flags,
                        click_state,
                    );
                    thread::sleep(Duration::from_millis(10));
                    post_mouse(
                        K_CG_EVENT_LEFT_MOUSE_UP,
                        sx,
                        sy,
                        K_CG_MOUSE_BUTTON_LEFT,
                        flags,
                        click_state,
                    );
                    thread::sleep(Duration::from_millis(25));
                }
            }
            ComputerAction::Drag { path, keys } => {
                if path.len() < 2 {
                    bail!("drag requires at least 2 points");
                }
                let flags = modifier_flags(keys.as_deref());
                let (sx, sy) = mapper.to_screen(path[0].x, path[0].y);
                guard.record_injected_cursor(sx, sy);
                post_mouse(K_CG_EVENT_MOUSE_MOVED, sx, sy, K_CG_MOUSE_BUTTON_LEFT, flags, 0);
                thread::sleep(Duration::from_millis(10));
                post_mouse(
                    K_CG_EVENT_LEFT_MOUSE_DOWN,
                    sx,
                    sy,
                    K_CG_MOUSE_BUTTON_LEFT,
                    flags,
                    1,
                );
                for pt in &path[1..] {
                    if guard.is_aborted() {
                        post_mouse(
                            K_CG_EVENT_LEFT_MOUSE_UP,
                            sx,
                            sy,
                            K_CG_MOUSE_BUTTON_LEFT,
                            flags,
                            1,
                        );
                        bail!("drag aborted by user");
                    }
                    let (nx, ny) = mapper.to_screen(pt.x, pt.y);
                    guard.record_injected_cursor(nx, ny);
                    post_mouse(
                        K_CG_EVENT_LEFT_MOUSE_DRAGGED,
                        nx,
                        ny,
                        K_CG_MOUSE_BUTTON_LEFT,
                        flags,
                        1,
                    );
                    thread::sleep(Duration::from_millis(16));
                }
                let last = path.last().unwrap();
                let (ex, ey) = mapper.to_screen(last.x, last.y);
                guard.record_injected_cursor(ex, ey);
                post_mouse(
                    K_CG_EVENT_LEFT_MOUSE_UP,
                    ex,
                    ey,
                    K_CG_MOUSE_BUTTON_LEFT,
                    flags,
                    1,
                );
            }
            ComputerAction::Scroll {
                x,
                y,
                scroll_x,
                scroll_y,
                keys,
            } => {
                let (sx, sy) = mapper.to_screen(*x, *y);
                let flags = modifier_flags(keys.as_deref());
                guard.record_injected_cursor(sx, sy);
                post_mouse(K_CG_EVENT_MOUSE_MOVED, sx, sy, K_CG_MOUSE_BUTTON_LEFT, flags, 0);
                thread::sleep(Duration::from_millis(8));
                let dy = -(*scroll_y).round() as i32;
                let dx = -(*scroll_x).round() as i32;
                unsafe {
                    let ev = CGEventCreateScrollWheelEvent(
                        std::ptr::null(),
                        K_CG_SCROLL_EVENT_UNIT_PIXEL,
                        2,
                        dy,
                        dx,
                    );
                    if !ev.is_null() {
                        if flags != 0 {
                            CGEventSetFlags(ev, flags);
                        }
                        CGEventPost(K_CG_HID_EVENT_TAP, ev);
                        CFRelease(ev);
                    }
                }
            }
            ComputerAction::Keypress { keys } => {
                post_keypress(keys)?;
            }
            ComputerAction::Type { text } => {
                post_unicode_text(text);
            }
            ComputerAction::Wait {} => {
                thread::sleep(Duration::from_millis(opts.wait_ms));
            }
            ComputerAction::Screenshot {} => {}
        }

        if opts.step_delay_ms > 0
            && !matches!(
                action,
                ComputerAction::Wait {} | ComputerAction::Screenshot {}
            )
        {
            thread::sleep(Duration::from_millis(opts.step_delay_ms));
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        bail!("native input injection is only implemented on macOS (use --dry-run)");
    }

    Ok(summary)
}

pub fn format_action(action: &ComputerAction, mapper: &CoordMapper) -> String {
    match action {
        ComputerAction::Click {
            button, x, y, keys, ..
        } => {
            let (sx, sy) = mapper.to_screen(*x, *y);
            format!(
                "click({button}, img=({x:.0},{y:.0}) -> pt=({sx:.0},{sy:.0}){})",
                fmt_mods(keys.as_deref())
            )
        }
        ComputerAction::DoubleClick { x, y, keys } => {
            let (sx, sy) = mapper.to_screen(*x, *y);
            format!(
                "double_click(img=({x:.0},{y:.0}) -> pt=({sx:.0},{sy:.0}){})",
                fmt_mods(keys.as_deref())
            )
        }
        ComputerAction::Move { x, y, .. } => {
            let (sx, sy) = mapper.to_screen(*x, *y);
            format!("move(img=({x:.0},{y:.0}) -> pt=({sx:.0},{sy:.0}))")
        }
        ComputerAction::Drag { path, .. } => {
            format!("drag({} points)", path.len())
        }
        ComputerAction::Scroll {
            x,
            y,
            scroll_x,
            scroll_y,
            ..
        } => {
            let (sx, sy) = mapper.to_screen(*x, *y);
            format!("scroll(pt=({sx:.0},{sy:.0}), dx={scroll_x:.0}, dy={scroll_y:.0})")
        }
        ComputerAction::Keypress { keys } => format!("keypress({})", keys.join("+")),
        ComputerAction::Type { text } => format!("type({text:?})"),
        ComputerAction::Wait {} => "wait".to_string(),
        ComputerAction::Screenshot {} => "screenshot".to_string(),
    }
}

fn fmt_mods(keys: Option<&[String]>) -> String {
    match keys {
        Some(k) if !k.is_empty() => format!(", mods={}", k.join("+")),
        _ => String::new(),
    }
}

fn map_mouse_button(button: &str) -> (u32, u32, u32) {
    match button.to_lowercase().as_str() {
        "right" => (
            K_CG_EVENT_RIGHT_MOUSE_DOWN,
            K_CG_EVENT_RIGHT_MOUSE_UP,
            K_CG_MOUSE_BUTTON_RIGHT,
        ),
        "wheel" | "middle" => (
            K_CG_EVENT_OTHER_MOUSE_DOWN,
            K_CG_EVENT_OTHER_MOUSE_UP,
            K_CG_MOUSE_BUTTON_CENTER,
        ),
        _ => (
            K_CG_EVENT_LEFT_MOUSE_DOWN,
            K_CG_EVENT_LEFT_MOUSE_UP,
            K_CG_MOUSE_BUTTON_LEFT,
        ),
    }
}

#[cfg(target_os = "macos")]
fn post_mouse(ev_type: u32, x: f64, y: f64, button: u32, flags: u64, click_state: i64) {
    unsafe {
        let ev = CGEventCreateMouseEvent(std::ptr::null(), ev_type, CGPoint { x, y }, button);
        if !ev.is_null() {
            if flags != 0 {
                CGEventSetFlags(ev, flags);
            }
            if click_state > 0 {
                CGEventSetIntegerValueField(ev, K_CG_MOUSE_EVENT_CLICK_STATE, click_state);
            }
            CGEventPost(K_CG_HID_EVENT_TAP, ev);
            CFRelease(ev);
        }
    }
}

#[cfg(target_os = "macos")]
fn post_key(keycode: u16, down: bool, flags: u64) {
    unsafe {
        let ev = CGEventCreateKeyboardEvent(std::ptr::null(), keycode, down);
        if !ev.is_null() {
            CGEventSetFlags(ev, flags);
            CGEventPost(K_CG_HID_EVENT_TAP, ev);
            CFRelease(ev);
        }
    }
}

#[cfg(target_os = "macos")]
fn post_unicode_text(text: &str) {
    let mut utf16_buf = [0_u16; 2];
    for ch in text.chars() {
        if let Some((kc, shift)) = char_to_macos_keycode(ch) {
            let flags = if shift { FLAG_SHIFT } else { 0 };
            let encoded = ch.encode_utf16(&mut utf16_buf);
            unsafe {
                let down = CGEventCreateKeyboardEvent(std::ptr::null(), kc, true);
                if !down.is_null() {
                    CGEventSetFlags(down, flags);
                    if !matches!(ch, '\n' | '\r' | '\t') {
                        CGEventKeyboardSetUnicodeString(down, encoded.len(), encoded.as_ptr());
                    }
                    CGEventPost(K_CG_HID_EVENT_TAP, down);
                    CFRelease(down);
                }
                let up = CGEventCreateKeyboardEvent(std::ptr::null(), kc, false);
                if !up.is_null() {
                    CGEventSetFlags(up, flags);
                    CGEventPost(K_CG_HID_EVENT_TAP, up);
                    CFRelease(up);
                }
            }
            thread::sleep(Duration::from_millis(2));
        } else {
            let encoded = ch.encode_utf16(&mut utf16_buf);
            unsafe {
                let down = CGEventCreateKeyboardEvent(std::ptr::null(), 0, true);
                if !down.is_null() {
                    CGEventKeyboardSetUnicodeString(down, encoded.len(), encoded.as_ptr());
                    CGEventPost(K_CG_HID_EVENT_TAP, down);
                    CFRelease(down);
                }
                let up = CGEventCreateKeyboardEvent(std::ptr::null(), 0, false);
                if !up.is_null() {
                    CGEventKeyboardSetUnicodeString(up, encoded.len(), encoded.as_ptr());
                    CGEventPost(K_CG_HID_EVENT_TAP, up);
                    CFRelease(up);
                }
            }
            thread::sleep(Duration::from_millis(4));
        }
    }
}

pub fn char_to_macos_keycode(ch: char) -> Option<(u16, bool)> {
    let code = match ch {
        'a' => (0x00, false),
        'A' => (0x00, true),
        's' => (0x01, false),
        'S' => (0x01, true),
        'd' => (0x02, false),
        'D' => (0x02, true),
        'f' => (0x03, false),
        'F' => (0x03, true),
        'h' => (0x04, false),
        'H' => (0x04, true),
        'g' => (0x05, false),
        'G' => (0x05, true),
        'z' => (0x06, false),
        'Z' => (0x06, true),
        'x' => (0x07, false),
        'X' => (0x07, true),
        'c' => (0x08, false),
        'C' => (0x08, true),
        'v' => (0x09, false),
        'V' => (0x09, true),
        'b' => (0x0B, false),
        'B' => (0x0B, true),
        'q' => (0x0C, false),
        'Q' => (0x0C, true),
        'w' => (0x0D, false),
        'W' => (0x0D, true),
        'e' => (0x0E, false),
        'E' => (0x0E, true),
        'r' => (0x0F, false),
        'R' => (0x0F, true),
        'y' => (0x10, false),
        'Y' => (0x10, true),
        't' => (0x11, false),
        'T' => (0x11, true),
        '1' => (0x12, false),
        '!' => (0x12, true),
        '2' => (0x13, false),
        '@' => (0x13, true),
        '3' => (0x14, false),
        '#' => (0x14, true),
        '4' => (0x15, false),
        '$' => (0x15, true),
        '6' => (0x16, false),
        '^' => (0x16, true),
        '5' => (0x17, false),
        '%' => (0x17, true),
        '=' => (0x18, false),
        '+' => (0x18, true),
        '9' => (0x19, false),
        '(' => (0x19, true),
        '7' => (0x1A, false),
        '&' => (0x1A, true),
        '-' => (0x1B, false),
        '_' => (0x1B, true),
        '8' => (0x1C, false),
        '*' => (0x1C, true),
        '0' => (0x1D, false),
        ')' => (0x1D, true),
        ']' => (0x1E, false),
        '}' => (0x1E, true),
        'o' => (0x1F, false),
        'O' => (0x1F, true),
        'u' => (0x20, false),
        'U' => (0x20, true),
        '[' => (0x21, false),
        '{' => (0x21, true),
        'i' => (0x22, false),
        'I' => (0x22, true),
        'p' => (0x23, false),
        'P' => (0x23, true),
        '\n' | '\r' => (0x24, false),
        'l' => (0x25, false),
        'L' => (0x25, true),
        'j' => (0x26, false),
        'J' => (0x26, true),
        '\'' => (0x27, false),
        '"' => (0x27, true),
        'k' => (0x28, false),
        'K' => (0x28, true),
        ';' => (0x29, false),
        ':' => (0x29, true),
        '\\' => (0x2A, false),
        '|' => (0x2A, true),
        ',' => (0x2B, false),
        '<' => (0x2B, true),
        '/' => (0x2C, false),
        '?' => (0x2C, true),
        'n' => (0x2D, false),
        'N' => (0x2D, true),
        'm' => (0x2E, false),
        'M' => (0x2E, true),
        '.' => (0x2F, false),
        '>' => (0x2F, true),
        '\t' => (0x30, false),
        ' ' => (0x31, false),
        '`' => (0x32, false),
        '~' => (0x32, true),
        _ => return None,
    };
    Some(code)
}

#[cfg(target_os = "macos")]
fn post_keypress(keys: &[String]) -> Result<()> {
    if keys.is_empty() {
        return Ok(());
    }
    let mut flags = 0_u64;
    let mut main_keys: Vec<u16> = Vec::new();
    for raw in keys {
        if let Some(f) = key_to_modifier_flag(raw) {
            flags |= f;
        } else if let Some((kc, needs_shift)) = key_to_macos_keycode(raw) {
            if needs_shift {
                flags |= FLAG_SHIFT;
            }
            main_keys.push(kc);
        } else {
            bail!("unsupported key name: {raw}");
        }
    }
    if main_keys.is_empty() {
        for raw in keys {
            if let Some((kc, _)) = key_to_macos_keycode(raw) {
                post_key(kc, true, flags);
                thread::sleep(Duration::from_millis(12));
                post_key(kc, false, 0);
            }
        }
        return Ok(());
    }
    for kc in main_keys {
        post_key(kc, true, flags);
        thread::sleep(Duration::from_millis(12));
        post_key(kc, false, flags);
        thread::sleep(Duration::from_millis(10));
    }
    Ok(())
}

pub fn modifier_flags(keys: Option<&[String]>) -> u64 {
    let mut flags = 0_u64;
    if let Some(list) = keys {
        for k in list {
            if let Some(f) = key_to_modifier_flag(k) {
                flags |= f;
            }
        }
    }
    flags
}

fn key_to_modifier_flag(raw: &str) -> Option<u64> {
    match raw.trim().to_uppercase().as_str() {
        "SHIFT" | "LSHIFT" | "RSHIFT" => Some(FLAG_SHIFT),
        "CTRL" | "CONTROL" | "LCTRL" | "RCTRL" => Some(FLAG_CONTROL),
        "ALT" | "OPTION" | "OPT" | "LALT" | "RALT" => Some(FLAG_ALTERNATE),
        "CMD" | "COMMAND" | "META" | "SUPER" | "WIN" | "GUI" => Some(FLAG_COMMAND),
        _ => None,
    }
}

pub fn key_to_macos_keycode(raw: &str) -> Option<(u16, bool)> {
    let upper = raw.trim().to_uppercase();
    let code = match upper.as_str() {
        "A" => (0x00, false),
        "S" => (0x01, false),
        "D" => (0x02, false),
        "F" => (0x03, false),
        "H" => (0x04, false),
        "G" => (0x05, false),
        "Z" => (0x06, false),
        "X" => (0x07, false),
        "C" => (0x08, false),
        "V" => (0x09, false),
        "B" => (0x0B, false),
        "Q" => (0x0C, false),
        "W" => (0x0D, false),
        "E" => (0x0E, false),
        "R" => (0x0F, false),
        "Y" => (0x10, false),
        "T" => (0x11, false),
        "1" => (0x12, false),
        "2" => (0x13, false),
        "3" => (0x14, false),
        "4" => (0x15, false),
        "6" => (0x16, false),
        "5" => (0x17, false),
        "=" | "EQUAL" | "EQUALS" => (0x18, false),
        "+" | "PLUS" => (0x18, true),
        "9" => (0x19, false),
        "7" => (0x1A, false),
        "-" | "MINUS" => (0x1B, false),
        "_" => (0x1B, true),
        "8" => (0x1C, false),
        "0" => (0x1D, false),
        "]" | "BRACKETRIGHT" => (0x1E, false),
        "O" => (0x1F, false),
        "U" => (0x20, false),
        "[" | "BRACKETLEFT" => (0x21, false),
        "I" => (0x22, false),
        "P" => (0x23, false),
        "ENTER" | "RETURN" => (0x24, false),
        "L" => (0x25, false),
        "J" => (0x26, false),
        "'" | "QUOTE" => (0x27, false),
        "K" => (0x28, false),
        ";" | "SEMICOLON" => (0x29, false),
        "\\" | "BACKSLASH" => (0x2A, false),
        "," | "COMMA" => (0x2B, false),
        "/" | "SLASH" => (0x2C, false),
        "N" => (0x2D, false),
        "M" => (0x2E, false),
        "." | "PERIOD" => (0x2F, false),
        "TAB" => (0x30, false),
        "SPACE" | " " => (0x31, false),
        "`" | "BACKQUOTE" | "GRAVE" => (0x32, false),
        "BACKSPACE" => (0x33, false),
        "ESC" | "ESCAPE" => (0x35, false),
        "CMD" | "COMMAND" | "META" | "SUPER" => (0x37, false),
        "SHIFT" => (0x38, false),
        "CAPSLOCK" | "CAPS_LOCK" => (0x39, false),
        "ALT" | "OPTION" | "OPT" => (0x3A, false),
        "CTRL" | "CONTROL" => (0x3B, false),
        "F5" => (0x60, false),
        "F6" => (0x61, false),
        "F7" => (0x62, false),
        "F3" => (0x63, false),
        "F8" => (0x64, false),
        "F9" => (0x65, false),
        "F11" => (0x67, false),
        "F10" => (0x6D, false),
        "F12" => (0x6F, false),
        "HOME" => (0x73, false),
        "PAGEUP" | "PAGE_UP" => (0x74, false),
        "DELETE" | "FORWARDDELETE" => (0x75, false),
        "F4" => (0x76, false),
        "END" => (0x77, false),
        "F2" => (0x78, false),
        "PAGEDOWN" | "PAGE_DOWN" => (0x79, false),
        "F1" => (0x7A, false),
        "LEFT" | "ARROWLEFT" => (0x7B, false),
        "RIGHT" | "ARROWRIGHT" => (0x7C, false),
        "DOWN" | "ARROWDOWN" => (0x7D, false),
        "UP" | "ARROWUP" => (0x7E, false),
        _ => return None,
    };
    Some(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_common_keys_and_modifiers() {
        assert_eq!(key_to_macos_keycode("ENTER"), Some((0x24, false)));
        assert_eq!(key_to_macos_keycode("ArrowDown"), Some((0x7D, false)));
        assert_eq!(key_to_macos_keycode("c"), Some((0x08, false)));
        assert_eq!(
            modifier_flags(Some(&["CMD".into(), "SHIFT".into()])),
            FLAG_COMMAND | FLAG_SHIFT
        );
    }

    #[test]
    fn detects_destructive_shortcuts() {
        let quit = ComputerAction::Keypress {
            keys: vec!["CMD".into(), "Q".into()],
        };
        assert!(is_potentially_destructive(&quit).is_some());
        let copy = ComputerAction::Keypress {
            keys: vec!["CMD".into(), "C".into()],
        };
        assert!(is_potentially_destructive(&copy).is_none());
    }

    #[test]
    fn maps_ascii_chars_to_virtual_keycodes() {
        assert_eq!(char_to_macos_keycode('g'), Some((0x05, false)));
        assert_eq!(char_to_macos_keycode('G'), Some((0x05, true)));
        assert_eq!(char_to_macos_keycode('-'), Some((0x1B, false)));
        assert_eq!(char_to_macos_keycode('5'), Some((0x17, false)));
        assert_eq!(char_to_macos_keycode(':'), Some((0x29, true)));
        assert_eq!(char_to_macos_keycode('/'), Some((0x2C, false)));
        assert_eq!(char_to_macos_keycode('\n'), Some((0x24, false)));
        assert_eq!(char_to_macos_keycode('🚀'), None);
    }
}
