use crate::capture::CoordMapper;
use anyhow::{Result, bail};
use std::collections::HashMap;
use std::ffi::c_void;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct AxNode {
    pub ref_id: String,
    pub role: String,
    pub label: String,
    pub value: Option<String>,
    pub img_x: i32,
    pub img_y: i32,
    pub img_w: i32,
    pub img_h: i32,
}

#[derive(Debug, Clone)]
pub struct UiSnapshot {
    pub app_name: String,
    pub window_title: String,
    pub nodes: Vec<AxNode>,
}

#[derive(Debug, Clone)]
pub struct WindowInfo {
    pub pid: i32,
    pub app: String,
    pub title: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl UiSnapshot {
    pub fn format_compact(&self) -> String {
        let mut out = format!(
            "Focused app: {} | Window: {}\nInteractive elements (use ref with ax_ui press/set_value, or center=(cx,cy) with computer):\n",
            self.app_name, self.window_title
        );
        if self.nodes.is_empty() {
            out.push_str("(no accessible UI elements found — try `browser` for web apps, or screenshot / inspect_crop)\n");
            return out;
        }
        for n in &self.nodes {
            let cx = n.img_x + n.img_w / 2;
            let cy = n.img_y + n.img_h / 2;
            let val_part = match &n.value {
                Some(v) if !v.is_empty() && v != &n.label => format!(" val={:?}", truncate(v, 48)),
                _ => String::new(),
            };
            out.push_str(&format!(
                "- [{}] {} {:?}{} center=({},{}) rect=({},{},{}x{})\n",
                n.ref_id,
                n.role,
                truncate(&n.label, 64),
                val_part,
                cx,
                cy,
                n.img_x,
                n.img_y,
                n.img_w,
                n.img_h
            ));
        }
        out
    }
}

pub fn format_windows(windows: &[WindowInfo]) -> String {
    if windows.is_empty() {
        return "No visible application windows found.".into();
    }
    let mut out = String::from("Visible macOS windows (front-to-back):\n");
    for (idx, w) in windows.iter().enumerate() {
        let front = if idx == 0 { " [FRONT]" } else { "" };
        out.push_str(&format!(
            "- {}{} | title={:?} | pid={} | bounds=({},{},{}x{})\n",
            w.app,
            front,
            truncate(&w.title, 72),
            w.pid,
            w.x,
            w.y,
            w.w,
            w.h
        ));
    }
    out
}

fn truncate(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push('…');
    }
    out
}

#[cfg(target_os = "macos")]
mod imp {
    use super::*;

    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFArrayRef = *const c_void;
    type AXUIElementRef = *const c_void;
    type CFTypeID = usize;

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_AX_VALUE_CGPOINT: i32 = 1;
    const K_AX_VALUE_CGSIZE: i32 = 2;

    #[repr(C)]
    #[derive(Default)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn AXUIElementCreateSystemWide() -> AXUIElementRef;
        fn AXUIElementCreateApplication(pid: i32) -> AXUIElementRef;
        fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> i32;
        fn AXUIElementSetAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: CFTypeRef,
        ) -> i32;
        fn AXUIElementPerformAction(element: AXUIElementRef, action: CFStringRef) -> i32;
        fn AXValueGetTypeID() -> CFTypeID;
        fn AXValueGetValue(value: CFTypeRef, value_type: i32, out_ptr: *mut c_void) -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> CFArrayRef;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFBooleanTrue: CFTypeRef;
        fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
        fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;
        fn CFStringGetTypeID() -> CFTypeID;
        fn CFArrayGetTypeID() -> CFTypeID;
        fn CFDictionaryGetValue(dict: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
        fn CFNumberGetValue(num: CFTypeRef, the_type: i32, value_ptr: *mut c_void) -> bool;
        fn CFStringCreateWithBytes(
            alloc: *const c_void,
            bytes: *const u8,
            num_bytes: isize,
            encoding: u32,
            is_external: bool,
        ) -> CFStringRef;
        fn CFStringGetLength(the_string: CFStringRef) -> isize;
        fn CFStringGetMaximumSizeForEncoding(length: isize, encoding: u32) -> isize;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut u8,
            buffer_size: isize,
            encoding: u32,
        ) -> bool;
        fn CFArrayGetCount(array: CFArrayRef) -> isize;
        fn CFArrayGetValueAtIndex(array: CFArrayRef, idx: isize) -> CFTypeRef;
    }

    const K_CF_NUMBER_SINT32: i32 = 3;
    const K_CF_NUMBER_FLOAT64: i32 = 6;
    const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1 << 0;
    const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;

    pub struct CfOwned(pub CFTypeRef);

    impl CfOwned {
        fn retain(ptr: CFTypeRef) -> Self {
            if !ptr.is_null() {
                unsafe {
                    CFRetain(ptr);
                }
            }
            Self(ptr)
        }
    }

    impl Drop for CfOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    // Safety: AXUIElementRef objects are thread-safe CoreFoundation handles retained by CfOwned.
    unsafe impl Send for CfOwned {}

    fn cf_str(s: &str) -> CfOwned {
        let ptr = unsafe {
            CFStringCreateWithBytes(
                std::ptr::null(),
                s.as_ptr(),
                s.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
                false,
            )
        };
        CfOwned(ptr)
    }

    fn copy_attr(elem: AXUIElementRef, attr: &str) -> Option<CfOwned> {
        let key = cf_str(attr);
        if key.0.is_null() {
            return None;
        }
        let mut out: CFTypeRef = std::ptr::null();
        let err = unsafe { AXUIElementCopyAttributeValue(elem, key.0, &mut out) };
        if err == 0 && !out.is_null() {
            Some(CfOwned(out))
        } else {
            None
        }
    }

    fn set_bool_attr(elem: AXUIElementRef, attr: &str) -> bool {
        let key = cf_str(attr);
        if key.0.is_null() {
            return false;
        }
        unsafe { AXUIElementSetAttributeValue(elem, key.0, kCFBooleanTrue) == 0 }
    }

    fn set_string_attr(elem: AXUIElementRef, attr: &str, value: &str) -> i32 {
        let key = cf_str(attr);
        let val = cf_str(value);
        if key.0.is_null() || val.0.is_null() {
            return -1;
        }
        unsafe { AXUIElementSetAttributeValue(elem, key.0, val.0) }
    }

    fn perform_action(elem: AXUIElementRef, action: &str) -> i32 {
        let act = cf_str(action);
        if act.0.is_null() {
            return -1;
        }
        unsafe { AXUIElementPerformAction(elem, act.0) }
    }

    fn cf_to_string(val: CFTypeRef) -> Option<String> {
        if val.is_null() {
            return None;
        }
        unsafe {
            if CFGetTypeID(val) != CFStringGetTypeID() {
                return None;
            }
            let len = CFStringGetLength(val);
            let max_size = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
            let mut buf = vec![0_u8; max_size.max(1) as usize];
            if CFStringGetCString(val, buf.as_mut_ptr(), max_size, K_CF_STRING_ENCODING_UTF8) {
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                String::from_utf8(buf[..end].to_vec()).ok()
            } else {
                None
            }
        }
    }

    fn dict_f64(dict: CFTypeRef, key: &str) -> f64 {
        let k = cf_str(key);
        let val = unsafe { CFDictionaryGetValue(dict, k.0) };
        if val.is_null() {
            return 0.0;
        }
        let mut out = 0.0_f64;
        if unsafe { CFNumberGetValue(val, K_CF_NUMBER_FLOAT64, (&mut out as *mut f64).cast()) } {
            out
        } else {
            0.0
        }
    }

    pub fn list_windows() -> Vec<WindowInfo> {
        let list = CfOwned(unsafe {
            CGWindowListCopyWindowInfo(
                K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
                0,
            )
        });
        if list.0.is_null() {
            return Vec::new();
        }
        let k_layer = cf_str("kCGWindowLayer");
        let k_pid = cf_str("kCGWindowOwnerPID");
        let k_owner = cf_str("kCGWindowOwnerName");
        let k_name = cf_str("kCGWindowName");
        let k_bounds = cf_str("kCGWindowBounds");

        let count = unsafe { CFArrayGetCount(list.0) };
        let mut out = Vec::new();
        for i in 0..count {
            let dict = unsafe { CFArrayGetValueAtIndex(list.0, i) };
            if dict.is_null() {
                continue;
            }
            let layer_val = unsafe { CFDictionaryGetValue(dict, k_layer.0) };
            let mut layer = -1_i32;
            if layer_val.is_null()
                || !unsafe {
                    CFNumberGetValue(layer_val, K_CF_NUMBER_SINT32, (&mut layer as *mut i32).cast())
                }
                || layer != 0
            {
                continue;
            }
            let pid_val = unsafe { CFDictionaryGetValue(dict, k_pid.0) };
            let mut pid = 0_i32;
            if pid_val.is_null()
                || !unsafe {
                    CFNumberGetValue(pid_val, K_CF_NUMBER_SINT32, (&mut pid as *mut i32).cast())
                }
                || pid <= 0
            {
                continue;
            }
            let owner = cf_to_string(unsafe { CFDictionaryGetValue(dict, k_owner.0) })
                .unwrap_or_else(|| "Unknown".into());
            if owner == "Window Server" || owner == "MoondiveHUD" {
                continue;
            }
            let title = cf_to_string(unsafe { CFDictionaryGetValue(dict, k_name.0) })
                .unwrap_or_default();
            let bounds = unsafe { CFDictionaryGetValue(dict, k_bounds.0) };
            let (x, y, w, h) = if !bounds.is_null() {
                (
                    dict_f64(bounds, "X").round() as i32,
                    dict_f64(bounds, "Y").round() as i32,
                    dict_f64(bounds, "Width").round() as i32,
                    dict_f64(bounds, "Height").round() as i32,
                )
            } else {
                (0, 0, 0, 0)
            };
            if w < 50 || h < 50 {
                continue;
            }
            out.push(WindowInfo {
                pid,
                app: owner,
                title,
                x,
                y,
                w,
                h,
            });
            if out.len() >= 30 {
                break;
            }
        }
        out
    }

    fn frontmost_window_owner() -> Option<(i32, String)> {
        list_windows().into_iter().next().map(|w| (w.pid, w.app))
    }

    fn attr_string(elem: AXUIElementRef, attr: &str) -> Option<String> {
        let owned = copy_attr(elem, attr)?;
        cf_to_string(owned.0)
    }

    fn attr_frame(elem: AXUIElementRef) -> Option<(f64, f64, f64, f64)> {
        let pos_owned = copy_attr(elem, "AXPosition")?;
        let size_owned = copy_attr(elem, "AXSize")?;
        unsafe {
            let ax_tid = AXValueGetTypeID();
            if CFGetTypeID(pos_owned.0) != ax_tid || CFGetTypeID(size_owned.0) != ax_tid {
                return None;
            }
            let mut pt = CGPoint::default();
            let mut sz = CGSize::default();
            if AXValueGetValue(
                pos_owned.0,
                K_AX_VALUE_CGPOINT,
                (&mut pt as *mut CGPoint).cast(),
            ) && AXValueGetValue(
                size_owned.0,
                K_AX_VALUE_CGSIZE,
                (&mut sz as *mut CGSize).cast(),
            ) {
                Some((pt.x, pt.y, sz.width, sz.height))
            } else {
                None
            }
        }
    }

    fn is_interesting_role(role: &str) -> bool {
        matches!(
            role,
            "AXButton"
                | "AXTextField"
                | "AXTextArea"
                | "AXSearchField"
                | "AXComboBox"
                | "AXCheckBox"
                | "AXRadioButton"
                | "AXPopUpButton"
                | "AXMenuButton"
                | "AXMenuItem"
                | "AXLink"
                | "AXTab"
                | "AXTabGroup"
                | "AXSlider"
                | "AXSwitch"
                | "AXStaticText"
                | "AXCell"
                | "AXRow"
                | "AXToolbar"
        )
    }

    fn walk(
        elem: AXUIElementRef,
        depth: usize,
        max_depth: usize,
        max_nodes: usize,
        mapper: CoordMapper,
        out: &mut Vec<AxNode>,
        registry: Option<&mut HashMap<String, CfOwned>>,
    ) {
        if out.len() >= max_nodes || depth > max_depth {
            return;
        }
        let mut reg = registry;
        let role = attr_string(elem, "AXRole").unwrap_or_default();
        let title = attr_string(elem, "AXTitle").unwrap_or_default();
        let desc = attr_string(elem, "AXDescription").unwrap_or_default();
        let val = attr_string(elem, "AXValue");
        let label = if !title.is_empty() {
            title
        } else if !desc.is_empty() {
            desc
        } else {
            val.clone().unwrap_or_default()
        };

        if is_interesting_role(&role)
            && (!label.is_empty()
                || matches!(
                    role.as_str(),
                    "AXTextField" | "AXTextArea" | "AXSearchField" | "AXComboBox"
                ))
            && let Some((x, y, w, h)) = attr_frame(elem)
            && w >= 4.0
            && h >= 4.0
            && x + w > mapper.display.origin_x
            && y + h > mapper.display.origin_y
            && x < mapper.display.origin_x + mapper.display.width
            && y < mapper.display.origin_y + mapper.display.height
        {
            let (ix, iy) = mapper.to_image(x, y);
            let (ix2, iy2) = mapper.to_image(x + w, y + h);
            let short_role = role.strip_prefix("AX").unwrap_or(&role).to_string();
            let ref_id = format!("e{}", out.len() + 1);
            if let Some(r) = reg.as_deref_mut() {
                r.insert(ref_id.clone(), CfOwned::retain(elem));
            }
            out.push(AxNode {
                ref_id,
                role: short_role,
                label,
                value: val,
                img_x: ix.round() as i32,
                img_y: iy.round() as i32,
                img_w: (ix2 - ix).round().max(1.0) as i32,
                img_h: (iy2 - iy).round().max(1.0) as i32,
            });
        }

        if let Some(children) = copy_attr(elem, "AXChildren") {
            unsafe {
                if CFGetTypeID(children.0) == CFArrayGetTypeID() {
                    let count = CFArrayGetCount(children.0).min(100);
                    for i in 0..count {
                        if out.len() >= max_nodes {
                            break;
                        }
                        let child = CFArrayGetValueAtIndex(children.0, i);
                        if !child.is_null() {
                            walk(
                                child,
                                depth + 1,
                                max_depth,
                                max_nodes,
                                mapper,
                                out,
                                reg.as_deref_mut(),
                            );
                        }
                    }
                }
            }
        }
    }

    pub fn snapshot_with_registry(
        mapper: CoordMapper,
        max_nodes: usize,
        mut registry: Option<&mut HashMap<String, CfOwned>>,
    ) -> UiSnapshot {
        if let Some(r) = registry.as_deref_mut() {
            r.clear();
        }
        let sys = CfOwned(unsafe { AXUIElementCreateSystemWide() });
        let (app, fallback_name) = if !sys.0.is_null()
            && let Some(focused) = copy_attr(sys.0, "AXFocusedApplication")
        {
            (focused, "Unknown".to_string())
        } else if let Some((pid, owner)) = frontmost_window_owner() {
            let elem = CfOwned(unsafe { AXUIElementCreateApplication(pid) });
            if elem.0.is_null() {
                return UiSnapshot {
                    app_name: owner,
                    window_title: String::new(),
                    nodes: Vec::new(),
                };
            }
            (elem, owner)
        } else {
            return UiSnapshot {
                app_name: "Unknown".into(),
                window_title: String::new(),
                nodes: Vec::new(),
            };
        };

        // Enable full AX tree exposure for Chromium & Electron apps (Brave, Chrome, Slack, VS Code).
        let _ = set_bool_attr(app.0, "AXEnhancedUserInterface");

        let app_name = attr_string(app.0, "AXTitle").unwrap_or(fallback_name);
        let root = copy_attr(app.0, "AXFocusedWindow")
            .or_else(|| copy_attr(app.0, "AXMainWindow"))
            .unwrap_or(app);
        let window_title = attr_string(root.0, "AXTitle").unwrap_or_default();

        let mut nodes = Vec::new();
        walk(
            root.0,
            0,
            9,
            max_nodes.clamp(10, 200),
            mapper,
            &mut nodes,
            registry,
        );
        UiSnapshot {
            app_name,
            window_title,
            nodes,
        }
    }

    pub fn press_ref(registry: &HashMap<String, CfOwned>, ref_id: &str) -> Result<String> {
        let key = ref_id.trim().trim_start_matches('@');
        let elem = registry
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("unknown AX ref {ref_id:?} (run ax_ui snapshot first)"))?;
        let role = attr_string(elem.0, "AXRole").unwrap_or_default();
        let label = attr_string(elem.0, "AXTitle")
            .or_else(|| attr_string(elem.0, "AXDescription"))
            .unwrap_or_default();
        let err = perform_action(elem.0, "AXPress");
        if err == 0 {
            return Ok(format!("AXPress succeeded on [{key}] {role} {label:?}"));
        }
        let err2 = perform_action(elem.0, "AXConfirm");
        if err2 == 0 {
            return Ok(format!("AXConfirm succeeded on [{key}] {role} {label:?}"));
        }
        if set_bool_attr(elem.0, "AXFocused") {
            return Ok(format!(
                "Focused [{key}] {role} {label:?} (AXPress unsupported err={err}; use computer click/keypress if needed)"
            ));
        }
        bail!("AXPress failed on [{key}] {role} {label:?} (err={err})")
    }

    pub fn set_value_ref(
        registry: &HashMap<String, CfOwned>,
        ref_id: &str,
        value: &str,
    ) -> Result<String> {
        let key = ref_id.trim().trim_start_matches('@');
        let elem = registry
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("unknown AX ref {ref_id:?} (run ax_ui snapshot first)"))?;
        let _ = set_bool_attr(elem.0, "AXFocused");
        let err = set_string_attr(elem.0, "AXValue", value);
        let readback = attr_string(elem.0, "AXValue").unwrap_or_default();
        if err == 0 {
            Ok(format!(
                "AXSetValue succeeded on [{key}]; readback={:?}",
                truncate(&readback, 120)
            ))
        } else {
            bail!(
                "AXSetValue failed on [{key}] (err={err}, readback={:?}); try `browser` fill or `computer` click+type",
                truncate(&readback, 80)
            )
        }
    }
}

#[derive(Default)]
pub struct AxSession {
    #[cfg(target_os = "macos")]
    registry: HashMap<String, imp::CfOwned>,
}

impl AxSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&mut self, mapper: CoordMapper, max_nodes: usize) -> UiSnapshot {
        #[cfg(target_os = "macos")]
        {
            imp::snapshot_with_registry(mapper, max_nodes, Some(&mut self.registry))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (mapper, max_nodes);
            UiSnapshot {
                app_name: "Unsupported".into(),
                window_title: String::new(),
                nodes: Vec::new(),
            }
        }
    }

    pub fn press(&self, ref_id: &str) -> Result<String> {
        #[cfg(target_os = "macos")]
        {
            imp::press_ref(&self.registry, ref_id)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = ref_id;
            bail!("ax_ui press is only supported on macOS")
        }
    }

    pub fn set_value(&self, ref_id: &str, value: &str) -> Result<String> {
        #[cfg(target_os = "macos")]
        {
            imp::set_value_ref(&self.registry, ref_id, value)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ref_id, value);
            bail!("ax_ui set_value is only supported on macOS")
        }
    }
}

#[cfg(target_os = "macos")]
pub fn inspect_focused_ui(mapper: CoordMapper, max_nodes: usize) -> UiSnapshot {
    imp::snapshot_with_registry(mapper, max_nodes, None)
}

#[cfg(not(target_os = "macos"))]
pub fn inspect_focused_ui(_mapper: CoordMapper, _max_nodes: usize) -> UiSnapshot {
    UiSnapshot {
        app_name: "Unsupported".into(),
        window_title: String::new(),
        nodes: Vec::new(),
    }
}

#[cfg(target_os = "macos")]
pub fn list_windows() -> Vec<WindowInfo> {
    imp::list_windows()
}

#[cfg(not(target_os = "macos"))]
pub fn list_windows() -> Vec<WindowInfo> {
    Vec::new()
}

pub fn focus_app_or_window(target: &str) -> Result<String> {
    let query = target.trim();
    if query.is_empty() {
        bail!("focus target must not be empty");
    }
    let query_lower = query.to_lowercase();
    let windows = list_windows();
    let matched_app = windows
        .iter()
        .find(|w| {
            w.app.to_lowercase().contains(&query_lower)
                || w.title.to_lowercase().contains(&query_lower)
        })
        .map(|w| w.app.clone())
        .unwrap_or_else(|| query.to_string());

    let escaped = matched_app.replace('\\', "\\\\").replace('"', "\\\"");
    let script = format!("tell application \"{escaped}\" to activate");
    let out = Command::new("osascript")
        .args(["-e", &script])
        .output()?;
    if out.status.success() {
        Ok(format!("Focused application {matched_app:?}"))
    } else {
        let open_out = Command::new("open").args(["-a", &matched_app]).output()?;
        if open_out.status.success() {
            Ok(format!("Launched/focused application {matched_app:?}"))
        } else {
            let err = String::from_utf8_lossy(&out.stderr);
            bail!("failed to focus {query:?}: {}", err.trim())
        }
    }
}
