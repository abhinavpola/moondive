use crate::capture::CoordMapper;
use std::ffi::c_void;

#[derive(Debug, Clone)]
pub struct AxNode {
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

impl UiSnapshot {
    pub fn format_compact(&self) -> String {
        let mut out = format!(
            "Focused app: {} | Window: {}\nInteractive elements (image px coordinates, center=(cx,cy)):\n",
            self.app_name, self.window_title
        );
        if self.nodes.is_empty() {
            out.push_str("(no accessible UI elements found — use screenshot or inspect_crop)\n");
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
                "- [{}] {:?}{} center=({},{}) rect=({},{},{}x{})\n",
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
        fn AXValueGetTypeID() -> CFTypeID;
        fn AXValueGetValue(value: CFTypeRef, value_type: i32, out_ptr: *mut c_void) -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> CFArrayRef;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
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
    const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1 << 0;
    const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;

    fn frontmost_window_owner() -> Option<(i32, String)> {
        let list = CfOwned(unsafe {
            CGWindowListCopyWindowInfo(
                K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
                0,
            )
        });
        if list.0.is_null() {
            return None;
        }
        let k_layer = cf_str("kCGWindowLayer");
        let k_pid = cf_str("kCGWindowOwnerPID");
        let k_owner = cf_str("kCGWindowOwnerName");
        let count = unsafe { CFArrayGetCount(list.0) };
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
            if !pid_val.is_null()
                && unsafe {
                    CFNumberGetValue(pid_val, K_CF_NUMBER_SINT32, (&mut pid as *mut i32).cast())
                }
                && pid > 0
            {
                let name = unsafe { CFDictionaryGetValue(dict, k_owner.0) };
                let owner = cf_to_string(name).unwrap_or_else(|| "Unknown".into());
                return Some((pid, owner));
            }
        }
        None
    }

    struct CfOwned(CFTypeRef);
    impl Drop for CfOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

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
    ) {
        if out.len() >= max_nodes || depth > max_depth {
            return;
        }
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
            && (!label.is_empty() || matches!(role.as_str(), "AXTextField" | "AXTextArea" | "AXSearchField"))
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
            out.push(AxNode {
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
                    let count = CFArrayGetCount(children.0).min(80);
                    for i in 0..count {
                        if out.len() >= max_nodes {
                            break;
                        }
                        let child = CFArrayGetValueAtIndex(children.0, i);
                        if !child.is_null() {
                            walk(child, depth + 1, max_depth, max_nodes, mapper, out);
                        }
                    }
                }
            }
        }
    }

    pub fn inspect_focused_ui(mapper: CoordMapper, max_nodes: usize) -> UiSnapshot {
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

        let app_name = attr_string(app.0, "AXTitle").unwrap_or(fallback_name);
        let root = copy_attr(app.0, "AXFocusedWindow")
            .or_else(|| copy_attr(app.0, "AXMainWindow"))
            .unwrap_or(app);
        let window_title = attr_string(root.0, "AXTitle").unwrap_or_default();

        let mut nodes = Vec::new();
        walk(root.0, 0, 7, max_nodes.clamp(10, 200), mapper, &mut nodes);
        UiSnapshot {
            app_name,
            window_title,
            nodes,
        }
    }
}

#[cfg(target_os = "macos")]
pub fn inspect_focused_ui(mapper: CoordMapper, max_nodes: usize) -> UiSnapshot {
    imp::inspect_focused_ui(mapper, max_nodes)
}

#[cfg(not(target_os = "macos"))]
pub fn inspect_focused_ui(_mapper: CoordMapper, _max_nodes: usize) -> UiSnapshot {
    UiSnapshot {
        app_name: "Unsupported".into(),
        window_title: String::new(),
        nodes: Vec::new(),
    }
}
