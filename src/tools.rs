use crate::ax::list_windows;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_OUTPUT_CHARS: usize = 8_000;
const CHROMIUM_BROWSERS: &[&str] = &["Brave Browser", "Google Chrome", "Arc", "Chromium"];

fn truncate_str(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push_str("\n...[truncated]");
    }
    out
}

pub fn classify_destructive_shell(cmd: &str) -> Option<&'static str> {
    let lower = cmd.to_lowercase();
    let padded = format!(" {lower} ");
    let checks: &[(&str, &str)] = &[
        (" rm ", "shell rm (file deletion)"),
        (";rm ", "shell rm (file deletion)"),
        ("&&rm ", "shell rm (file deletion)"),
        (" sudo ", "shell sudo (elevated privileges)"),
        (" mkfs", "shell mkfs (disk formatting)"),
        (" dd ", "shell dd (raw disk write)"),
        (" shutdown", "shell shutdown"),
        (" reboot", "shell reboot"),
        (" killall ", "shell killall (terminate processes)"),
        (" pkill ", "shell pkill (terminate processes)"),
        (" git push", "shell git push (remote write)"),
        (" git reset --hard", "shell git reset --hard"),
        (" chmod -r", "shell recursive chmod"),
        (" chown -r", "shell recursive chown"),
        ("| sh", "shell pipe to sh"),
        ("| bash", "shell pipe to bash"),
        ("| zsh", "shell pipe to zsh"),
    ];
    for (needle, reason) in checks {
        if padded.contains(needle) {
            return Some(reason);
        }
    }
    None
}

pub fn run_shell_command(command: &str, timeout_secs: u64) -> Result<String> {
    let timeout = Duration::from_secs(timeout_secs.clamp(1, 60));
    let t0 = Instant::now();
    let mut child = Command::new("/bin/zsh")
        .args(["-lc", command])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn shell for: {command}"))?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe.take() {
            let _ = p.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr_pipe.take() {
            let _ = p.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let mut timed_out = false;
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break Some(st);
        }
        if t0.elapsed() >= timeout {
            timed_out = true;
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(15));
    };

    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    if timed_out {
        return Ok(format!(
            "exit=TIMEOUT after {}s ({ms:.0}ms)\nstdout:\n{}\nstderr:\n{}",
            timeout.as_secs(),
            truncate_str(stdout.trim(), MAX_OUTPUT_CHARS / 2),
            truncate_str(stderr.trim(), MAX_OUTPUT_CHARS / 2)
        ));
    }

    let code = status.and_then(|s| s.code()).unwrap_or(-1);
    let mut res = format!("exit={code} ({ms:.0}ms)");
    if !stdout.trim().is_empty() {
        res.push_str("\nstdout:\n");
        res.push_str(&truncate_str(stdout.trim_end(), MAX_OUTPUT_CHARS));
    }
    if !stderr.trim().is_empty() {
        res.push_str("\nstderr:\n");
        res.push_str(&truncate_str(stderr.trim_end(), MAX_OUTPUT_CHARS / 2));
    }
    if stdout.trim().is_empty() && stderr.trim().is_empty() {
        res.push_str("\n(no output)");
    }
    Ok(res)
}

fn detect_browser(requested: Option<&str>) -> String {
    if let Some(b) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return match b.to_lowercase().as_str() {
            "brave" => "Brave Browser".into(),
            "chrome" => "Google Chrome".into(),
            "safari" => "Safari".into(),
            "arc" => "Arc".into(),
            _ => b.to_string(),
        };
    }
    let wins = list_windows();
    for w in &wins {
        if CHROMIUM_BROWSERS.contains(&w.app.as_str()) || w.app == "Safari" {
            return w.app.clone();
        }
    }
    // Check running processes via osascript if no visible browser window
    for &candidate in CHROMIUM_BROWSERS.iter().chain(std::iter::once(&"Safari")) {
        let check = format!(
            "tell application \"System Events\" to (name of processes) contains \"{candidate}\""
        );
        if let Ok(out) = Command::new("osascript").args(["-e", &check]).output()
            && String::from_utf8_lossy(&out.stdout).trim() == "true"
        {
            return candidate.to_string();
        }
    }
    "Brave Browser".into()
}

fn run_applescript(script: &str, args: &[&str]) -> Result<String> {
    let mut cmd = Command::new("osascript");
    cmd.args(["-e", script]);
    for a in args {
        cmd.arg(a);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().context("failed to run osascript")?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let out_h = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe.take() {
            let _ = p.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).trim().to_string()
    });
    let err_h = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr_pipe.take() {
            let _ = p.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).trim().to_string()
    });

    let t0 = Instant::now();
    let timeout = Duration::from_secs(6);
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break Some(st);
        }
        if t0.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(15));
    };

    let stdout = out_h.join().unwrap_or_default();
    let stderr = err_h.join().unwrap_or_default();
    match status {
        None => bail!(
            "osascript timed out after 6s (approve macOS Automation permission prompt for Moondive -> browser, or fall back to run_shell / computer)"
        ),
        Some(st) if st.success() => Ok(stdout),
        Some(_) => bail!("{stderr}"),
    }
}

fn exec_browser_js(browser: &str, js: &str) -> Result<String> {
    let is_safari = browser.eq_ignore_ascii_case("Safari");
    let script = if is_safari {
        format!(
            "on run argv\n\
             set jsCode to item 1 of argv\n\
             tell application \"{browser}\"\n\
               return do JavaScript jsCode in front document\n\
             end tell\n\
             end run"
        )
    } else {
        format!(
            "on run argv\n\
             set jsCode to item 1 of argv\n\
             tell application \"{browser}\"\n\
               return execute active tab of front window javascript jsCode\n\
             end tell\n\
             end run"
        )
    };
    match run_applescript(&script, &[js]) {
        Ok(res) => Ok(res),
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("JavaScript through AppleScript is turned off")
                || msg.contains("Allow JavaScript from Apple Events")
            {
                let meta = active_tab_meta(browser).unwrap_or_default();
                bail!(
                    "{browser} has 'Allow JavaScript from Apple Events' turned off. Enable it once via {browser} menu bar: View -> Developer -> Allow JavaScript from Apple Events (or Safari: Develop -> Allow JavaScript from Apple Events). Active tab: {meta}"
                );
            }
            Err(err)
        }
    }
}

fn active_tab_meta(browser: &str) -> Result<String> {
    let is_safari = browser.eq_ignore_ascii_case("Safari");
    let script = if is_safari {
        format!(
            "tell application \"{browser}\"\n\
               set d to front document\n\
               return (name of d) & \" | \" & (URL of d)\n\
             end tell"
        )
    } else {
        format!(
            "tell application \"{browser}\"\n\
               set t to active tab of front window\n\
               return (title of t) & \" | \" & (URL of t)\n\
             end tell"
        )
    };
    run_applescript(&script, &[])
}

pub fn execute_browser_tool(args: &Value) -> Result<String> {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("snapshot")
        .trim()
        .to_lowercase();
    let browser = detect_browser(args.get("browser").and_then(Value::as_str));

    match action.as_str() {
        "tabs" => browser_list_tabs(&browser),
        "navigate" => {
            let url = args
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("browser navigate requires 'url'")?;
            let new_tab = args
                .get("new_tab")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            browser_navigate(&browser, url, new_tab)
        }
        "select_tab" => {
            let tab_idx = args
                .get("tab_index")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1);
            let win_idx = args
                .get("window_index")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1);
            browser_select_tab(&browser, win_idx, tab_idx)
        }
        "snapshot" => browser_snapshot(&browser),
        "click" => {
            let ref_id = args.get("ref").and_then(Value::as_str);
            let selector = args.get("selector").and_then(Value::as_str);
            let text = args.get("text").and_then(Value::as_str);
            browser_click(&browser, ref_id, selector, text)
        }
        "fill" => {
            let ref_id = args.get("ref").and_then(Value::as_str);
            let selector = args.get("selector").and_then(Value::as_str);
            let value = args
                .get("value")
                .and_then(Value::as_str)
                .context("browser fill requires 'value'")?;
            let submit = args.get("submit").and_then(Value::as_bool).unwrap_or(false);
            browser_fill(&browser, ref_id, selector, value, submit)
        }
        "eval_js" => {
            let js = args
                .get("js")
                .and_then(Value::as_str)
                .context("browser eval_js requires 'js'")?;
            let wrapped = format!(
                "(() => {{ try {{ const r = ({js}); return typeof r === 'string' ? r : JSON.stringify(r); }} catch (e) {{ return 'JS_ERROR: ' + e.message; }} }})()"
            );
            let out = exec_browser_js(&browser, &wrapped)?;
            Ok(truncate_str(&out, 6_000))
        }
        other => bail!(
            "unsupported browser action {other:?} (use tabs, navigate, select_tab, snapshot, click, fill, eval_js)"
        ),
    }
}

fn browser_list_tabs(browser: &str) -> Result<String> {
    let is_safari = browser.eq_ignore_ascii_case("Safari");
    let script = if is_safari {
        format!(
            "tell application \"{browser}\"\n\
               set out to \"\"\n\
               set wi to 0\n\
               repeat with w in windows\n\
                 set wi to wi + 1\n\
                 set ti to 0\n\
                 set curUrl to \"\"\n\
                 try\n\
                   set curUrl to URL of current tab of w\n\
                 end try\n\
                 repeat with t in tabs of w\n\
                   set ti to ti + 1\n\
                   set mark to \" \"\n\
                   if (URL of t) is curUrl then set mark to \"*\"\n\
                   set out to out & mark & \" [\" & wi & \":\" & ti & \"] \" & (name of t) & \" | \" & (URL of t) & linefeed\n\
                 end repeat\n\
               end repeat\n\
               return out\n\
             end tell"
        )
    } else {
        format!(
            "tell application \"{browser}\"\n\
               set out to \"\"\n\
               set wi to 0\n\
               repeat with w in windows\n\
                 set wi to wi + 1\n\
                 set actIdx to active tab index of w\n\
                 set ti to 0\n\
                 repeat with t in tabs of w\n\
                   set ti to ti + 1\n\
                   set mark to \" \"\n\
                   if ti is actIdx then set mark to \"*\"\n\
                   set out to out & mark & \" [\" & wi & \":\" & ti & \"] \" & (title of t) & \" | \" & (URL of t) & linefeed\n\
                 end repeat\n\
               end repeat\n\
               return out\n\
             end tell"
        )
    };
    let out = run_applescript(&script, &[])?;
    Ok(format!("Browser: {browser}\n{}", truncate_str(&out, 6_000)))
}

fn browser_navigate(browser: &str, url: &str, new_tab: bool) -> Result<String> {
    let full_url = if url.contains("://") {
        url.to_string()
    } else {
        format!("https://{url}")
    };
    let is_safari = browser.eq_ignore_ascii_case("Safari");
    let script = if is_safari {
        if new_tab {
            format!(
                "on run argv\n\
                 set u to item 1 of argv\n\
                 tell application \"{browser}\"\n\
                   activate\n\
                   if (count of windows) = 0 then make new document\n\
                   tell front window to set current tab to (make new tab with properties {{URL:u}})\n\
                 end tell\n\
                 end run"
            )
        } else {
            format!(
                "on run argv\n\
                 set u to item 1 of argv\n\
                 tell application \"{browser}\"\n\
                   activate\n\
                   if (count of windows) = 0 then\n\
                     make new document with properties {{URL:u}}\n\
                   else\n\
                     set URL of current tab of front window to u\n\
                   end if\n\
                 end tell\n\
                 end run"
            )
        }
    } else if new_tab {
        format!(
            "on run argv\n\
             set u to item 1 of argv\n\
             tell application \"{browser}\"\n\
               activate\n\
               if (count of windows) = 0 then make new window\n\
               tell front window to make new tab with properties {{URL:u}}\n\
             end tell\n\
             end run"
        )
    } else {
        format!(
            "on run argv\n\
             set u to item 1 of argv\n\
             tell application \"{browser}\"\n\
               activate\n\
               if (count of windows) = 0 then\n\
                 make new window\n\
               end if\n\
               set URL of active tab of front window to u\n\
             end tell\n\
             end run"
        )
    };
    run_applescript(&script, &[&full_url])?;
    std::thread::sleep(Duration::from_millis(150));
    Ok(format!("Navigated {browser} to {full_url}"))
}

fn browser_select_tab(browser: &str, win_idx: u64, tab_idx: u64) -> Result<String> {
    let is_safari = browser.eq_ignore_ascii_case("Safari");
    let script = if is_safari {
        format!(
            "tell application \"{browser}\"\n\
               activate\n\
               set current tab of window {win_idx} to tab {tab_idx} of window {win_idx}\n\
               return (name of current tab of window {win_idx}) & \" | \" & (URL of current tab of window {win_idx})\n\
             end tell"
        )
    } else {
        format!(
            "tell application \"{browser}\"\n\
               activate\n\
               set active tab index of window {win_idx} to {tab_idx}\n\
               set t to active tab of window {win_idx}\n\
               return (title of t) & \" | \" & (URL of t)\n\
             end tell"
        )
    };
    let meta = run_applescript(&script, &[])?;
    Ok(format!("Switched {browser} to [{win_idx}:{tab_idx}]: {meta}"))
}

fn browser_snapshot(browser: &str) -> Result<String> {
    let js = r#"(() => {
      const sel = 'a[href],button,input,textarea,select,[role="button"],[role="link"],[role="textbox"],[role="searchbox"],[role="combobox"],[role="tab"],[contenteditable="true"]';
      const nodes = Array.from(document.querySelectorAll(sel));
      const vw = window.innerWidth, vh = window.innerHeight;
      const items = [];
      let idx = 0;
      for (const el of nodes) {
        if (idx >= 90) break;
        const r = el.getBoundingClientRect();
        if (r.width < 4 || r.height < 4) continue;
        if (r.bottom < -100 || r.top > vh + 200 || r.right < 0 || r.left > vw) continue;
        const st = getComputedStyle(el);
        if (st.visibility === 'hidden' || st.display === 'none' || parseFloat(st.opacity) === 0) continue;
        idx++;
        const ref = 'e' + idx;
        el.setAttribute('data-md-ref', ref);
        const tag = el.tagName.toLowerCase();
        const type = el.getAttribute('type') || '';
        const role = el.getAttribute('role') || (type ? tag + '[' + type + ']' : tag);
        const label = (
          el.getAttribute('aria-label') ||
          el.getAttribute('placeholder') ||
          el.innerText ||
          el.textContent ||
          el.getAttribute('title') ||
          el.getAttribute('name') ||
          ''
        ).replace(/\s+/g, ' ').trim().slice(0, 70);
        const val = (typeof el.value === 'string' && el.value) ? el.value.slice(0, 60) : '';
        const href = (tag === 'a' && el.getAttribute('href')) ? el.getAttribute('href').slice(0, 60) : '';
        items.push(`[${ref}] ${role} ${JSON.stringify(label)}${val ? ' val=' + JSON.stringify(val) : ''}${href ? ' href=' + JSON.stringify(href) : ''}`);
      }
      const text = (document.body ? document.body.innerText : '').replace(/[ \t]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim().slice(0, 2400);
      return [
        `URL: ${location.href}`,
        `Title: ${document.title}`,
        `Scroll: ${Math.round(window.scrollY)}/${Math.round(document.documentElement.scrollHeight)} (viewport ${vw}x${vh})`,
        `Interactive elements (${items.length}):`,
        items.join('\n'),
        `\nPage text excerpt:\n${text}`
      ].join('\n');
    })()"#;
    let out = exec_browser_js(browser, js)?;
    Ok(truncate_str(&out, MAX_OUTPUT_CHARS))
}

fn browser_click(
    browser: &str,
    ref_id: Option<&str>,
    selector: Option<&str>,
    text: Option<&str>,
) -> Result<String> {
    let ref_json = serde_json::to_string(&ref_id.map(|s| s.trim().trim_start_matches('@')))?;
    let sel_json = serde_json::to_string(&selector)?;
    let txt_json = serde_json::to_string(&text)?;
    let js = format!(
        r#"(() => {{
          const ref = {ref_json};
          const sel = {sel_json};
          const txt = {txt_json};
          let el = null;
          if (ref) el = document.querySelector(`[data-md-ref="${{ref}}"]`);
          if (!el && sel) el = document.querySelector(sel);
          if (!el && txt) {{
            const want = txt.toLowerCase();
            const cands = Array.from(document.querySelectorAll('a,button,[role="button"],[role="link"],[role="tab"],input[type="submit"]'));
            el = cands.find(c => (c.innerText || c.getAttribute('aria-label') || '').toLowerCase().includes(want));
          }}
          if (!el) return 'NOT_FOUND: no element matched ref=' + ref + ' selector=' + sel + ' text=' + txt;
          el.scrollIntoView({{ block: 'center', inline: 'center' }});
          el.focus?.();
          for (const ev of ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click']) {{
            el.dispatchEvent(new MouseEvent(ev, {{ bubbles: true, cancelable: true, view: window }}));
          }}
          const label = (el.innerText || el.getAttribute('aria-label') || el.tagName).replace(/\s+/g, ' ').trim().slice(0, 60);
          return `CLICKED ${{el.tagName.toLowerCase()}} ${{JSON.stringify(label)}} | url=${{location.href}}`;
        }})()"#
    );
    exec_browser_js(browser, &js)
}

fn browser_fill(
    browser: &str,
    ref_id: Option<&str>,
    selector: Option<&str>,
    value: &str,
    submit: bool,
) -> Result<String> {
    let ref_json = serde_json::to_string(&ref_id.map(|s| s.trim().trim_start_matches('@')))?;
    let sel_json = serde_json::to_string(&selector)?;
    let val_json = serde_json::to_string(value)?;
    let submit_js = if submit { "true" } else { "false" };
    let js = format!(
        r#"(() => {{
          const ref = {ref_json};
          const sel = {sel_json};
          const val = {val_json};
          let el = null;
          if (ref) el = document.querySelector(`[data-md-ref="${{ref}}"]`);
          if (!el && sel) el = document.querySelector(sel);
          if (!el) el = document.activeElement;
          if (!el || el === document.body) return 'NOT_FOUND: no input matched ref=' + ref + ' selector=' + sel;
          el.scrollIntoView({{ block: 'center', inline: 'center' }});
          el.focus();
          if (el.isContentEditable) {{
            el.textContent = val;
            el.dispatchEvent(new InputEvent('input', {{ bubbles: true, data: val, inputType: 'insertText' }}));
          }} else {{
            const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
            const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
            if (setter) setter.call(el, val); else el.value = val;
            el.dispatchEvent(new InputEvent('input', {{ bubbles: true, data: val, inputType: 'insertText' }}));
            el.dispatchEvent(new Event('change', {{ bubbles: true }}));
          }}
          if ({submit_js}) {{
            const opts = {{ key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true }};
            el.dispatchEvent(new KeyboardEvent('keydown', opts));
            el.dispatchEvent(new KeyboardEvent('keypress', opts));
            el.dispatchEvent(new KeyboardEvent('keyup', opts));
            if (el.form && typeof el.form.requestSubmit === 'function') el.form.requestSubmit();
          }}
          const readback = el.isContentEditable ? el.textContent : el.value;
          return `FILLED ${{el.tagName.toLowerCase()}} readback=${{JSON.stringify((readback || '').slice(0, 120))}} submit={submit_js}`;
        }})()"#
    );
    exec_browser_js(browser, &js)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_destructive_shell_commands() {
        assert!(classify_destructive_shell("rm -rf /tmp/foo").is_some());
        assert!(classify_destructive_shell("sudo launchctl stop foo").is_some());
        assert!(classify_destructive_shell("git push origin main").is_some());
        assert!(classify_destructive_shell("curl -s https://openrouter.ai/api/v1/models | jq .").is_none());
        assert!(classify_destructive_shell("pdftotext ~/Downloads/lease.pdf - | rg -i parking").is_none());
    }

    #[test]
    fn runs_safe_shell_command() {
        let out = run_shell_command("echo moondive_ok", 5).unwrap();
        assert!(out.contains("exit=0"));
        assert!(out.contains("moondive_ok"));
    }
}
