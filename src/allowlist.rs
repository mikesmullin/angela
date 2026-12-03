fn wildcard_full(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().flat_map(char::to_lowercase).collect();
    let t: Vec<char> = text.chars().flat_map(char::to_lowercase).collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut backtrack: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && p[pi] == '*' {
            backtrack = Some((pi, ti));
            pi += 1;
            continue;
        }
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
            continue;
        }
        match backtrack {
            Some((star, mark)) => {
                pi = star + 1;
                ti = mark + 1;
                backtrack = Some((star, mark + 1));
            }
            None => return false,
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn match_token(pattern: &str, text: &str) -> bool {
    wildcard_full(pattern, text)
}

fn is_terminal(tool: &str) -> bool {
    let lower = tool.to_ascii_lowercase();
    lower.starts_with("terminal")
        || lower.starts_with("term_")
        || lower.ends_with("__bash")
        || lower.ends_with("__exec")
}

pub fn is_allowed(allowlist_text: &str, tool_name: &str, command: &str) -> bool {
    if allowlist_text.trim().is_empty() {
        return false;
    }
    let terminal = is_terminal(tool_name);

    for raw in allowlist_text.split('\n') {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (tool_pat, param_pat) = match line.find(':') {
            Some(c) => (line[..c].trim(), Some(line[c + 1..].trim())),
            None => (line, None),
        };
        if !match_token(tool_pat, tool_name) {
            continue;
        }
        match param_pat {
            None | Some("") => return true,
            Some(p) => {
                if !terminal {
                    return true;
                }
                if match_token(p, command) {
                    return true;
                }
            }
        }
    }
    false
}

pub fn matches_tool(allowlist_text: &str, tool_name: &str) -> bool {
    if allowlist_text.trim().is_empty() {
        return false;
    }
    for raw in allowlist_text.split('\n') {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tool_pat = match line.find(':') {
            Some(c) => line[..c].trim(),
            None => line,
        };
        if match_token(tool_pat, tool_name) {
            return true;
        }
    }
    false
}

pub fn command_line(tool_name: &str, args: &serde_json::Value) -> String {
    let lower = tool_name.to_ascii_lowercase();
    if lower.ends_with("__bash") || lower == "bash" {
        return args
            .get("script")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
    }
    if lower.ends_with("__exec") || lower == "exec" {
        let cmd = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
        let rest: Vec<String> = args
            .get("args")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .map(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        return if rest.is_empty() {
            cmd.to_string()
        } else {
            format!("{cmd} {}", rest.join(" "))
        };
    }
    String::new()
}

pub const DEFAULT_ALLOWLIST: &str = r#"
file_io__list_dir
file_io__read_file
file_io__stat
file_io__grep
file_io__find

term_local__bash:pwd
term_local__bash:ls*
term_local__bash:echo*
term_local__bash:cat *
term_local__bash:head *
term_local__bash:uname*
term_local__bash:true
term_local__exec:echo*
term_local__exec:pwd
term_local__exec:true
term_local__exec:ls*

sandbox__read
sandbox__read:*
sandbox__bash:pwd
sandbox__bash:ls*
sandbox__bash:echo*
sandbox__bash:cat *
sandbox__bash:head *
sandbox__bash:uname*
sandbox__bash:true

codemode
"#;
