//! Linux desktop integration (zero external crates, zero unsafe):
//! - MPRIS2 D-Bus media player service (`org.mpris.MediaPlayer2.rustymedia`) for hardware
//!   media keys, Waybar/Noctalia widgets, and `playerctl` / `busctl`.
//! - Session D-Bus `org.freedesktop.ScreenSaver` idle inhibit while video is playing
//!   (supported natively by `niri`, GNOME, KDE, and Wayland portals).

#[derive(Debug, Clone)]
pub enum PlatformCmd {
    Play,
    Pause,
    PlayPause,
    Stop,
    Next,
    Previous,
    SeekOffsetSecs(f64),
    SetPositionSecs(f64),
    SetVolume(f32),
    OpenFiles(Vec<std::path::PathBuf>),
    EnqueueFiles(Vec<std::path::PathBuf>),
    Quit,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlaybackSnapshot {
    pub status: &'static str, // "Playing" | "Paused" | "Stopped"
    pub title: String,
    pub art_url: Option<String>,
    pub duration_us: i64,
    pub position_us: i64,
    pub volume: f64,
    pub rate: f64,
    pub can_next: bool,
    pub can_prev: bool,
    pub can_seek: bool,
}

impl Default for PlaybackSnapshot {
    fn default() -> Self {
        Self {
            status: "Stopped",
            title: String::new(),
            art_url: None,
            duration_us: 0,
            position_us: 0,
            volume: 1.0,
            rate: 1.0,
            can_next: false,
            can_prev: false,
            can_seek: false,
        }
    }
}

/// Writes embedded cover art to `$XDG_RUNTIME_DIR/rustymedia-cover.{jpg,png}` for MPRIS2 `mpris:artUrl`.
pub fn write_cover_art_temp(bytes: Option<&[u8]>) -> Option<String> {
    let dir = std::env::var("XDG_RUNTIME_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let jpg_path = dir.join("rustymedia-cover.jpg");
    let png_path = dir.join("rustymedia-cover.png");
    let _ = std::fs::remove_file(&jpg_path);
    let _ = std::fs::remove_file(&png_path);
    let data = bytes?;
    if data.len() < 16 {
        return None;
    }
    let target = if data.starts_with(&[0x89, b'P', b'N', b'G']) {
        png_path
    } else {
        jpg_path
    };
    if std::fs::write(&target, data).is_ok() {
        Some(format!("file://{}", target.display()))
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub use linux_dbus::{PlatformBridge, try_send_to_running_instance};

#[cfg(not(target_os = "linux"))]
pub fn try_send_to_running_instance(_files: &[std::path::PathBuf], _enqueue: bool) -> bool {
    false
}

#[cfg(not(target_os = "linux"))]
pub struct PlatformBridge;

#[cfg(not(target_os = "linux"))]
impl PlatformBridge {
    pub fn start(_wake: impl Fn() + Send + Sync + 'static) -> Self {
        Self
    }
    pub fn poll_commands(&self) -> Vec<PlatformCmd> {
        Vec::new()
    }
    pub fn update_state(&mut self, _snap: PlaybackSnapshot) {}
}

#[cfg(target_os = "linux")]
mod linux_dbus {
    use super::{PlatformCmd, PlaybackSnapshot};
    use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    const MSG_METHOD_CALL: u8 = 1;
    const MSG_METHOD_RETURN: u8 = 2;
    const MSG_ERROR: u8 = 3;
    const MSG_SIGNAL: u8 = 4;

    const HDR_PATH: u8 = 1;
    const HDR_INTERFACE: u8 = 2;
    const HDR_MEMBER: u8 = 3;
    const HDR_ERROR_NAME: u8 = 4;
    const HDR_REPLY_SERIAL: u8 = 5;
    const HDR_DESTINATION: u8 = 6;
    const HDR_SENDER: u8 = 7;
    const HDR_SIGNATURE: u8 = 8;

    const INTROSPECT_XML: &str = r#"<!DOCTYPE node PUBLIC "-//freedesktop//DTD D-BUS Object Introspection 1.0//EN"
"http://www.freedesktop.org/standards/dbus/1.0/introspect.dtd">
<node>
  <interface name="org.freedesktop.DBus.Introspectable">
    <method name="Introspect"><arg name="data" type="s" direction="out"/></method>
  </interface>
  <interface name="org.freedesktop.DBus.Properties">
    <method name="Get"><arg name="interface" type="s" direction="in"/><arg name="prop" type="s" direction="in"/><arg name="value" type="v" direction="out"/></method>
    <method name="Set"><arg name="interface" type="s" direction="in"/><arg name="prop" type="s" direction="in"/><arg name="value" type="v" direction="in"/></method>
    <method name="GetAll"><arg name="interface" type="s" direction="in"/><arg name="props" type="a{sv}" direction="out"/></method>
    <signal name="PropertiesChanged"><arg name="interface" type="s"/><arg name="changed" type="a{sv}"/><arg name="invalidated" type="as"/></signal>
  </interface>
  <interface name="org.mpris.MediaPlayer2">
    <method name="Raise"/>
    <method name="Quit"/>
    <property name="CanQuit" type="b" access="read"/>
    <property name="CanRaise" type="b" access="read"/>
    <property name="HasTrackList" type="b" access="read"/>
    <property name="Identity" type="s" access="read"/>
    <property name="SupportedUriSchemes" type="as" access="read"/>
    <property name="SupportedMimeTypes" type="as" access="read"/>
  </interface>
  <interface name="org.mpris.MediaPlayer2.Player">
    <method name="Next"/>
    <method name="Previous"/>
    <method name="Pause"/>
    <method name="PlayPause"/>
    <method name="Stop"/>
    <method name="Play"/>
    <method name="Seek"><arg name="Offset" type="x" direction="in"/></method>
    <method name="SetPosition"><arg name="TrackId" type="o" direction="in"/><arg name="Position" type="x" direction="in"/></method>
    <property name="PlaybackStatus" type="s" access="read"/>
    <property name="Rate" type="d" access="read"/>
    <property name="Metadata" type="a{sv}" access="read"/>
    <property name="Volume" type="d" access="readwrite"/>
    <property name="Position" type="x" access="read"/>
    <property name="MinimumRate" type="d" access="read"/>
    <property name="MaximumRate" type="d" access="read"/>
    <property name="CanGoNext" type="b" access="read"/>
    <property name="CanGoPrevious" type="b" access="read"/>
    <property name="CanPlay" type="b" access="read"/>
    <property name="CanPause" type="b" access="read"/>
    <property name="CanSeek" type="b" access="read"/>
    <property name="CanControl" type="b" access="read"/>
  </interface>
</node>"#;

    pub struct PlatformBridge {
        cmd_rx: Receiver<PlatformCmd>,
        state: Arc<Mutex<PlaybackSnapshot>>,
        state_dirty: Arc<AtomicBool>,
        shutdown: Arc<AtomicBool>,
        last_sent: PlaybackSnapshot,
        worker: Option<JoinHandle<()>>,
        ipc_worker: Option<JoinHandle<()>>,
        owned_socket: Option<PathBuf>,
    }

    fn ipc_socket_path() -> PathBuf {
        if let Ok(rt) = std::env::var("XDG_RUNTIME_DIR") {
            if !rt.trim().is_empty() {
                return PathBuf::from(rt).join("rustymedia.sock");
            }
        }
        let uid = read_effective_uid().unwrap_or(1000);
        PathBuf::from(format!("/tmp/rustymedia-{uid}.sock"))
    }

    /// Sends files to an already-running `rustymedia` instance over its Unix socket.
    /// Returns `true` if a running instance accepted the request.
    pub fn try_send_to_running_instance(files: &[PathBuf], enqueue: bool) -> bool {
        if files.is_empty() {
            return false;
        }
        let sock = ipc_socket_path();
        let Ok(mut stream) = UnixStream::connect(&sock) else {
            return false;
        };
        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
        let verb = if enqueue { "ENQUEUE" } else { "OPEN" };
        for p in files {
            let abs = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
            let line = format!("{verb}\t{}\n", abs.to_string_lossy());
            if stream.write_all(line.as_bytes()).is_err() {
                return false;
            }
        }
        let _ = stream.flush();
        true
    }

    impl PlatformBridge {
        pub fn start(wake: impl Fn() + Send + Sync + 'static) -> Self {
            let (cmd_tx, cmd_rx) = mpsc::channel();
            let state = Arc::new(Mutex::new(PlaybackSnapshot::default()));
            let state_dirty = Arc::new(AtomicBool::new(false));
            let shutdown = Arc::new(AtomicBool::new(false));

            let w_state = Arc::clone(&state);
            let w_dirty = Arc::clone(&state_dirty);
            let w_shut = Arc::clone(&shutdown);
            let wake_fn: Arc<dyn Fn() + Send + Sync> = Arc::new(wake);
            let w_wake_dbus = Arc::clone(&wake_fn);
            let w_tx_dbus = cmd_tx.clone();

            let worker = thread::Builder::new()
                .name("rustymedia-dbus".into())
                .spawn(move || {
                    if let Err(e) =
                        run_dbus_loop(w_tx_dbus, w_state, w_dirty, w_shut, w_wake_dbus)
                    {
                        log::debug!("Session D-Bus integration inactive: {e}");
                    }
                })
                .ok();

            // Single-instance Unix socket listener
            let sock_path = ipc_socket_path();
            let mut owned_socket = None;
            let mut ipc_worker = None;
            let active_other = UnixStream::connect(&sock_path).is_ok();
            if !active_other {
                let _ = std::fs::remove_file(&sock_path);
                if let Ok(listener) = UnixListener::bind(&sock_path) {
                    let _ = listener.set_nonblocking(true);
                    owned_socket = Some(sock_path);
                    let ipc_shut = Arc::clone(&shutdown);
                    let ipc_wake = Arc::clone(&wake_fn);
                    ipc_worker = thread::Builder::new()
                        .name("rustymedia-ipc".into())
                        .spawn(move || run_ipc_listener(listener, cmd_tx, ipc_shut, ipc_wake))
                        .ok();
                }
            }

            Self {
                cmd_rx,
                state,
                state_dirty,
                shutdown,
                last_sent: PlaybackSnapshot::default(),
                worker,
                ipc_worker,
                owned_socket,
            }
        }

        pub fn poll_commands(&self) -> Vec<PlatformCmd> {
            let mut out = Vec::new();
            while let Ok(cmd) = self.cmd_rx.try_recv() {
                out.push(cmd);
            }
            out
        }

        pub fn update_state(&mut self, snap: PlaybackSnapshot) {
            let meta_changed = snap.status != self.last_sent.status
                || snap.title != self.last_sent.title
                || snap.art_url != self.last_sent.art_url
                || snap.duration_us != self.last_sent.duration_us
                || (snap.volume - self.last_sent.volume).abs() > 0.01
                || snap.can_next != self.last_sent.can_next
                || snap.can_prev != self.last_sent.can_prev
                || snap.can_seek != self.last_sent.can_seek;

            if let Ok(mut st) = self.state.lock() {
                *st = snap.clone();
            }
            if meta_changed {
                self.last_sent = snap;
                self.state_dirty.store(true, Ordering::Relaxed);
            }
        }
    }

    impl Drop for PlatformBridge {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Relaxed);
            if let Some(h) = self.worker.take() {
                let _ = h.join();
            }
            if let Some(h) = self.ipc_worker.take() {
                let _ = h.join();
            }
            if let Some(p) = self.owned_socket.take() {
                let _ = std::fs::remove_file(p);
            }
            let _ = super::write_cover_art_temp(None);
        }
    }

    fn run_ipc_listener(
        listener: UnixListener,
        cmd_tx: Sender<PlatformCmd>,
        shutdown: Arc<AtomicBool>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) {
        while !shutdown.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                    let mut open_paths = Vec::new();
                    let mut enqueue_paths = Vec::new();
                    for line in BufReader::new(stream).lines().map_while(Result::ok) {
                        if let Some(rest) = line.strip_prefix("OPEN\t") {
                            if !rest.is_empty() {
                                open_paths.push(PathBuf::from(rest));
                            }
                        } else if let Some(rest) = line.strip_prefix("ENQUEUE\t") {
                            if !rest.is_empty() {
                                enqueue_paths.push(PathBuf::from(rest));
                            }
                        }
                    }
                    if !open_paths.is_empty() {
                        let _ = cmd_tx.send(PlatformCmd::OpenFiles(open_paths));
                        wake();
                    }
                    if !enqueue_paths.is_empty() {
                        let _ = cmd_tx.send(PlatformCmd::EnqueueFiles(enqueue_paths));
                        wake();
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(60));
                }
                Err(_) => break,
            }
        }
    }

    fn session_bus_path() -> Option<String> {
        if let Ok(addr) = std::env::var("DBUS_SESSION_BUS_ADDRESS") {
            for part in addr.split(';') {
                if let Some(rest) = part.strip_prefix("unix:") {
                    for kv in rest.split(',') {
                        if let Some(p) = kv.strip_prefix("path=") {
                            return Some(p.to_string());
                        }
                    }
                }
            }
        }
        if let Ok(rt) = std::env::var("XDG_RUNTIME_DIR") {
            let p = format!("{rt}/bus");
            if std::path::Path::new(&p).exists() {
                return Some(p);
            }
        }
        None
    }

    fn current_uid_hex() -> String {
        let uid = read_effective_uid().unwrap_or(1000);
        let s = uid.to_string();
        let mut hex = String::with_capacity(s.len() * 2);
        for b in s.bytes() {
            hex.push_str(&format!("{b:02x}"));
        }
        hex
    }

    fn read_effective_uid() -> Option<u32> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Uid:") {
                let mut parts = rest.split_whitespace();
                let _real = parts.next();
                if let Some(eff) = parts.next() {
                    return eff.parse().ok();
                }
            }
        }
        None
    }

    fn run_dbus_loop(
        cmd_tx: Sender<PlatformCmd>,
        state: Arc<Mutex<PlaybackSnapshot>>,
        state_dirty: Arc<AtomicBool>,
        shutdown: Arc<AtomicBool>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> std::io::Result<()> {
        let Some(bus_path) = session_bus_path() else {
            return Err(std::io::Error::new(
                ErrorKind::NotFound,
                "no session D-Bus socket",
            ));
        };
        let mut stream = UnixStream::connect(&bus_path)?;
        stream.set_read_timeout(Some(Duration::from_millis(80)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;

        // 1. D-Bus EXTERNAL SASL auth
        let auth = format!("\0AUTH EXTERNAL {}\r\n", current_uid_hex());
        stream.write_all(auth.as_bytes())?;
        let line = read_crlf_line(&mut stream)?;
        if !line.starts_with("OK ") {
            return Err(std::io::Error::new(
                ErrorKind::PermissionDenied,
                format!("D-Bus auth rejected: {line}"),
            ));
        }
        stream.write_all(b"BEGIN\r\n")?;

        let mut serial: u32 = 1;

        // 2. Hello()
        let hello_msg = build_method_call(
            next_serial(&mut serial),
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "Hello",
            "",
            &[],
        );
        stream.write_all(&hello_msg)?;

        // 3. RequestName("org.mpris.MediaPlayer2.rustymedia", 0)
        let mut req_body = DbusWriter::new();
        req_body.write_string("org.mpris.MediaPlayer2.rustymedia");
        req_body.write_u32(0);
        let req_msg = build_method_call(
            next_serial(&mut serial),
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "RequestName",
            "su",
            &req_body.buf,
        );
        stream.write_all(&req_msg)?;
        log::info!("MPRIS2 D-Bus service registered (org.mpris.MediaPlayer2.rustymedia)");

        let mut inhibit_cookie: Option<u32> = None;
        let mut pending_inhibit_serial: Option<u32> = None;
        let mut last_playing = false;

        while !shutdown.load(Ordering::Relaxed) {
            // Check playback state changes -> update idle inhibit & emit PropertiesChanged
            if state_dirty.swap(false, Ordering::Relaxed) {
                let snap = state.lock().map(|g| g.clone()).unwrap_or_default();
                let playing = snap.status == "Playing";
                if playing != last_playing {
                    last_playing = playing;
                    if playing && inhibit_cookie.is_none() && pending_inhibit_serial.is_none() {
                        let s = next_serial(&mut serial);
                        let mut b = DbusWriter::new();
                        b.write_string("rustymedia");
                        b.write_string("Video playback");
                        let m = build_method_call(
                            s,
                            "org.freedesktop.ScreenSaver",
                            "/org/freedesktop/ScreenSaver",
                            "org.freedesktop.ScreenSaver",
                            "Inhibit",
                            "ss",
                            &b.buf,
                        );
                        if stream.write_all(&m).is_ok() {
                            pending_inhibit_serial = Some(s);
                        }
                    } else if !playing {
                        pending_inhibit_serial = None;
                        if let Some(cookie) = inhibit_cookie.take() {
                            let _ = send_uninhibit(&mut stream, next_serial(&mut serial), cookie);
                        }
                    }
                }
                let sig = build_properties_changed_signal(next_serial(&mut serial), &snap);
                let _ = stream.write_all(&sig);
            }

            // Read incoming D-Bus message (with short timeout)
            let msg = match read_dbus_message(&mut stream) {
                Ok(m) => m,
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                    ) =>
                {
                    continue;
                }
                Err(_) => break,
            };

            if msg.msg_type == MSG_METHOD_RETURN {
                if let Some(ps) = pending_inhibit_serial {
                    if msg.reply_serial == Some(ps) {
                        pending_inhibit_serial = None;
                        let mut r = DbusReader::new(&msg.body, msg.big_endian);
                        if let Some(cookie) = r.read_u32() {
                            if last_playing {
                                inhibit_cookie = Some(cookie);
                                log::debug!("ScreenSaver idle inhibit active (cookie={cookie})");
                            } else {
                                let _ = send_uninhibit(&mut stream, next_serial(&mut serial), cookie);
                            }
                        }
                    }
                }
                continue;
            }
            if msg.msg_type == MSG_ERROR {
                if pending_inhibit_serial.is_some() && msg.reply_serial == pending_inhibit_serial {
                    pending_inhibit_serial = None;
                }
                continue;
            }
            if msg.msg_type != MSG_METHOD_CALL {
                continue;
            }

            let snap = state.lock().map(|g| g.clone()).unwrap_or_default();
            if let Some(reply) =
                handle_method_call(&msg, next_serial(&mut serial), &snap, &cmd_tx, &*wake)
            {
                let _ = stream.write_all(&reply);
            }
        }

        // Release idle inhibit cleanly on exit
        if let Some(cookie) = inhibit_cookie.take() {
            let _ = send_uninhibit(&mut stream, next_serial(&mut serial), cookie);
        }
        Ok(())
    }

    fn send_uninhibit(stream: &mut UnixStream, serial: u32, cookie: u32) -> std::io::Result<()> {
        let mut b = DbusWriter::new();
        b.write_u32(cookie);
        let m = build_method_call(
            serial,
            "org.freedesktop.ScreenSaver",
            "/org/freedesktop/ScreenSaver",
            "org.freedesktop.ScreenSaver",
            "UnInhibit",
            "u",
            &b.buf,
        );
        stream.write_all(&m)
    }

    fn next_serial(serial: &mut u32) -> u32 {
        let s = *serial;
        *serial = serial.wrapping_add(1).max(1);
        s
    }

    fn read_crlf_line(stream: &mut UnixStream) -> std::io::Result<String> {
        let mut buf = Vec::with_capacity(64);
        let mut byte = [0u8; 1];
        loop {
            stream.read_exact(&mut byte)?;
            buf.push(byte[0]);
            if buf.ends_with(b"\r\n") || buf.len() > 1024 {
                break;
            }
        }
        Ok(String::from_utf8_lossy(&buf).trim().to_string())
    }

    // ---- D-Bus Wire Encoder (little-endian) ----

    struct DbusWriter {
        buf: Vec<u8>,
    }

    impl DbusWriter {
        fn new() -> Self {
            Self { buf: Vec::new() }
        }
        fn pad(&mut self, align: usize) {
            let rem = self.buf.len() % align;
            if rem != 0 {
                self.buf.resize(self.buf.len() + (align - rem), 0);
            }
        }
        fn write_u8(&mut self, v: u8) {
            self.buf.push(v);
        }
        fn write_u32(&mut self, v: u32) {
            self.pad(4);
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        fn write_bool(&mut self, v: bool) {
            self.write_u32(u32::from(v));
        }
        fn write_i64(&mut self, v: i64) {
            self.pad(8);
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        fn write_f64(&mut self, v: f64) {
            self.pad(8);
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        fn write_string(&mut self, s: &str) {
            self.write_u32(s.len() as u32);
            self.buf.extend_from_slice(s.as_bytes());
            self.buf.push(0);
        }
        fn write_signature(&mut self, sig: &str) {
            self.write_u8(sig.len() as u8);
            self.buf.extend_from_slice(sig.as_bytes());
            self.buf.push(0);
        }
        fn write_array<F>(&mut self, elem_align: usize, f: F)
        where
            F: FnOnce(&mut Self),
        {
            self.pad(4);
            let len_pos = self.buf.len();
            self.buf.extend_from_slice(&0u32.to_le_bytes());
            self.pad(elem_align);
            let start = self.buf.len();
            f(self);
            let byte_len = (self.buf.len() - start) as u32;
            self.buf[len_pos..len_pos + 4].copy_from_slice(&byte_len.to_le_bytes());
        }
        fn write_variant_str(&mut self, s: &str) {
            self.write_signature("s");
            self.write_string(s);
        }
        fn write_variant_objpath(&mut self, o: &str) {
            self.write_signature("o");
            self.write_string(o);
        }
        fn write_variant_bool(&mut self, v: bool) {
            self.write_signature("b");
            self.write_bool(v);
        }
        fn write_variant_i64(&mut self, v: i64) {
            self.write_signature("x");
            self.write_i64(v);
        }
        fn write_variant_f64(&mut self, v: f64) {
            self.write_signature("d");
            self.write_f64(v);
        }
        fn write_variant_str_array(&mut self, items: &[&str]) {
            self.write_signature("as");
            self.write_array(4, |w| {
                for s in items {
                    w.write_string(s);
                }
            });
        }
        fn write_dict_entry<F>(&mut self, key: &str, f: F)
        where
            F: FnOnce(&mut Self),
        {
            self.pad(8);
            self.write_string(key);
            f(self);
        }
        fn write_metadata_dict(&mut self, snap: &PlaybackSnapshot) {
            self.write_array(8, |w| {
                if snap.status != "Stopped" {
                    w.write_dict_entry("mpris:trackid", |w| {
                        w.write_variant_objpath("/org/mpris/MediaPlayer2/Track/1");
                    });
                    if snap.duration_us > 0 {
                        w.write_dict_entry("mpris:length", |w| {
                            w.write_variant_i64(snap.duration_us);
                        });
                    }
                    if !snap.title.is_empty() {
                        w.write_dict_entry("xesam:title", |w| {
                            w.write_variant_str(&snap.title);
                        });
                    }
                    if let Some(ref art_url) = snap.art_url {
                        w.write_dict_entry("mpris:artUrl", |w| {
                            w.write_variant_str(art_url);
                        });
                    }
                }
            });
        }
        fn write_variant_metadata(&mut self, snap: &PlaybackSnapshot) {
            self.write_signature("a{sv}");
            self.write_metadata_dict(snap);
        }
    }

    fn write_header_field_str(w: &mut DbusWriter, code: u8, sig: &str, val: &str) {
        w.pad(8);
        w.write_u8(code);
        w.write_signature(sig);
        w.write_string(val);
    }

    fn write_header_field_sig(w: &mut DbusWriter, code: u8, val: &str) {
        w.pad(8);
        w.write_u8(code);
        w.write_signature("g");
        w.write_signature(val);
    }

    fn write_header_field_u32(w: &mut DbusWriter, code: u8, val: u32) {
        w.pad(8);
        w.write_u8(code);
        w.write_signature("u");
        w.write_u32(val);
    }

    fn build_message<F>(msg_type: u8, serial: u32, body: &[u8], write_fields: F) -> Vec<u8>
    where
        F: FnOnce(&mut DbusWriter),
    {
        let mut w = DbusWriter::new();
        w.write_u8(b'l'); // little-endian
        w.write_u8(msg_type);
        w.write_u8(0); // flags
        w.write_u8(1); // protocol version
        w.write_u32(body.len() as u32);
        w.write_u32(serial);
        w.write_array(8, write_fields);
        w.pad(8);
        w.buf.extend_from_slice(body);
        w.buf
    }

    fn build_method_call(
        serial: u32,
        dest: &str,
        path: &str,
        iface: &str,
        member: &str,
        sig: &str,
        body: &[u8],
    ) -> Vec<u8> {
        build_message(MSG_METHOD_CALL, serial, body, |w| {
            write_header_field_str(w, HDR_PATH, "o", path);
            write_header_field_str(w, HDR_INTERFACE, "s", iface);
            write_header_field_str(w, HDR_MEMBER, "s", member);
            write_header_field_str(w, HDR_DESTINATION, "s", dest);
            if !sig.is_empty() {
                write_header_field_sig(w, HDR_SIGNATURE, sig);
            }
        })
    }

    fn build_method_return(
        serial: u32,
        reply_serial: u32,
        dest: Option<&str>,
        sig: &str,
        body: &[u8],
    ) -> Vec<u8> {
        build_message(MSG_METHOD_RETURN, serial, body, |w| {
            write_header_field_u32(w, HDR_REPLY_SERIAL, reply_serial);
            if let Some(d) = dest {
                write_header_field_str(w, HDR_DESTINATION, "s", d);
            }
            if !sig.is_empty() {
                write_header_field_sig(w, HDR_SIGNATURE, sig);
            }
        })
    }

    fn build_error_reply(
        serial: u32,
        reply_serial: u32,
        dest: Option<&str>,
        err_name: &str,
        msg: &str,
    ) -> Vec<u8> {
        let mut b = DbusWriter::new();
        b.write_string(msg);
        build_message(MSG_ERROR, serial, &b.buf, |w| {
            write_header_field_str(w, HDR_ERROR_NAME, "s", err_name);
            write_header_field_u32(w, HDR_REPLY_SERIAL, reply_serial);
            if let Some(d) = dest {
                write_header_field_str(w, HDR_DESTINATION, "s", d);
            }
            write_header_field_sig(w, HDR_SIGNATURE, "s");
        })
    }

    fn build_properties_changed_signal(serial: u32, snap: &PlaybackSnapshot) -> Vec<u8> {
        let mut b = DbusWriter::new();
        b.write_string("org.mpris.MediaPlayer2.Player");
        b.write_array(8, |w| {
            w.write_dict_entry("PlaybackStatus", |w| w.write_variant_str(snap.status));
            w.write_dict_entry("Metadata", |w| w.write_variant_metadata(snap));
            w.write_dict_entry("Volume", |w| w.write_variant_f64(snap.volume));
            w.write_dict_entry("CanGoNext", |w| w.write_variant_bool(snap.can_next));
            w.write_dict_entry("CanGoPrevious", |w| w.write_variant_bool(snap.can_prev));
            w.write_dict_entry("CanPlay", |w| w.write_variant_bool(true));
            w.write_dict_entry("CanPause", |w| w.write_variant_bool(true));
            w.write_dict_entry("CanSeek", |w| w.write_variant_bool(snap.can_seek));
        });
        // invalidated_properties: empty as
        b.write_array(4, |_| {});
        build_message(MSG_SIGNAL, serial, &b.buf, |w| {
            write_header_field_str(w, HDR_PATH, "o", "/org/mpris/MediaPlayer2");
            write_header_field_str(w, HDR_INTERFACE, "s", "org.freedesktop.DBus.Properties");
            write_header_field_str(w, HDR_MEMBER, "s", "PropertiesChanged");
            write_header_field_sig(w, HDR_SIGNATURE, "sa{sv}as");
        })
    }

    // ---- D-Bus Wire Decoder ----

    struct DbusReader<'a> {
        data: &'a [u8],
        pos: usize,
        be: bool,
    }

    impl<'a> DbusReader<'a> {
        fn new(data: &'a [u8], be: bool) -> Self {
            Self { data, pos: 0, be }
        }
        fn align(&mut self, a: usize) {
            let rem = self.pos % a;
            if rem != 0 {
                self.pos = (self.pos + (a - rem)).min(self.data.len());
            }
        }
        fn read_u8(&mut self) -> Option<u8> {
            let b = *self.data.get(self.pos)?;
            self.pos += 1;
            Some(b)
        }
        fn read_u32(&mut self) -> Option<u32> {
            self.align(4);
            let s = self.data.get(self.pos..self.pos + 4)?;
            self.pos += 4;
            let arr = [s[0], s[1], s[2], s[3]];
            Some(if self.be {
                u32::from_be_bytes(arr)
            } else {
                u32::from_le_bytes(arr)
            })
        }
        fn read_i64(&mut self) -> Option<i64> {
            self.align(8);
            let s = self.data.get(self.pos..self.pos + 8)?;
            self.pos += 8;
            let arr = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
            Some(if self.be {
                i64::from_be_bytes(arr)
            } else {
                i64::from_le_bytes(arr)
            })
        }
        fn read_f64(&mut self) -> Option<f64> {
            self.align(8);
            let s = self.data.get(self.pos..self.pos + 8)?;
            self.pos += 8;
            let arr = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
            Some(if self.be {
                f64::from_be_bytes(arr)
            } else {
                f64::from_le_bytes(arr)
            })
        }
        fn read_string(&mut self) -> Option<String> {
            let len = self.read_u32()? as usize;
            let s = self.data.get(self.pos..self.pos + len)?;
            self.pos += len + 1; // NUL
            Some(String::from_utf8_lossy(s).into_owned())
        }
        fn read_signature(&mut self) -> Option<String> {
            let len = self.read_u8()? as usize;
            let s = self.data.get(self.pos..self.pos + len)?;
            self.pos += len + 1; // NUL
            Some(String::from_utf8_lossy(s).into_owned())
        }
    }

    struct IncomingMsg {
        big_endian: bool,
        msg_type: u8,
        serial: u32,
        path: Option<String>,
        interface: Option<String>,
        member: Option<String>,
        sender: Option<String>,
        reply_serial: Option<u32>,
        body: Vec<u8>,
    }

    fn read_dbus_message(stream: &mut UnixStream) -> std::io::Result<IncomingMsg> {
        let mut fixed = [0u8; 16];
        stream.read_exact(&mut fixed)?;
        let be = fixed[0] == b'B';
        let msg_type = fixed[1];
        let u32_at = |off: usize| -> u32 {
            let a = [fixed[off], fixed[off + 1], fixed[off + 2], fixed[off + 3]];
            if be { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) }
        };
        let body_len = u32_at(4) as usize;
        let serial = u32_at(8);
        let fields_len = u32_at(12) as usize;

        let pad_after_fields = (8 - (fields_len % 8)) % 8;
        if fields_len > (1 << 20) || body_len > (16 << 20) {
            return Err(std::io::Error::new(ErrorKind::InvalidData, "oversized D-Bus msg"));
        }
        let mut fields_buf = vec![0u8; fields_len + pad_after_fields];
        stream.read_exact(&mut fields_buf)?;
        let mut body = vec![0u8; body_len];
        if body_len > 0 {
            stream.read_exact(&mut body)?;
        }

        let mut path = None;
        let mut interface = None;
        let mut member = None;
        let mut sender = None;
        let mut reply_serial = None;

        let mut r = DbusReader::new(&fields_buf[..fields_len], be);
        while r.pos < fields_len {
            r.align(8);
            if r.pos >= fields_len {
                break;
            }
            let Some(code) = r.read_u8() else { break };
            let Some(sig) = r.read_signature() else { break };
            match (code, sig.as_str()) {
                (HDR_PATH, "o") => path = r.read_string(),
                (HDR_INTERFACE, "s") => interface = r.read_string(),
                (HDR_MEMBER, "s") => member = r.read_string(),
                (HDR_SENDER, "s") => sender = r.read_string(),
                (HDR_REPLY_SERIAL, "u") => reply_serial = r.read_u32(),
                (_, "s") | (_, "o") => {
                    let _ = r.read_string();
                }
                (_, "g") => {
                    let _ = r.read_signature();
                }
                (_, "u") => {
                    let _ = r.read_u32();
                }
                _ => break,
            }
        }

        Ok(IncomingMsg {
            big_endian: be,
            msg_type,
            serial,
            path,
            interface,
            member,
            sender,
            reply_serial,
            body,
        })
    }

    fn handle_method_call(
        msg: &IncomingMsg,
        reply_serial_out: u32,
        snap: &PlaybackSnapshot,
        cmd_tx: &Sender<PlatformCmd>,
        wake: &(dyn Fn() + Send + Sync),
    ) -> Option<Vec<u8>> {
        let dest = msg.sender.as_deref();
        let iface = msg.interface.as_deref().unwrap_or("");
        let member = msg.member.as_deref().unwrap_or("");
        let _path = msg.path.as_deref().unwrap_or("");
        let send_cmd = |cmd: PlatformCmd| {
            log::debug!("MPRIS2 dispatching {cmd:?}");
            let _ = cmd_tx.send(cmd);
            wake();
        };

        match (iface, member) {
            ("org.freedesktop.DBus.Introspectable", "Introspect") => {
                let mut b = DbusWriter::new();
                b.write_string(INTROSPECT_XML);
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "s",
                    &b.buf,
                ))
            }
            ("org.freedesktop.DBus.Peer", "Ping") => Some(build_method_return(
                reply_serial_out,
                msg.serial,
                dest,
                "",
                &[],
            )),
            ("org.freedesktop.DBus.Properties", "Get") => {
                let mut r = DbusReader::new(&msg.body, msg.big_endian);
                let target_iface = r.read_string().unwrap_or_default();
                let prop = r.read_string().unwrap_or_default();
                let mut b = DbusWriter::new();
                if write_property_variant(&mut b, &target_iface, &prop, snap) {
                    Some(build_method_return(
                        reply_serial_out,
                        msg.serial,
                        dest,
                        "v",
                        &b.buf,
                    ))
                } else {
                    Some(build_error_reply(
                        reply_serial_out,
                        msg.serial,
                        dest,
                        "org.freedesktop.DBus.Error.InvalidArgs",
                        "Unknown property",
                    ))
                }
            }
            ("org.freedesktop.DBus.Properties", "GetAll") => {
                let mut r = DbusReader::new(&msg.body, msg.big_endian);
                let target_iface = r.read_string().unwrap_or_default();
                let mut b = DbusWriter::new();
                write_all_properties(&mut b, &target_iface, snap);
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "a{sv}",
                    &b.buf,
                ))
            }
            ("org.freedesktop.DBus.Properties", "Set") => {
                let mut r = DbusReader::new(&msg.body, msg.big_endian);
                let target_iface = r.read_string().unwrap_or_default();
                let prop = r.read_string().unwrap_or_default();
                let sig = r.read_signature().unwrap_or_default();
                if target_iface == "org.mpris.MediaPlayer2.Player" && prop == "Volume" && sig == "d"
                {
                    if let Some(v) = r.read_f64() {
                        send_cmd(PlatformCmd::SetVolume(v.clamp(0.0, 1.5) as f32));
                    }
                }
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            ("org.mpris.MediaPlayer2", "Quit") => {
                send_cmd(PlatformCmd::Quit);
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            ("org.mpris.MediaPlayer2", "Raise") => Some(build_method_return(
                reply_serial_out,
                msg.serial,
                dest,
                "",
                &[],
            )),
            ("org.mpris.MediaPlayer2.Player", "Play") => {
                send_cmd(PlatformCmd::Play);
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            ("org.mpris.MediaPlayer2.Player", "Pause") => {
                send_cmd(PlatformCmd::Pause);
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            ("org.mpris.MediaPlayer2.Player", "PlayPause") => {
                send_cmd(PlatformCmd::PlayPause);
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            ("org.mpris.MediaPlayer2.Player", "Stop") => {
                send_cmd(PlatformCmd::Stop);
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            ("org.mpris.MediaPlayer2.Player", "Next") => {
                send_cmd(PlatformCmd::Next);
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            ("org.mpris.MediaPlayer2.Player", "Previous") => {
                send_cmd(PlatformCmd::Previous);
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            ("org.mpris.MediaPlayer2.Player", "Seek") => {
                let mut r = DbusReader::new(&msg.body, msg.big_endian);
                if let Some(off_us) = r.read_i64() {
                    send_cmd(PlatformCmd::SeekOffsetSecs(off_us as f64 / 1e6));
                }
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            ("org.mpris.MediaPlayer2.Player", "SetPosition") => {
                let mut r = DbusReader::new(&msg.body, msg.big_endian);
                let _track_id = r.read_string();
                if let Some(pos_us) = r.read_i64() {
                    send_cmd(PlatformCmd::SetPositionSecs(
                        (pos_us.max(0) as f64) / 1e6,
                    ));
                }
                Some(build_method_return(
                    reply_serial_out,
                    msg.serial,
                    dest,
                    "",
                    &[],
                ))
            }
            _ => Some(build_error_reply(
                reply_serial_out,
                msg.serial,
                dest,
                "org.freedesktop.DBus.Error.UnknownMethod",
                "Unknown method",
            )),
        }
    }

    fn write_property_variant(
        w: &mut DbusWriter,
        iface: &str,
        prop: &str,
        snap: &PlaybackSnapshot,
    ) -> bool {
        match (iface, prop) {
            ("org.mpris.MediaPlayer2", "CanQuit") => w.write_variant_bool(true),
            ("org.mpris.MediaPlayer2", "CanRaise") => w.write_variant_bool(false),
            ("org.mpris.MediaPlayer2", "HasTrackList") => w.write_variant_bool(false),
            ("org.mpris.MediaPlayer2", "Identity") => w.write_variant_str("RustyMedia"),
            ("org.mpris.MediaPlayer2", "SupportedUriSchemes") => {
                w.write_variant_str_array(&["file"])
            }
            ("org.mpris.MediaPlayer2", "SupportedMimeTypes") => w.write_variant_str_array(&[
                "video/mp4",
                "video/x-matroska",
                "video/webm",
                "video/x-ms-wmv",
            ]),
            ("org.mpris.MediaPlayer2.Player", "PlaybackStatus") => {
                w.write_variant_str(snap.status)
            }
            ("org.mpris.MediaPlayer2.Player", "Rate") => w.write_variant_f64(snap.rate),
            ("org.mpris.MediaPlayer2.Player", "MinimumRate") => w.write_variant_f64(0.25),
            ("org.mpris.MediaPlayer2.Player", "MaximumRate") => w.write_variant_f64(2.0),
            ("org.mpris.MediaPlayer2.Player", "Metadata") => w.write_variant_metadata(snap),
            ("org.mpris.MediaPlayer2.Player", "Volume") => w.write_variant_f64(snap.volume),
            ("org.mpris.MediaPlayer2.Player", "Position") => w.write_variant_i64(snap.position_us),
            ("org.mpris.MediaPlayer2.Player", "CanGoNext") => w.write_variant_bool(snap.can_next),
            ("org.mpris.MediaPlayer2.Player", "CanGoPrevious") => {
                w.write_variant_bool(snap.can_prev)
            }
            ("org.mpris.MediaPlayer2.Player", "CanPlay") => w.write_variant_bool(true),
            ("org.mpris.MediaPlayer2.Player", "CanPause") => w.write_variant_bool(true),
            ("org.mpris.MediaPlayer2.Player", "CanSeek") => w.write_variant_bool(snap.can_seek),
            ("org.mpris.MediaPlayer2.Player", "CanControl") => w.write_variant_bool(true),
            _ => return false,
        }
        true
    }

    fn write_all_properties(w: &mut DbusWriter, iface: &str, snap: &PlaybackSnapshot) {
        w.write_array(8, |w| match iface {
            "org.mpris.MediaPlayer2" => {
                w.write_dict_entry("CanQuit", |w| w.write_variant_bool(true));
                w.write_dict_entry("CanRaise", |w| w.write_variant_bool(false));
                w.write_dict_entry("HasTrackList", |w| w.write_variant_bool(false));
                w.write_dict_entry("Identity", |w| w.write_variant_str("RustyMedia"));
                w.write_dict_entry("SupportedUriSchemes", |w| w.write_variant_str_array(&["file"]));
                w.write_dict_entry("SupportedMimeTypes", |w| {
                    w.write_variant_str_array(&[
                        "video/mp4",
                        "video/x-matroska",
                        "video/webm",
                        "video/x-ms-wmv",
                    ])
                });
            }
            "org.mpris.MediaPlayer2.Player" => {
                w.write_dict_entry("PlaybackStatus", |w| w.write_variant_str(snap.status));
                w.write_dict_entry("Rate", |w| w.write_variant_f64(snap.rate));
                w.write_dict_entry("MinimumRate", |w| w.write_variant_f64(0.25));
                w.write_dict_entry("MaximumRate", |w| w.write_variant_f64(2.0));
                w.write_dict_entry("Metadata", |w| w.write_variant_metadata(snap));
                w.write_dict_entry("Volume", |w| w.write_variant_f64(snap.volume));
                w.write_dict_entry("Position", |w| w.write_variant_i64(snap.position_us));
                w.write_dict_entry("CanGoNext", |w| w.write_variant_bool(snap.can_next));
                w.write_dict_entry("CanGoPrevious", |w| w.write_variant_bool(snap.can_prev));
                w.write_dict_entry("CanPlay", |w| w.write_variant_bool(true));
                w.write_dict_entry("CanPause", |w| w.write_variant_bool(true));
                w.write_dict_entry("CanSeek", |w| w.write_variant_bool(snap.can_seek));
                w.write_dict_entry("CanControl", |w| w.write_variant_bool(true));
            }
            _ => {}
        });
    }
}
