//! The two things the search needs from its host: a millisecond clock and a way to report
//! progress lines. Natively these are `std::time::Instant` and stdout. In the browser
//! (`wasm32-unknown-unknown`, where `Instant::now` panics and stdout goes nowhere) they are
//! functions the JavaScript host provides, see `web/`.

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use std::sync::OnceLock;
    use std::time::Instant;

    static EPOCH: OnceLock<Instant> = OnceLock::new();

    pub fn now_ms() -> f64 {
        EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
    }

    pub fn emit(line: &str) {
        println!("{line}");
    }
}

#[cfg(target_arch = "wasm32")]
mod imp {
    #[link(wasm_import_module = "env")]
    extern "C" {
        fn host_now_ms() -> f64;
        fn host_emit(ptr: *const u8, len: usize);
    }

    pub fn now_ms() -> f64 {
        // SAFETY: provided by the JavaScript host; takes no arguments.
        unsafe { host_now_ms() }
    }

    pub fn emit(line: &str) {
        // SAFETY: the host only reads `len` bytes at `ptr` during the call.
        unsafe { host_emit(line.as_ptr(), line.len()) }
    }
}

/// Milliseconds since an arbitrary fixed point.
pub fn now_ms() -> f64 {
    imp::now_ms()
}

/// Print one line of engine output (a UCI `info` line).
pub fn emit(line: &str) {
    imp::emit(line)
}

/// A started stopwatch.
#[derive(Clone, Copy)]
pub struct Clock(f64);

impl Clock {
    pub fn now() -> Clock {
        Clock(now_ms())
    }

    /// Whole milliseconds since the clock was started.
    pub fn elapsed_ms(&self) -> u64 {
        (now_ms() - self.0).max(0.0) as u64
    }
}
