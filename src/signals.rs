use anyhow::Result;
use std::sync::atomic::{AtomicUsize, Ordering};

static INTERRUPTS: AtomicUsize = AtomicUsize::new(0);

/// Install the Ctrl-C handler.
///
/// First press requests a graceful stop: the denoising loops poll
/// [`interrupted`] at step boundaries and bail out, the seed loop in `main`
/// breaks, and the process exits with code 130. Second press exits
/// immediately (useful while a long step, model load, or VAE decode is
/// running and the graceful path is too slow).
pub fn install() {
    let res = ctrlc::set_handler(|| {
        let n = INTERRUPTS.fetch_add(1, Ordering::SeqCst) + 1;
        if n >= 2 {
            std::process::exit(130);
        }
        eprintln!(
            "\nInterrupt received — stopping at the next checkpoint. Press Ctrl-C again to force quit."
        );
    });
    if let Err(e) = res {
        tracing::warn!("Failed to install Ctrl-C handler: {e}");
    }
}

/// True once the user has pressed Ctrl-C at least once.
pub fn interrupted() -> bool {
    INTERRUPTS.load(Ordering::SeqCst) > 0
}

/// Cooperative cancellation point for preparation stages and VAE tiles.
///
/// The first Ctrl-C makes this return an error. `main` maps a failed
/// preparation with `interrupted()` set to exit code 130 (no failure log, no
/// image); the denoising loops poll it at step boundaries. A single synchronous
/// download or model forward is still not interrupted — the second Ctrl-C
/// exits immediately.
pub fn check(stage: &str) -> Result<()> {
    stop_if(stage, &interrupted)
}

/// Run one synchronous stage with a cancellation check before and after its
/// work. The trailing check matters when this was the last long operation: a
/// Ctrl-C received during it would otherwise be lost until another checkpoint
/// (which may never come before the image is saved).
pub fn stage<T>(stage: &str, work: impl FnOnce() -> Result<T>) -> Result<T> {
    stage_checked(stage, work, interrupted)
}

fn stage_checked<T>(
    stage: &str,
    work: impl FnOnce() -> Result<T>,
    should_stop: impl Fn() -> bool,
) -> Result<T> {
    stop_if(stage, &should_stop)?;
    let out = work()?;
    stop_if(stage, &should_stop)?;
    Ok(out)
}

/// Run `steps` iterations with a cancellation check before every iteration and
/// once after the loop. The trailing check catches a Ctrl-C that arrived during
/// the last (possibly only) iteration, where there is no next iteration to
/// notice it. The closure receives the zero-based step index.
pub fn run_steps(stage: &str, steps: usize, step: impl FnMut(usize) -> Result<()>) -> Result<()> {
    run_steps_checked(stage, steps, step, interrupted)
}

fn run_steps_checked(
    stage: &str,
    steps: usize,
    mut step: impl FnMut(usize) -> Result<()>,
    should_stop: impl Fn() -> bool,
) -> Result<()> {
    for i in 0..steps {
        stop_if(stage, &should_stop)?;
        step(i)?;
    }
    stop_if(stage, &should_stop)
}

fn stop_if(stage: &str, should_stop: &impl Fn() -> bool) -> Result<()> {
    if should_stop() {
        anyhow::bail!("interrupted by user ({stage})");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn stage_checks_before_and_after_its_work() {
        // Cancelled during a download: the trailing check fails and the next
        // stage must not start.
        let stop = Cell::new(false);
        let next_started = Cell::new(false);
        let first = stage_checked(
            "download",
            || {
                stop.set(true);
                Ok(())
            },
            || stop.get(),
        );
        assert!(first.is_err(), "trailing check must catch the cancel");
        let next = stage_checked(
            "next download",
            || {
                next_started.set(true);
                Ok(())
            },
            || stop.get(),
        );
        assert!(next.is_err());
        assert!(
            !next_started.get(),
            "cancelled stage must not start the next"
        );

        // Cancelled before the work: the work must not run at all.
        let stop = Cell::new(true);
        let ran = Cell::new(false);
        let r = stage_checked(
            "load",
            || {
                ran.set(true);
                Ok(())
            },
            || stop.get(),
        );
        assert!(r.is_err());
        assert!(!ran.get());

        // No cancellation: the stage succeeds and returns its value.
        let stop = Cell::new(false);
        let out = stage_checked("encode", || Ok(7), || stop.get()).expect("stage ok");
        assert_eq!(out, 7);
    }

    #[test]
    fn run_steps_checks_before_each_step_and_after_the_last() {
        // Cancel during the last (only) step: the trailing check catches it.
        let stop = Cell::new(false);
        let calls = Cell::new(0);
        let r = run_steps_checked(
            "denoise",
            3,
            |_| {
                calls.set(calls.get() + 1);
                if calls.get() == 3 {
                    stop.set(true);
                }
                Ok(())
            },
            || stop.get(),
        );
        assert!(r.is_err(), "cancel during the last step must be reported");
        assert_eq!(calls.get(), 3);

        // Cancel before the first step: no work starts.
        let stop = Cell::new(true);
        let calls = Cell::new(0);
        let r = run_steps_checked(
            "denoise",
            3,
            |_| {
                calls.set(calls.get() + 1);
                Ok(())
            },
            || stop.get(),
        );
        assert!(r.is_err());
        assert_eq!(calls.get(), 0);

        // A clean run visits all steps and succeeds.
        let stop = Cell::new(false);
        let calls = Cell::new(0);
        run_steps_checked(
            "denoise",
            3,
            |step| {
                assert_eq!(step, calls.get());
                calls.set(calls.get() + 1);
                Ok(())
            },
            || stop.get(),
        )
        .expect("run steps");
        assert_eq!(calls.get(), 3);
    }
}
