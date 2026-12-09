//! The backend's one timeline: a stream, and a ring of event pairs that
//! frame each submission (start, end) for completion and device time.
//!
//! Submission `v` uses slot `v % SLOTS`; before a slot is used again its
//! earlier submission must have completed, so a slot holding a newer
//! value, or none while it is being reused, means the older one is done.

use core::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::calls::{Handle, STREAM_NON_BLOCKING, status};
use super::context::{Context, check};
use crate::runtime::error::Result;
use crate::runtime::raw::poll::poll_until;

/// Submissions in flight before the next one waits for a slot.
const SLOTS: usize = 512;
/// Longest wait for a slot's earlier submission.
const SLOT_WAIT: Duration = Duration::from_secs(60);

/// Submission state, under the core's lock: the next value.
#[derive(Debug)]
pub(crate) struct Submissions {
    next: u64,
}

#[derive(Debug)]
struct Slot {
    start: Handle,
    end: Handle,
    /// The submission recorded here; 0 while it is being reused.
    value: AtomicU64,
}

/// The stream and its events.
#[derive(Debug)]
pub(crate) struct Timeline {
    ctx: Arc<Context>,
    stream: Handle,
    slots: Vec<Slot>,
    /// Highest value seen completed.
    completed: AtomicU64,
    /// Highest value handed out.
    submitted: AtomicU64,
}

// SAFETY: streams and events are usable from any thread of their context;
// recording happens only under the core's lock (`&mut Submissions`).
unsafe impl Send for Timeline {}
unsafe impl Sync for Timeline {}

impl Timeline {
    /// A non-blocking stream and [`SLOTS`] event pairs.
    ///
    /// # Errors
    ///
    /// As [`check`] maps the failing call; what was made is destroyed.
    pub(crate) fn new(ctx: Arc<Context>) -> Result<(Timeline, Submissions)> {
        ctx.enter()?;
        let run = ctx.run();
        let mut stream = ptr::null_mut();
        // SAFETY: an out pointer to a local; the context is current.
        check(unsafe { (run.stream_create)(&raw mut stream, STREAM_NON_BLOCKING) })?;
        let mut t = Timeline {
            ctx,
            stream,
            slots: Vec::with_capacity(SLOTS),
            completed: AtomicU64::new(0),
            submitted: AtomicU64::new(0),
        };
        for _ in 0..SLOTS {
            let start = t.event()?;
            let end = t.event().inspect_err(|_| t.destroy(start))?;
            t.slots.push(Slot {
                start,
                end,
                value: AtomicU64::new(0),
            });
        }
        Ok((t, Submissions { next: 1 }))
    }

    fn event(&self) -> Result<Handle> {
        let mut e = ptr::null_mut();
        // SAFETY: an out pointer to a local; flags 0 keep timing on.
        check(unsafe { (self.ctx.run().event_create)(&raw mut e, 0) })?;
        Ok(e)
    }

    fn destroy(&self, e: Handle) {
        // SAFETY: an event of this timeline, destroyed once.
        unsafe { (self.ctx.run().event_destroy)(e) };
    }

    fn slot(&self, value: u64) -> &Slot {
        &self.slots[usize::try_from(value).map_or(0, |v| v % SLOTS)]
    }

    pub(crate) fn stream(&self) -> Handle {
        self.stream
    }

    /// Queues `work` (calls on [`stream`](Self::stream)) between a slot's
    /// two events; returns its value.
    ///
    /// # Errors
    ///
    /// Errors of `work` and of the calls, as [`check`] maps them; the
    /// value is then not used.
    pub(crate) fn submit(
        &self,
        q: &mut Submissions,
        work: impl FnOnce() -> Result<()>,
    ) -> Result<u64> {
        let v = q.next;
        let slot = self.slot(v);
        let earlier = slot.value.load(Ordering::Acquire);
        if earlier != 0 {
            poll_until(SLOT_WAIT, || self.ended(earlier))?;
        }
        self.ctx.enter()?;
        slot.value.store(0, Ordering::Release);
        let run = self.ctx.run();
        // SAFETY: events and stream of this timeline, under the core's lock.
        check(unsafe { (run.event_record)(slot.start, self.stream) })?;
        work()?;
        // SAFETY: as above.
        check(unsafe { (run.event_record)(slot.end, self.stream) })?;
        slot.value.store(v, Ordering::Release);
        self.submitted.store(v, Ordering::Release);
        q.next += 1;
        Ok(v)
    }

    /// Has submission `value` completed?
    ///
    /// # Errors
    ///
    /// The device's error once its context is lost.
    pub(crate) fn ended(&self, value: u64) -> Result<bool> {
        if self.completed.load(Ordering::Acquire) >= value {
            return Ok(true);
        }
        if value > self.submitted.load(Ordering::Acquire) {
            return Ok(false);
        }
        let slot = self.slot(value);
        if slot.value.load(Ordering::Acquire) != value {
            return Ok(true);
        }
        self.ctx.enter()?;
        // SAFETY: an event of this timeline.
        let done = match unsafe { (self.ctx.run().event_query)(slot.end) } {
            status::NOT_READY => slot.value.load(Ordering::Acquire) != value,
            r => check(r).map(|()| true)?,
        };
        if done {
            self.completed.fetch_max(value, Ordering::AcqRel);
        }
        Ok(done)
    }

    /// Blocks until `value` has completed.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`](crate::Error::Timeout); the device's error once
    /// its context is lost.
    pub(crate) fn wait(&self, value: u64, timeout: Duration) -> Result<()> {
        poll_until(timeout, || self.ended(value))
    }

    /// Device time from the start of `first` to the end of `last`, both
    /// completed and still in their slots.
    pub(crate) fn between(&self, first: u64, last: u64) -> Option<Duration> {
        if !(self.ended(first).ok()? && self.ended(last).ok()?) {
            return None;
        }
        let (a, b) = (self.slot(first), self.slot(last));
        let held =
            || a.value.load(Ordering::Acquire) == first && b.value.load(Ordering::Acquire) == last;
        if !held() || self.ctx.enter().is_err() {
            return None;
        }
        let mut ms = 0f32;
        // SAFETY: completed events of this timeline, an out pointer to a local.
        let r = unsafe { (self.ctx.run().event_elapsed_time)(&raw mut ms, a.start, b.end) };
        (r == 0 && held()).then(|| Duration::from_secs_f32(ms.max(0.0) / 1000.0))
    }

    /// Waits for everything submitted.
    pub(crate) fn drain(&self) {
        if self.ctx.enter().is_ok() {
            // SAFETY: the stream of this timeline.
            unsafe { (self.ctx.run().stream_synchronize)(self.stream) };
        }
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        self.drain();
        for s in &self.slots {
            self.destroy(s.start);
            self.destroy(s.end);
        }
        // SAFETY: created in `new`, destroyed once, nothing left on it.
        unsafe { (self.ctx.run().stream_destroy)(self.stream) };
    }
}
