#![allow(
    clippy::many_single_char_names,
    reason = "buffers x, y, z, fences f, kernel k, backend b in short tests"
)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;
use crate::elem::Format;
use crate::runtime::Backend;
use crate::runtime::backend::{Fence, KernelId, KernelKey, OpSig};
use crate::runtime::raw::RawBackend;
use crate::runtime::raw::backend::Limits;

const LONG: Duration = Duration::from_secs(30);

/// `nb_convert` as "every byte plus one" over `len` f32s.
fn exec() -> Exec {
    Arc::new(|l, mem| {
        if l.symbol != "nb_convert" {
            return Err(Error::Unsupported(l.symbol.into()));
        }
        let (Arg::Buf(s), Arg::Buf(d), Arg::U32(n)) = (l.args[0], l.args[1], l.args[2]) else {
            return Err(Error::InvalidArgument("arguments".into()));
        };
        let n = n as usize * 4;
        let out: Vec<u8> = mem[&s.0][..n].iter().map(|b| b.wrapping_add(1)).collect();
        mem.get_mut(&d.0).expect("dst")[..n].copy_from_slice(&out);
        Ok(())
    })
}

fn small() -> Limits {
    Limits {
        chunk: 1000,
        pool: 16 << 10,
        in_flight: 2,
    }
}

fn open(config: Config) -> RawBackend<Sim> {
    let (s, q) = Sim::new(config);
    RawBackend::with_limits(s, q, small()).unwrap()
}

fn kernel(b: &RawBackend<Sim>) -> KernelId {
    let sig = OpSig::Convert {
        from: Format::F32,
        to: Format::F32,
    };
    b.load_kernel(&KernelKey {
        name: sig.name(false),
        sig,
        tier: Tier::Emulated,
    })
    .unwrap()
}

fn args(src: BufId, dst: BufId, bytes: usize) -> Vec<Arg> {
    vec![
        Arg::Buf(src),
        Arg::Buf(dst),
        Arg::U32(u32::try_from(bytes / 4).unwrap()),
        Arg::U32(0),
    ]
}

fn pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n)
        .map(|i| i.to_le_bytes()[0].wrapping_mul(31).wrapping_add(seed))
        .collect()
}

fn read(b: &RawBackend<Sim>, id: BufId, offset: usize, len: usize) -> Vec<u8> {
    let f = b.download(id, offset, len).unwrap();
    b.wait(f, LONG).unwrap();
    let mut out = vec![0; len];
    b.take_download(f, &mut out).unwrap();
    out
}

fn clean(b: &RawBackend<Sim>) {
    assert_eq!(b.driver().violations(), Vec::<String>::new());
}

#[test]
fn every_copy_path_round_trips_and_runs_kernels() {
    for copies in [Copies::Engine(COPY), Copies::Cpu, Copies::HostIo] {
        let b = open(Config {
            copies,
            ..Config::new(exec())
        });
        let k = kernel(&b);
        // Bigger than a chunk, not a multiple of it, at an offset.
        let n = 4400;
        let (x, y) = (b.alloc(n + 8).unwrap(), b.alloc(n + 8).unwrap());
        let p = pattern(n, 3);
        b.upload(x, 8, &p).unwrap();
        b.upload(x, 0, &[9; 8]).unwrap();
        let f = b.dispatch(k, &args(x, y, n + 8)).unwrap();
        b.wait(f, LONG).unwrap();
        let got = read(&b, y, 8, n);
        let want: Vec<u8> = p.iter().map(|v| v.wrapping_add(1)).collect();
        assert_eq!(got, want, "{copies:?}");
        assert_eq!(read(&b, y, 0, 8), [10; 8], "{copies:?}");
        clean(&b);
    }
}

#[test]
fn order_holds_across_timelines_under_jitter() {
    let b = Arc::new(open(Config::new(exec())));
    let k = kernel(&b);
    let threads: Vec<_> = (0..4u8)
        .map(|t| {
            let b = b.clone();
            std::thread::spawn(move || {
                let n = 2048;
                let (x, y, z) = (
                    b.alloc(n).unwrap(),
                    b.alloc(n).unwrap(),
                    b.alloc(n).unwrap(),
                );
                for round in 0..25u8 {
                    let p = pattern(n, t.wrapping_mul(50).wrapping_add(round));
                    // Upload, two dependent kernels, download: no host waits between.
                    b.upload(x, 0, &p).unwrap();
                    b.dispatch(k, &args(x, y, n)).unwrap();
                    b.dispatch(k, &args(y, z, n)).unwrap();
                    let f = b.download(z, 0, n).unwrap();
                    b.upload(x, 0, &[0; 64]).unwrap();
                    b.wait(f, LONG).unwrap();
                    let mut got = vec![0; n];
                    b.take_download(f, &mut got).unwrap();
                    let want: Vec<u8> = p.iter().map(|v| v.wrapping_add(2)).collect();
                    assert_eq!(got, want, "thread {t} round {round}");
                }
                for id in [x, y, z] {
                    b.free(id);
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    clean(&b);
}

#[test]
fn a_wait_does_not_hold_up_other_threads() {
    let b = Arc::new(open(Config::new(exec())));
    let k = kernel(&b);
    let (x, y, other) = (
        b.alloc(256).unwrap(),
        b.alloc(256).unwrap(),
        b.alloc(256).unwrap(),
    );
    b.driver().pause(COMPUTE);
    let f = b.dispatch(k, &args(x, y, 256)).unwrap();
    let waiter = {
        let b = b.clone();
        std::thread::spawn(move || b.wait(f, LONG))
    };
    std::thread::sleep(Duration::from_millis(50));
    // Meanwhile another thread uploads and downloads on the copy timeline.
    let t0 = Instant::now();
    let up = b.upload(other, 0, &[7; 256]).unwrap();
    b.wait(up, LONG).unwrap();
    assert_eq!(read(&b, other, 0, 256), [7; 256]);
    assert!(t0.elapsed() < Duration::from_secs(5));
    assert!(!waiter.is_finished());
    b.driver().resume(COMPUTE);
    waiter.join().unwrap().unwrap();
    clean(&b);
}

#[test]
fn freed_buffers_live_until_their_work_completed() {
    let b = open(Config::new(exec()));
    let k = kernel(&b);
    let (x, y) = (b.alloc(512).unwrap(), b.alloc(512).unwrap());
    let live = b.driver().live();
    b.driver().pause(COMPUTE);
    let f = b.dispatch(k, &args(x, y, 512)).unwrap();
    b.free(x);
    b.free(y);
    // Another call gives back only what completed.
    let z = b.alloc(64).unwrap();
    assert_eq!(b.driver().live(), live + 1);
    b.driver().resume(COMPUTE);
    b.wait(f, LONG).unwrap();
    b.free(z);
    let _ = b.alloc(64).unwrap();
    assert_eq!(b.driver().live(), live - 2 + 1);
    clean(&b);
}

#[test]
fn a_batch_is_one_submission() {
    let b = open(Config::new(exec()));
    let k = kernel(&b);
    let (x, y, z) = (
        b.alloc(64).unwrap(),
        b.alloc(64).unwrap(),
        b.alloc(64).unwrap(),
    );
    b.upload(x, 0, &[1; 64]).unwrap();
    let before = b.driver().submissions();
    let (a1, a2, a3) = (args(x, y, 64), args(y, z, 64), args(z, y, 64));
    let f = b
        .dispatch_batch(&[(k, &a1[..]), (k, &a2[..]), (k, &a3[..])])
        .unwrap();
    assert_eq!(b.driver().submissions(), before + 1);
    b.wait(f, LONG).unwrap();
    assert_eq!(read(&b, y, 0, 64), [4; 64]);
    assert!(b.dispatch_batch(&[]).is_err());
    clean(&b);
}

#[test]
fn staging_is_kept_for_the_next_copies() {
    let b = open(Config::new(exec()));
    let x = b.alloc(900).unwrap();
    for i in 0..20 {
        let f = b.upload(x, 0, &[i; 900]).unwrap();
        b.wait(f, LONG).unwrap();
        assert_eq!(read(&b, x, 0, 900), [i; 900]);
    }
    // The self-test's, then one for uploads and one for downloads at most.
    assert!(
        b.driver().staging_allocs() <= 4,
        "{}",
        b.driver().staging_allocs()
    );
    clean(&b);
}

#[test]
fn a_lost_device_stays_lost() {
    let b = open(Config::new(exec()));
    let k = kernel(&b);
    let (x, y) = (b.alloc(64).unwrap(), b.alloc(64).unwrap());
    b.driver().kill();
    assert_eq!(b.dispatch(k, &args(x, y, 64)), Err(Error::DeviceLost));
    b.driver().revive();
    assert_eq!(b.alloc(64), Err(Error::DeviceLost));
    assert_eq!(b.upload(x, 0, &[0; 4]), Err(Error::DeviceLost));
    assert_eq!(b.wait(Fence((1 << 56) | 1), LONG), Err(Error::DeviceLost));
}

#[test]
fn a_device_that_copies_wrong_fails_its_self_test() {
    let (s, q) = Sim::new(Config {
        broken_copies: true,
        ..Config::new(exec())
    });
    assert!(matches!(
        RawBackend::with_limits(s, q, small()),
        Err(Error::BadBinary(_))
    ));
}

#[test]
fn fences_are_checked_and_timed() {
    let b = open(Config::new(exec()));
    let k = kernel(&b);
    let (x, y) = (b.alloc(64).unwrap(), b.alloc(64).unwrap());
    let f = b.dispatch(k, &args(x, y, 64)).unwrap();
    b.wait(f, LONG).unwrap();
    assert!(b.elapsed(f).is_some());
    // A host fence: done, untimed.
    let h = b.upload(x, 0, &[]).unwrap();
    b.wait(h, LONG).unwrap();
    assert_eq!(b.elapsed(h), None);
    assert!(matches!(
        b.wait(Fence(7), LONG),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        b.wait(Fence(5 << 56), LONG),
        Err(Error::InvalidArgument(_))
    ));
    assert!(b.upload(x, 60, &[0; 5]).is_err());
    assert!(b.download(x, usize::MAX, 2).is_err());
    assert!(b.upload(BufId(999), 0, &[0; 4]).is_err());
}

#[test]
fn a_wait_that_times_out_reports_it() {
    let b = open(Config::new(exec()));
    let k = kernel(&b);
    let (x, y) = (b.alloc(64).unwrap(), b.alloc(64).unwrap());
    b.driver().pause(COMPUTE);
    let f = b.dispatch(k, &args(x, y, 64)).unwrap();
    let short = Duration::from_millis(20);
    assert_eq!(b.wait(f, short), Err(Error::Timeout(short)));
    b.driver().resume(COMPUTE);
    b.wait(f, LONG).unwrap();
    clean(&b);
}

#[test]
fn a_split_transfer_is_timed_as_a_whole() {
    let b = open(Config::new(exec()));
    let x = b.alloc(5000).unwrap();
    // Five chunks of 1000 bytes.
    let up = b.upload(x, 0, &[3; 5000]).unwrap();
    b.wait(up, LONG).unwrap();
    let down = b.download(x, 0, 5000).unwrap();
    b.wait(down, LONG).unwrap();
    let (up_t, down_t) = (b.elapsed(up).unwrap(), b.elapsed(down).unwrap());
    // At least the five submissions' own times (the sim sleeps in each).
    let one = b.driver().elapsed(Point {
        timeline: COPY,
        value: (down.0 & ((1 << 56) - 1)),
    });
    assert!(down_t >= one.unwrap(), "{down_t:?} vs {one:?}");
    assert!(up_t > Duration::ZERO);
    let mut back = vec![0; 5000];
    b.take_download(down, &mut back).unwrap();
    assert_eq!(back, [3; 5000]);
    clean(&b);
}

#[test]
fn a_device_two_backends_reach_is_listed_once() {
    let at = |pci: Option<&str>| {
        let config = Config {
            pci: pci.map(|a| a.parse().unwrap()),
            ..Config::new(exec())
        };
        crate::Device::from_backend(Arc::new(open(config)))
    };
    let devices = vec![
        at(Some("0000:01:00.0")),
        at(None),
        at(Some("0000:01:00.0")),
        at(Some("0000:02:00.0")),
        at(None),
    ];
    let kept: Vec<_> = crate::runtime::device::first_per_address(devices)
        .iter()
        .map(|d| d.pci_address().map(|a| a.to_string()))
        .collect();
    assert_eq!(
        kept,
        [
            Some("0000:01:00.0".to_string()),
            None,
            Some("0000:02:00.0".to_string()),
            None
        ]
    );
}
