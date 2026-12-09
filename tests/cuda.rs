//! The `cuda` comfort backend on whatever NVIDIA GPU this machine has.
//! `tests/emulated.rs` runs every shared kernel against the mock oracle on
//! every device of `Device::all`, this one included; here are the parts
//! that are the backend's own: opening, copies, many launches through the
//! event ring, timing, order without waiting, reopening, placement.
//! Skipped without a CUDA driver and device.

#![cfg(all(feature = "cuda", target_pointer_width = "64"))]
#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    reason = "test data counts up in floats; GEMM operands are named as in the math"
)]

mod common;

use std::time::{Duration, Instant};

use common::*;
use numerobis::elem::*;
use numerobis::{Choice, Device, GemmShape, Placement, ops};

fn cuda() -> Option<Device> {
    let mut found = None;
    for r in numerobis::cuda::backend::probe() {
        match r {
            Ok(d) => found = found.or(Some(d)),
            Err(e) => eprintln!("cuda: {e}"),
        }
    }
    if found.is_none() {
        eprintln!("skipped: no device opens through CUDA");
    }
    found
}

#[test]
fn opens_and_round_trips() {
    let Some(dev) = cuda() else { return };
    let f = dev.features();
    eprintln!("{} ({})", f.name, f.driver);
    assert!(f.driver.starts_with("CUDA "), "{}", f.driver);
    let mut s = dev.stream();
    let vals: Vec<f32> = (0..10_000).map(|i| i as f32 * 0.5 - 7.0).collect();
    let x = s.upload::<F32>(&vals).unwrap();
    assert_eq!(download(&mut s, &x), vals);
    let e = s.upload::<F32>(&[]).unwrap();
    assert_eq!(download(&mut s, &e), Vec::<f32>::new());
}

#[test]
fn a_kernel_runs_and_is_timed() {
    let Some(dev) = cuda() else { return };
    let mut s = dev.stream();
    let vals: Vec<f32> = (0..4097).map(|i| i as f32 - 2048.0).collect();
    let x = s.upload::<F32>(&vals).unwrap();
    let mut y = s.alloc::<F32>(vals.len()).unwrap();
    let p = ops::act(&mut s, Choice::Up, ops::Act::Relu, &x, &mut y).unwrap();
    let ((), elapsed) = p.wait_elapsed().unwrap();
    let want: Vec<f32> = vals.iter().map(|v| v.max(0.0)).collect();
    assert_eq!(download(&mut s, &y), want);
    let elapsed = elapsed.expect("events frame every submission");
    eprintln!("relu over {} values: {elapsed:?}", vals.len());
    assert!(elapsed.as_secs() < 1, "{elapsed:?}");
}

#[test]
fn many_launches_cycle_the_event_ring() {
    // More submissions than event slots (512): each slot is reused only
    // after its submission completed, and the stream's order holds.
    let Some(dev) = cuda() else { return };
    let mut s = dev.stream();
    let x = s.upload::<F32>(&[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let mut a = s.alloc::<F32>(4).unwrap();
    let mut b = s.alloc::<F32>(4).unwrap();
    drop(ops::act(&mut s, Choice::Up, ops::Act::Relu, &x, &mut a).unwrap());
    for i in 0..640 {
        drop(ops::act(&mut s, Choice::Up, ops::Act::Relu, &a, &mut b).unwrap());
        let p = ops::act(&mut s, Choice::Up, ops::Act::Relu, &b, &mut a).unwrap();
        // Waits now and then, else the ring fills and submit waits.
        if i % 100 == 99 {
            p.wait().unwrap();
        } else {
            drop(p);
        }
    }
    assert_eq!(download(&mut s, &a), [0.0, 2.0, 0.0, 4.0]);
}

#[test]
fn gemm_matches_the_oracle_bit_for_bit() {
    let Some(dev) = cuda() else { return };
    let shape = GemmShape {
        m: 37,
        n: 29,
        k: 61,
        batch: 2,
    };
    let mut rng = Rng(7);
    let a = rng.vec(shape.batch * shape.m * shape.k, 3.0);
    let b = rng.vec(shape.batch * shape.n * shape.k, 3.0);
    let run = |dev: &Device| {
        let mut s = dev.stream();
        let da = s.upload::<F32>(&a).unwrap();
        let db = s.upload::<F32>(&b).unwrap();
        let mut c = s.alloc::<F32>(shape.batch * shape.m * shape.n).unwrap();
        ops::gemm(&mut s, Choice::Up, shape, 1.0, &da, &db, 0.0, &mut c)
            .unwrap()
            .wait()
            .unwrap();
        download(&mut s, &c)
    };
    let want = run(&Device::mock());
    let big = GemmShape::new(512, 512, 512);
    let mut s = dev.stream();
    let x = s.upload::<F32>(&vec![0.5; 512 * 512]).unwrap();
    let mut c = s.alloc::<F32>(512 * 512).unwrap();
    let ((), t) = ops::gemm(&mut s, Choice::Up, big, 1.0, &x, &x, 0.0, &mut c)
        .unwrap()
        .wait_elapsed()
        .unwrap();
    if let Some(t) = t {
        eprintln!(
            "gemm f32 512^3 (Emulated): {t:?}, {:.1} GFLOP/s",
            2.0 * 512f64.powi(3) / t.as_secs_f64() / 1e9
        );
    }
    let got = run(&dev);
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!(same(*w, *g), "element {i}: oracle {w}, cuda {g}");
    }
}

#[test]
fn copies_and_kernels_keep_their_order_without_waiting() {
    let Some(dev) = cuda() else { return };
    let mut s = dev.stream();
    let n = 1 << 20;
    let a: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 3.0).collect();
    let b: Vec<f32> = (0..n).map(|i| 2.0 - (i % 5) as f32).collect();
    let x = s.upload::<F32>(&a).unwrap();
    let mut y = s.alloc::<F32>(n).unwrap();
    let mut z = s.alloc::<F32>(n).unwrap();
    drop(ops::act(&mut s, Choice::Up, ops::Act::Relu, &x, &mut y).unwrap());
    s.write(&x, &b).unwrap();
    drop(ops::act(&mut s, Choice::Up, ops::Act::Relu, &x, &mut z).unwrap());
    let got_y = s.download(&y).unwrap();
    let got_z = s.download(&z).unwrap();
    let relu = |v: &[f32]| v.iter().map(|v| v.max(0.0)).collect::<Vec<_>>();
    assert!(got_y.wait().unwrap().to_vec() == relu(&a), "y");
    assert!(got_z.wait().unwrap().to_vec() == relu(&b), "z");
}

#[test]
fn large_copies_are_timed_on_the_gpu_clock() {
    let Some(dev) = cuda() else { return };
    let mut s = dev.stream();
    let n = (48 << 20) / 4 + 3;
    let mut rng = Rng(3);
    let vals: Vec<f32> = (0..n).map(|_| rng.f()).collect();
    let t = Instant::now();
    let x = s.upload::<F32>(&vals).unwrap();
    let wall_up = t.elapsed();
    let t = Instant::now();
    let (back, elapsed) = s.download(&x).unwrap().wait_elapsed().unwrap();
    let wall = t.elapsed();
    assert!(back.to_vec() == vals, "round trip differs");
    let el = elapsed.expect("the copies are framed by events");
    eprintln!("48 MiB: up {wall_up:?} (host), down {el:?} on the GPU, {wall:?} on the host");
    assert!(el > Duration::ZERO && el <= wall, "{el:?} vs {wall:?}");
}

#[test]
fn reopens_after_the_last_device_is_dropped() {
    let Some(dev) = cuda() else { return };
    drop(dev);
    let Some(again) = cuda() else {
        panic!("the GPU opened once but not twice");
    };
    let mut s = again.stream();
    let x = s.upload::<F32>(&[5.0]).unwrap();
    assert_eq!(download(&mut s, &x), [5.0]);
}

#[test]
fn placement_finds_the_gpu() {
    let Some(dev) = cuda() else { return };
    let name = dev.features().name.clone();
    let picked = Placement::Fastest.pick(&[dev]).unwrap();
    assert_eq!(picked.features().name, name);
}
