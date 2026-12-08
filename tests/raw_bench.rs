//! Copy throughput and submission latency of every raw device, for
//! comparing changes to the raw core:
//! `cargo test --release --features nvidia --test raw_bench -- --ignored --nocapture`.

#![allow(clippy::cast_precision_loss, reason = "throughput figures")]

use std::time::{Duration, Instant};

use numerobis::Device;
use numerobis::elem::F32;

fn raw_devices() -> Vec<Device> {
    Device::all()
}

fn mib_s(mib: u32, d: Duration) -> f64 {
    f64::from(mib) / d.as_secs_f64()
}

#[test]
#[ignore = "benchmark: run explicitly on hardware"]
fn upload_and_download_throughput() {
    for dev in raw_devices() {
        let mut s = dev.stream();
        for mib in [1u32, 16, 256] {
            let n = usize::try_from(mib << 18).unwrap();
            let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
            let b = s.alloc::<F32>(n).unwrap();
            // Warm-up (staging, first-touch page faults).
            s.write(&b, &data).unwrap();
            s.synchronize().unwrap();
            let reps: u32 = (512 / mib).clamp(2, 64);
            let t0 = Instant::now();
            for _ in 0..reps {
                s.write(&b, &data).unwrap();
            }
            s.synchronize().unwrap();
            let up = t0.elapsed();
            let t0 = Instant::now();
            for _ in 0..reps {
                let back = s.download(&b).unwrap().wait().unwrap();
                assert_eq!(back.to_vec().len(), n);
            }
            let down = t0.elapsed();
            println!(
                "{}: {mib:>4} MiB x {reps:>2}: upload {:8.0} MiB/s, download {:8.0} MiB/s",
                dev.features().name,
                mib_s(mib, up / reps),
                mib_s(mib, down / reps)
            );
        }
    }
}
