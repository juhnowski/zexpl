// src/main.rs
use std::f64::consts::{E, PI};
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::Instant;

const DEVICE_PATH: &str = "/dev/disk/by-id/wwn-0x600062b20bff2540321708b42bbb8bb2";
const EXPECTED_BYTES: u64 = 16_689_989_958_008;
const EXPECTED_ZEROS: u64 = EXPECTED_BYTES / 8;

// Чанк 512 МиБ (кратно 4096 байт и 8 байтам)
const CHUNK_BYTES: usize = 512 * 1024 * 1024;
const OVERLAP_ELEMENTS: usize = 512; // 4096 байт перекрытия для R2(x)

const NN_MAX: f64 = 8.0;
const NN_BINS: usize = 1600;
const R2_MAX: f64 = 10.0;
const R2_BINS: usize = 2000;
const MAX_ANOMALIES_PER_CHUNK: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
struct Anomaly {
    global_index: u64,
    t_left: f64,
    t_right: f64,
    norm_gap: f64,
    kind: i32,
}

#[repr(C)]
struct ChunkMetrics {
    nn_hist: [u64; NN_BINS],
    r2_hist: [u64; R2_BINS],
    non_monotonic_count: u64,
    min_gap_bits: u64,
    max_gap_bits: u64,
    anomaly_count: u32,
    anomalies: [Anomaly; MAX_ANOMALIES_PER_CHUNK],
}

impl Default for ChunkMetrics {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

extern "C" {
    fn zeta_get_device_count() -> i32;
    fn zeta_alloc_pinned(bytes: usize) -> *mut c_void;
    fn zeta_free_pinned(ptr: *mut c_void);
    fn zeta_process_chunk_gpu(
        device_id: i32,
        h_data: *const f64,
        total_len: u64,
        core_len: u64,
        base_global_idx: u64,
        h_out: *mut ChunkMetrics,
    ) -> i32;
}

struct PinnedBuffer {
    ptr: *mut u8,
    capacity: usize,
}

unsafe impl Send for PinnedBuffer {}

impl PinnedBuffer {
    fn new(capacity: usize) -> Self {
        let ptr = unsafe { zeta_alloc_pinned(capacity) as *mut u8 };
        assert!(!ptr.is_null(), "Ошибка выделения CUDA pinned memory");
        Self { ptr, capacity }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.capacity) }
    }

    fn as_f64_slice(&self, valid_bytes: usize) -> &[f64] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const f64, valid_bytes / 8) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        unsafe { zeta_free_pinned(self.ptr as *mut c_void) };
    }
}

#[inline]
fn riemann_von_mangoldt_smooth(t: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let two_pi_e = two_pi * E;
    (t / two_pi) * (t / two_pi_e).ln() + 0.875
}

fn read_exact_direct(fd: i32, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total_read = 0;
    while total_read < buf.len() {
        let res = unsafe {
            libc::read(
                fd,
                buf[total_read..].as_mut_ptr() as *mut libc::c_void,
                buf.len() - total_read,
            )
        };
        if res < 0 {
            return Err(std::io::Error::last_os_error());
        }
        if res == 0 {
            break;
        }
        total_read += res as usize;
    }
    Ok(total_read)
}

fn main() -> std::io::Result<()> {
    let num_gpus = unsafe { zeta_get_device_count() };
    assert!(num_gpus > 0, "CUDA-устройства не обнаружены");
    println!("[INIT] Обнаружено GPU NVIDIA A100: {}", num_gpus);

    let start_time = Instant::now();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(DEVICE_PATH)?;
    let fd = file.as_raw_fd();

    // Очередь на 8 слотов по 512 МиБ (4 ГиБ pinned RAM)
    let (tx_io, rx_io) = sync_channel::<(PinnedBuffer, usize, u64)>(8);

    let reader_thread = thread::spawn(move || -> std::io::Result<()> {
        let mut total_bytes_read: u64 = 0;
        let mut chunk_idx: u64 = 0;

        while total_bytes_read < EXPECTED_BYTES {
            let remaining = EXPECTED_BYTES - total_bytes_read;
            let to_read = (CHUNK_BYTES as u64).min(remaining) as usize;
            let aligned_len = (to_read + 4095) & !4095;

            let mut buf = PinnedBuffer::new(aligned_len);
            let n = read_exact_direct(fd, &mut buf.as_mut_slice()[..aligned_len])?;
            if n == 0 {
                break;
            }
            tx_io
                .send((buf, n.min(to_read), chunk_idx))
                .expect("Поток подготовки чанков завершился");

            total_bytes_read += n.min(to_read) as u64;
            chunk_idx += 1;
        }
        Ok(())
    });

    // Подготовка склеенных буферов с перекрытием и отправка в воркеры GPU
    let (tx_gpu, rx_gpu) = sync_channel::<(PinnedBuffer, usize, usize, u64, f64)>(4);

    let prep_thread = thread::spawn(move || {
        let mut prev_tail: Vec<f64> = Vec::with_capacity(OVERLAP_ELEMENTS);
        let mut global_offset: u64 = 0;

        for (buf, valid_bytes, chunk_idx) in rx_io {
            let slice = buf.as_f64_slice(valid_bytes);
            if slice.is_empty() {
                continue;
            }

            let total_elems = prev_tail.len() + slice.len();
            let mut gpu_buf = PinnedBuffer::new(total_elems * 8);
            let dst = unsafe {
                std::slice::from_raw_parts_mut(gpu_buf.ptr as *mut f64, total_elems)
            };

            dst[..prev_tail.len()].copy_from_slice(&prev_tail);
            dst[prev_tail.len()..].copy_from_slice(slice);

            let is_last = global_offset + (slice.len() as u64) >= EXPECTED_ZEROS;
            let core_len = if is_last {
                total_elems.saturating_sub(1)
            } else {
                total_elems.saturating_sub(OVERLAP_ELEMENTS)
            };

            let t_first = dst[0];
            prev_tail.clear();
            prev_tail.extend_from_slice(&dst[core_len..]);

            tx_gpu
                .send((gpu_buf, total_elems, core_len, global_offset, t_first))
                .expect("GPU воркер завершился");

            global_offset += core_len as u64;
            let _ = chunk_idx;
        }
    });

    let mut total_nn_hist = vec![0u64; NN_BINS];
    let mut total_r2_hist = vec![0u64; R2_BINS];
    let mut total_processed: u64 = 0;
    let mut total_non_monotonic: u64 = 0;
    let mut min_gap = f64::INFINITY;
    let mut max_gap = 0.0f64;
    let mut all_anomalies: Vec<Anomaly> = Vec::new();

    let mut s_t_log = BufWriter::new(File::create("st_checkpoints.csv")?);
    writeln!(s_t_log, "zero_index,t_value,n_smooth,s_t")?;

    let mut chunk_counter: u64 = 0;
    for (gpu_buf, total_elems, core_len, base_idx, t_first) in rx_gpu {
        let dev_id = (chunk_counter as i32) % num_gpus;
        let mut metrics = Box::new(ChunkMetrics::default());

        let rc = unsafe {
            zeta_process_chunk_gpu(
                dev_id,
                gpu_buf.ptr as *const f64,
                total_elems as u64,
                core_len as u64,
                base_idx,
                metrics.as_mut() as *mut ChunkMetrics,
            )
        };
        assert_eq!(rc, 0, "Ошибка выполнения CUDA-ядра на GPU {} (код {})", dev_id, rc);

        for i in 0..NN_BINS {
            total_nn_hist[i] += metrics.nn_hist[i];
        }
        for i in 0..R2_BINS {
            total_r2_hist[i] += metrics.r2_hist[i];
        }
        total_non_monotonic += metrics.non_monotonic_count;

        let c_min = f64::from_bits(metrics.min_gap_bits);
        let c_max = f64::from_bits(metrics.max_gap_bits);
        if c_min < min_gap {
            min_gap = c_min;
        }
        if c_max > max_gap {
            max_gap = c_max;
        }

        let valid_anom = (metrics.anomaly_count as usize).min(MAX_ANOMALIES_PER_CHUNK);
        all_anomalies.extend_from_slice(&metrics.anomalies[..valid_anom]);

        let n_smooth = riemann_von_mangoldt_smooth(t_first);
        let s_t = (base_idx as f64) - n_smooth;
        writeln!(s_t_log, "{},{:.6},{:.6},{:.6}", base_idx, t_first, n_smooth, s_t)?;

        total_processed += core_len as u64;
        chunk_counter += 1;

        if chunk_counter % 20 == 0 {
            let elapsed = start_time.elapsed().as_secs_f64();
            let gb_done = (total_processed * 8) as f64 / 1e9;
            let pct = (total_processed as f64 / EXPECTED_ZEROS as f64) * 100.0;
            println!(
                "[{:>6.2}%] GPU #{} | {:>13} нулей ({:>8.2} ГБ) | Скорость: {:>5.2} ГБ/с | T = {:.2}",
                pct, dev_id, total_processed, gb_done, gb_done / elapsed.max(0.001), t_first
            );
        }
    }

    reader_thread.join().expect("Reader thread panic")?;
    prep_thread.join().expect("Prep thread panic");
    s_t_log.flush()?;

    // Сохранение гистограмм
    let mut hist_out = BufWriter::new(File::create("spectral_histograms_cuda.csv")?);
    writeln!(hist_out, "bin_center,nn_count,nn_density,r2_count,r2_empirical,r2_gue_theory")?;
    let bin_width = NN_MAX / (NN_BINS as f64);
    let norm = total_processed as f64 * bin_width;

    for b in 0..R2_BINS {
        let x = (b as f64 + 0.5) * bin_width;
        let nn_cnt = if b < NN_BINS { total_nn_hist[b] } else { 0 };
        let r2_cnt = total_r2_hist[b];
        let sin_px = (PI * x).sin();
        let r2_gue = 1.0 - (sin_px / (PI * x)).powi(2);

        writeln!(
            hist_out,
            "{:.6},{},{:.8},{},{:.8},{:.8}",
            x,
            nn_cnt,
            (nn_cnt as f64) / norm,
            r2_cnt,
            (r2_cnt as f64) / norm,
            r2_gue
        )?;
    }
    hist_out.flush()?;

    // Сохранение аномалий
    let mut anom_out = BufWriter::new(File::create("anomalies_cuda.csv")?);
    writeln!(anom_out, "type,local_index,t_left,t_right,norm_gap")?;
    for a in &all_anomalies {
        let label = if a.kind == 1 { "LEHMER" } else { "WIDE_GAP" };
        writeln!(anom_out, "{},{},{:.6},{:.6},{:.8}", label, a.global_index, a.t_left, a.t_right, a.norm_gap)?;
    }
    anom_out.flush()?;

    let total_sec = start_time.elapsed().as_secs_f64();
    println!("\n=== ИТОГИ GPU-АНАЛИЗА СЕРВЕРА .233 ===");
    println!("Время выполнения:         {:.2} сек ({:.2} ГБ/с)", total_sec, (EXPECTED_BYTES as f64 / 1e9) / total_sec);
    println!("Обработано зазоров:       {}", total_processed);
    println!("Нарушений монотонности:   {}", total_non_monotonic);
    println!("Мин. нормированный зазор: {:.8}", min_gap);
    println!("Макс. нормированный зазор: {:.8}", max_gap);
    println!("Зафиксировано аномалий:   {}", all_anomalies.len());
    println!("Триумф");
    Ok(())
}