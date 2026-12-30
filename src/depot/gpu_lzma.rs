//! Optional CUDA GPU batch LZMA1 decompressor (loaded dynamically via `libcuda.so.1`).
//!
//! Zero build-time or runtime dependency on the CUDA toolkit: embeds precompiled PTX (`sm_75+`)
//! and falls back transparently to CPU `liblzma` if no compatible NVIDIA GPU/driver is found
//! or if any chunk fails GPU verification.

use std::sync::atomic::AtomicU64;

pub static GPU_CHUNKS: AtomicU64 = AtomicU64::new(0);
pub static GPU_FALLBACKS: AtomicU64 = AtomicU64::new(0);
pub static GPU_BATCHES: AtomicU64 = AtomicU64::new(0);
pub static GPU_WALL_NS: AtomicU64 = AtomicU64::new(0);

/// Maximum uncompressed chunk size handled on GPU (2 MiB; Steam chunks are <= 1 MiB).
pub const MAX_GPU_DST_CHUNK: usize = 2 * 1024 * 1024;

/// Check whether a VZip LZMA1 chunk can be decoded by our GPU kernel (`lc + lp <= 4`).
#[inline]
pub fn can_gpu_decode(props: &[u8; 5], compressed_len: usize, dst_len: usize) -> bool {
    if compressed_len < 5 || dst_len == 0 || dst_len > MAX_GPU_DST_CHUNK {
        return false;
    }
    let p = props[0];
    if p >= 9 * 5 * 5 {
        return false;
    }
    let lc = p % 9;
    let lp = (p / 9) % 5;
    (lc + lp) <= 4
}

#[cfg(unix)]
mod cuda {
    use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{Receiver, RecvTimeoutError};
    use std::time::{Duration, Instant};

    use super::{GPU_BATCHES, GPU_CHUNKS, GPU_WALL_NS};

    type CUresult = c_int;
    type CUdevice = c_int;
    type CUcontext = *mut c_void;
    type CUmodule = *mut c_void;
    type CUfunction = *mut c_void;
    type CUstream = *mut c_void;
    type CUdeviceptr = u64;

    const CUDA_SUCCESS: CUresult = 0;

    // 2 async CUDA streams x 384 chunks = 768 concurrent warps (~1.1 GiB pinned RAM total).
    const MAX_BATCH: usize = 384;
    const MAX_SRC_BYTES: usize = 160 * 1024 * 1024;
    const MAX_DST_BYTES: usize = 408 * 1024 * 1024;
    const PROBS_STRIDE: usize = 16384; // u16 entries per chunk (32 KiB)
    const WARPS_PER_BLOCK: u32 = 4;

    static PTX_BYTES: &[u8] = include_bytes!("lzma_gpu.ptx");

    struct CudaApi {
        _lib: *mut c_void,
        cu_init: unsafe extern "C" fn(c_uint) -> CUresult,
        cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
        cu_ctx_create: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
        cu_ctx_destroy: unsafe extern "C" fn(CUcontext) -> CUresult,
        cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
        cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
        cu_module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
        cu_module_get_function:
            unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
        cu_stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
        cu_stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult,
        cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,
        cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
        cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
        cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
        cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CUresult,
        cu_memcpy_htod_async:
            unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
        cu_memcpy_dtoh_async:
            unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
        cu_launch_kernel: unsafe extern "C" fn(
            CUfunction,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            CUstream,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CUresult,
    }

    unsafe impl Send for CudaApi {}

    unsafe fn load_sym<T>(lib: *mut c_void, name: &CStr) -> Option<T> {
        let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&p) })
        }
    }

    impl CudaApi {
        fn load() -> Option<Self> {
            if std::env::var_os("DD_NO_GPU").is_some() {
                return None;
            }
            unsafe {
                let lib = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW);
                if lib.is_null() {
                    return None;
                }
                let api = Self {
                    _lib: lib,
                    cu_init: load_sym(lib, c"cuInit")?,
                    cu_device_get: load_sym(lib, c"cuDeviceGet")?,
                    cu_ctx_create: load_sym(lib, c"cuCtxCreate_v2")?,
                    cu_ctx_destroy: load_sym(lib, c"cuCtxDestroy_v2")?,
                    cu_ctx_set_current: load_sym(lib, c"cuCtxSetCurrent")?,
                    cu_module_load_data: load_sym(lib, c"cuModuleLoadData")?,
                    cu_module_unload: load_sym(lib, c"cuModuleUnload")?,
                    cu_module_get_function: load_sym(lib, c"cuModuleGetFunction")?,
                    cu_stream_create: load_sym(lib, c"cuStreamCreate")?,
                    cu_stream_destroy: load_sym(lib, c"cuStreamDestroy_v2")?,
                    cu_stream_synchronize: load_sym(lib, c"cuStreamSynchronize")?,
                    cu_mem_alloc: load_sym(lib, c"cuMemAlloc_v2")?,
                    cu_mem_free: load_sym(lib, c"cuMemFree_v2")?,
                    cu_mem_host_alloc: load_sym(lib, c"cuMemHostAlloc")?,
                    cu_mem_free_host: load_sym(lib, c"cuMemFreeHost")?,
                    cu_memcpy_htod_async: load_sym(lib, c"cuMemcpyHtoDAsync_v2")?,
                    cu_memcpy_dtoh_async: load_sym(lib, c"cuMemcpyDtoHAsync_v2")?,
                    cu_launch_kernel: load_sym(lib, c"cuLaunchKernel")?,
                };
                if (api.cu_init)(0) != CUDA_SUCCESS {
                    libc::dlclose(lib);
                    return None;
                }
                let mut dev: CUdevice = 0;
                if (api.cu_device_get)(&mut dev, 0) != CUDA_SUCCESS {
                    libc::dlclose(lib);
                    return None;
                }
                Some(api)
            }
        }
    }

    pub fn probe_gpu() -> bool {
        CudaApi::load().is_some()
    }

    struct Slot<M> {
        stream: CUstream,
        h_src: *mut u8,
        h_dst: *mut u8,
        h_src_offs: *mut u32,
        h_src_lens: *mut u32,
        h_dst_offs: *mut u32,
        h_dst_lens: *mut u32,
        h_props: *mut u8,
        h_res: *mut i32,
        d_src: CUdeviceptr,
        d_dst: CUdeviceptr,
        d_src_offs: CUdeviceptr,
        d_src_lens: CUdeviceptr,
        d_dst_offs: CUdeviceptr,
        d_dst_lens: CUdeviceptr,
        d_props: CUdeviceptr,
        d_res: CUdeviceptr,
        d_probs: CUdeviceptr,
        src_used: usize,
        dst_used: usize,
        items: Vec<(M, [u8; 5], u32, u32, u32, u32)>,
        launched_at: Option<Instant>,
    }

    impl<M> Slot<M> {
        unsafe fn alloc(api: &CudaApi) -> Result<Self, CUresult> {
            unsafe {
                let mut stream: CUstream = std::ptr::null_mut();
                let r = (api.cu_stream_create)(&mut stream, 0);
                if r != CUDA_SUCCESS {
                    return Err(r);
                }

                let alloc_host = |bytes: usize| -> Result<*mut c_void, CUresult> {
                    let mut p: *mut c_void = std::ptr::null_mut();
                    let r = (api.cu_mem_host_alloc)(&mut p, bytes, 0);
                    if r != CUDA_SUCCESS { Err(r) } else { Ok(p) }
                };
                let alloc_dev = |bytes: usize| -> Result<CUdeviceptr, CUresult> {
                    let mut p: CUdeviceptr = 0;
                    let r = (api.cu_mem_alloc)(&mut p, bytes);
                    if r != CUDA_SUCCESS { Err(r) } else { Ok(p) }
                };

                let h_src = alloc_host(MAX_SRC_BYTES)? as *mut u8;
                let h_dst = alloc_host(MAX_DST_BYTES)? as *mut u8;
                let h_src_offs = alloc_host(MAX_BATCH * 4)? as *mut u32;
                let h_src_lens = alloc_host(MAX_BATCH * 4)? as *mut u32;
                let h_dst_offs = alloc_host(MAX_BATCH * 4)? as *mut u32;
                let h_dst_lens = alloc_host(MAX_BATCH * 4)? as *mut u32;
                let h_props = alloc_host(MAX_BATCH)? as *mut u8;
                let h_res = alloc_host(MAX_BATCH * 4)? as *mut i32;

                let d_src = alloc_dev(MAX_SRC_BYTES)?;
                let d_dst = alloc_dev(MAX_DST_BYTES)?;
                let d_src_offs = alloc_dev(MAX_BATCH * 4)?;
                let d_src_lens = alloc_dev(MAX_BATCH * 4)?;
                let d_dst_offs = alloc_dev(MAX_BATCH * 4)?;
                let d_dst_lens = alloc_dev(MAX_BATCH * 4)?;
                let d_props = alloc_dev(MAX_BATCH)?;
                let d_res = alloc_dev(MAX_BATCH * 4)?;
                let d_probs = alloc_dev(MAX_BATCH * PROBS_STRIDE * 2)?;

                Ok(Self {
                    stream,
                    h_src,
                    h_dst,
                    h_src_offs,
                    h_src_lens,
                    h_dst_offs,
                    h_dst_lens,
                    h_props,
                    h_res,
                    d_src,
                    d_dst,
                    d_src_offs,
                    d_src_lens,
                    d_dst_offs,
                    d_dst_lens,
                    d_props,
                    d_res,
                    d_probs,
                    src_used: 0,
                    dst_used: 0,
                    items: Vec::with_capacity(MAX_BATCH),
                    launched_at: None,
                })
            }
        }

        unsafe fn free(self, api: &CudaApi) {
            unsafe {
                let _ = (api.cu_stream_synchronize)(self.stream);
                let _ = (api.cu_mem_free)(self.d_src);
                let _ = (api.cu_mem_free)(self.d_dst);
                let _ = (api.cu_mem_free)(self.d_src_offs);
                let _ = (api.cu_mem_free)(self.d_src_lens);
                let _ = (api.cu_mem_free)(self.d_dst_offs);
                let _ = (api.cu_mem_free)(self.d_dst_lens);
                let _ = (api.cu_mem_free)(self.d_props);
                let _ = (api.cu_mem_free)(self.d_res);
                let _ = (api.cu_mem_free)(self.d_probs);
                let _ = (api.cu_mem_free_host)(self.h_src as *mut c_void);
                let _ = (api.cu_mem_free_host)(self.h_dst as *mut c_void);
                let _ = (api.cu_mem_free_host)(self.h_src_offs as *mut c_void);
                let _ = (api.cu_mem_free_host)(self.h_src_lens as *mut c_void);
                let _ = (api.cu_mem_free_host)(self.h_dst_offs as *mut c_void);
                let _ = (api.cu_mem_free_host)(self.h_dst_lens as *mut c_void);
                let _ = (api.cu_mem_free_host)(self.h_props as *mut c_void);
                let _ = (api.cu_mem_free_host)(self.h_res as *mut c_void);
                let _ = (api.cu_stream_destroy)(self.stream);
            }
        }

        #[inline]
        fn can_fit(&self, src_len: usize, dst_len: usize) -> bool {
            let aligned_src = (src_len + 63) & !31;
            self.items.len() < MAX_BATCH
                && self.src_used + aligned_src <= MAX_SRC_BYTES
                && self.dst_used + dst_len <= MAX_DST_BYTES
        }

        unsafe fn push(&mut self, meta: M, props: [u8; 5], src: &[u8], dst_len: usize) {
            let src_off = self.src_used;
            let dst_off = self.dst_used;
            let aligned_src = (src.len() + 63) & !31;
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.h_src.add(src_off), src.len());
                std::ptr::write_bytes(self.h_src.add(src_off + src.len()), 0, aligned_src - src.len());
            }
            self.src_used += aligned_src;
            self.dst_used += dst_len;
            self.items.push((meta, props, src_off as u32, src.len() as u32, dst_off as u32, dst_len as u32));
        }

        unsafe fn launch(&mut self, api: &CudaApi, func: CUfunction) -> CUresult {
            let n = self.items.len() as u32;
            if n == 0 {
                return CUDA_SUCCESS;
            }
            // LPT scheduling: launch heaviest compressed chunks on GPU Wave 0.
            self.items.sort_unstable_by(|a, b| b.3.cmp(&a.3));
            unsafe {
                for (idx, (_, props, src_off, src_len, dst_off, dst_len)) in self.items.iter().enumerate() {
                    *self.h_src_offs.add(idx) = *src_off;
                    *self.h_src_lens.add(idx) = *src_len;
                    *self.h_dst_offs.add(idx) = *dst_off;
                    *self.h_dst_lens.add(idx) = *dst_len;
                    *self.h_props.add(idx) = props[0];
                }
            }
            self.launched_at = Some(Instant::now());
            unsafe {
                let s = self.stream;
                let r = (api.cu_memcpy_htod_async)(self.d_src, self.h_src as *const c_void, self.src_used, s);
                if r != CUDA_SUCCESS { return r; }
                let r = (api.cu_memcpy_htod_async)(self.d_src_offs, self.h_src_offs as *const c_void, (n as usize) * 4, s);
                if r != CUDA_SUCCESS { return r; }
                let r = (api.cu_memcpy_htod_async)(self.d_src_lens, self.h_src_lens as *const c_void, (n as usize) * 4, s);
                if r != CUDA_SUCCESS { return r; }
                let r = (api.cu_memcpy_htod_async)(self.d_dst_offs, self.h_dst_offs as *const c_void, (n as usize) * 4, s);
                if r != CUDA_SUCCESS { return r; }
                let r = (api.cu_memcpy_htod_async)(self.d_dst_lens, self.h_dst_lens as *const c_void, (n as usize) * 4, s);
                if r != CUDA_SUCCESS { return r; }
                let r = (api.cu_memcpy_htod_async)(self.d_props, self.h_props as *const c_void, n as usize, s);
                if r != CUDA_SUCCESS { return r; }

                let mut d_src = self.d_src;
                let mut d_so = self.d_src_offs;
                let mut d_sl = self.d_src_lens;
                let mut d_pr = self.d_props;
                let mut d_dst = self.d_dst;
                let mut d_do = self.d_dst_offs;
                let mut d_dl = self.d_dst_lens;
                let mut d_probs = self.d_probs;
                let mut d_res = self.d_res;
                let mut n_arg = n;

                let mut params: [*mut c_void; 10] = [
                    &mut d_src as *mut _ as *mut c_void,
                    &mut d_so as *mut _ as *mut c_void,
                    &mut d_sl as *mut _ as *mut c_void,
                    &mut d_pr as *mut _ as *mut c_void,
                    &mut d_dst as *mut _ as *mut c_void,
                    &mut d_do as *mut _ as *mut c_void,
                    &mut d_dl as *mut _ as *mut c_void,
                    &mut d_probs as *mut _ as *mut c_void,
                    &mut d_res as *mut _ as *mut c_void,
                    &mut n_arg as *mut _ as *mut c_void,
                ];

                let grid_x = n.div_ceil(WARPS_PER_BLOCK);
                let block_x = WARPS_PER_BLOCK * 32;
                let r = (api.cu_launch_kernel)(
                    func,
                    grid_x, 1, 1,
                    block_x, 1, 1,
                    0,
                    s,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                if r != CUDA_SUCCESS { return r; }

                let r = (api.cu_memcpy_dtoh_async)(self.h_dst as *mut c_void, self.d_dst, self.dst_used, s);
                if r != CUDA_SUCCESS { return r; }
                (api.cu_memcpy_dtoh_async)(self.h_res as *mut c_void, self.d_res, (n as usize) * 4, s)
            }
        }

        unsafe fn finish<F>(&mut self, api: &CudaApi, mut on_done: F)
        where
            F: FnMut(M, [u8; 5], &[u8], &[u8], i32),
        {
            if self.items.is_empty() {
                return;
            }
            let sync_res = unsafe { (api.cu_stream_synchronize)(self.stream) };
            if let Some(t0) = self.launched_at.take() {
                GPU_WALL_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            GPU_BATCHES.fetch_add(1, Ordering::Relaxed);
            GPU_CHUNKS.fetch_add(self.items.len() as u64, Ordering::Relaxed);

            let items = std::mem::take(&mut self.items);
            for (i, (meta, props, src_off, src_len, dst_off, dst_len)) in items.into_iter().enumerate() {
                let status = if sync_res == CUDA_SUCCESS {
                    unsafe { *self.h_res.add(i) }
                } else {
                    -999
                };
                let src_slice = unsafe {
                    std::slice::from_raw_parts(self.h_src.add(src_off as usize), src_len as usize)
                };
                let dst_slice = unsafe {
                    std::slice::from_raw_parts(self.h_dst.add(dst_off as usize), dst_len as usize)
                };
                on_done(meta, props, src_slice, dst_slice, status);
            }
            self.src_used = 0;
            self.dst_used = 0;
        }
    }

    pub struct GpuInput<M, B> {
        pub meta: M,
        pub props: [u8; 5],
        pub buf: B,
        pub src_start: usize,
        pub src_len: usize,
        pub dst_len: usize,
    }

    /// Runs the double-buffered GPU LZMA1 worker loop on the current thread until `rx` closes.
    pub fn run_gpu_loop<M, B, F>(rx: Receiver<GpuInput<M, B>>, mut on_done: F)
    where
        B: AsRef<[u8]>,
        F: FnMut(M, [u8; 5], &[u8], &[u8], i32),
    {
        let Some(api) = CudaApi::load() else {
            for item in rx {
                let src = &item.buf.as_ref()[item.src_start..item.src_start + item.src_len];
                on_done(item.meta, item.props, src, &[], -900);
            }
            return;
        };

        let mut dev: CUdevice = 0;
        let mut ctx: CUcontext = std::ptr::null_mut();
        let mut module: CUmodule = std::ptr::null_mut();
        let mut func: CUfunction = std::ptr::null_mut();

        let init_ok = unsafe {
            let mut ptx_z = Vec::with_capacity(PTX_BYTES.len() + 1);
            ptx_z.extend_from_slice(PTX_BYTES);
            ptx_z.push(0);
            (api.cu_device_get)(&mut dev, 0) == CUDA_SUCCESS
                && (api.cu_ctx_create)(&mut ctx, 0, dev) == CUDA_SUCCESS
                && (api.cu_ctx_set_current)(ctx) == CUDA_SUCCESS
                && (api.cu_module_load_data)(&mut module, ptx_z.as_ptr() as *const c_void) == CUDA_SUCCESS
                && (api.cu_module_get_function)(&mut func, module, c"lzma_batch_warp".as_ptr()) == CUDA_SUCCESS
        };

        if !init_ok {
            tracing::warn!("CUDA context/PTX load failed; falling back to CPU LZMA1");
            for item in rx {
                let src = &item.buf.as_ref()[item.src_start..item.src_start + item.src_len];
                on_done(item.meta, item.props, src, &[], -901);
            }
            return;
        }

        let (slot0, slot1) = match unsafe { (Slot::alloc(&api), Slot::alloc(&api)) } {
            (Ok(s0), Ok(s1)) => (s0, s1),
            _ => {
                tracing::warn!("CUDA pinned/VRAM allocation failed; falling back to CPU LZMA1");
                unsafe {
                    let _ = (api.cu_module_unload)(module);
                    let _ = (api.cu_ctx_destroy)(ctx);
                }
                for item in rx {
                    let src = &item.buf.as_ref()[item.src_start..item.src_start + item.src_len];
                    on_done(item.meta, item.props, src, &[], -902);
                }
                return;
            }
        };

        let mut slots = [slot0, slot1];
        let mut fill_idx: usize = 0;
        let mut active_idx: Option<usize> = None;
        let mut overflow: Option<GpuInput<M, B>> = None;
        let mut closed = false;

        loop {
            if let Some(item) = overflow.take() {
                let src = &item.buf.as_ref()[item.src_start..item.src_start + item.src_len];
                unsafe { slots[fill_idx].push(item.meta, item.props, src, item.dst_len) };
                drop(item.buf);
            }

            while !closed && slots[fill_idx].items.len() < MAX_BATCH {
                let count = slots[fill_idx].items.len();
                let item_res = if count == 0 {
                    if active_idx.is_some() {
                        rx.recv_timeout(Duration::from_millis(20))
                    } else {
                        rx.recv().map_err(|_| RecvTimeoutError::Disconnected)
                    }
                } else if active_idx.is_none() && count >= 128 {
                    rx.recv_timeout(Duration::from_millis(5))
                } else {
                    rx.recv_timeout(Duration::from_millis(15))
                };

                match item_res {
                    Ok(item) => {
                        if slots[fill_idx].can_fit(item.src_len, item.dst_len) {
                            let src = &item.buf.as_ref()[item.src_start..item.src_start + item.src_len];
                            unsafe { slots[fill_idx].push(item.meta, item.props, src, item.dst_len) };
                            drop(item.buf);
                        } else {
                            overflow = Some(item);
                            break;
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => {
                        closed = true;
                        break;
                    }
                }
            }

            let have_fill = !slots[fill_idx].items.is_empty();
            if have_fill {
                let launch_rc = unsafe { slots[fill_idx].launch(&api, func) };
                if launch_rc != CUDA_SUCCESS {
                    unsafe { slots[fill_idx].finish(&api, &mut on_done) };
                } else if let Some(act) = active_idx.take() {
                    unsafe { slots[act].finish(&api, &mut on_done) };
                    active_idx = Some(fill_idx);
                    fill_idx = act;
                } else {
                    active_idx = Some(fill_idx);
                    fill_idx = 1 - fill_idx;
                }
            } else if let Some(act) = active_idx.take() {
                unsafe { slots[act].finish(&api, &mut on_done) };
            }

            if closed && overflow.is_none() && slots[fill_idx].items.is_empty() && active_idx.is_none() {
                break;
            }
        }

        let [s0, s1] = slots;
        unsafe {
            s0.free(&api);
            s1.free(&api);
            let _ = (api.cu_module_unload)(module);
            let _ = (api.cu_ctx_destroy)(ctx);
        }
    }
}

#[cfg(unix)]
pub use cuda::{GpuInput, probe_gpu, run_gpu_loop};

#[cfg(not(unix))]
pub struct GpuInput<M, B> {
    pub meta: M,
    pub props: [u8; 5],
    pub buf: B,
    pub src_start: usize,
    pub src_len: usize,
    pub dst_len: usize,
}

#[cfg(not(unix))]
pub fn probe_gpu() -> bool {
    false
}

#[cfg(not(unix))]
pub fn run_gpu_loop<M, B, F>(rx: std::sync::mpsc::Receiver<GpuInput<M, B>>, mut on_done: F)
where
    B: AsRef<[u8]>,
    F: FnMut(M, [u8; 5], &[u8], &[u8], i32),
{
    for item in rx {
        let src = &item.buf.as_ref()[item.src_start..item.src_start + item.src_len];
        on_done(item.meta, item.props, src, &[], -999);
    }
}
