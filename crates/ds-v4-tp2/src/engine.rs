use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_int, c_void, CString};
use std::time::Instant;

use crate::config::ModelConfig;
use crate::ffi::*;
use crate::weights::{DevBuf, LayerWeights, ModelWeights};


pub struct MainGraphSet {
    pub attn_graphs: Vec<V4CudaGraphExec>,
    pub ffn_graphs: Vec<V4CudaGraphExec>,
    pub head_graph: V4CudaGraphExec,
}

impl Drop for MainGraphSet {
    fn drop(&mut self) {
        for &g in &self.attn_graphs { unsafe { v4_cuda_graph_exec_destroy(g) }; }
        for &g in &self.ffn_graphs { unsafe { v4_cuda_graph_exec_destroy(g) }; }
        if !self.head_graph.is_null() { unsafe { v4_cuda_graph_exec_destroy(self.head_graph) }; }
    }
}

pub struct KvLayerCache {
    pub kv_cache: DevBuf,
    pub comp_kv_state: Option<DevBuf>,
    pub comp_sc_state: Option<DevBuf>,
    pub comp_kv_snap: Option<DevBuf>,
    pub comp_sc_snap: Option<DevBuf>,
    pub comp_tmp_kv_save: Option<DevBuf>,
    pub comp_tmp_sc_save: Option<DevBuf>,
    pub win_ring: usize,
    pub kv_stride_slots: usize,
    pub idx: Option<IdxLayerCache>,
}

/// Lightning Indexer state of a ratio-4 layer: its own compressor (head_dim 128) and compressed key cache.
pub struct IdxLayerCache {
    pub cache: DevBuf,      // [max_seqs, stride, index_head_dim] BF16 (Hadamard-rotated, FP4-simulated)
    pub kv_state: DevBuf,
    pub sc_state: DevBuf,
    pub kv_snap: DevBuf,
    pub sc_snap: DevBuf,
    pub kv_save: DevBuf,
    pub sc_save: DevBuf,
    pub stride: usize,
}

/// R4-1: per-slot copy of the state a cold prefill has at a chunk boundary
/// (compressor and indexer states plus the last `sliding_window` ring rows of each layer).
pub struct LayerSnap {
    pub kv: Option<DevBuf>,
    pub sc: Option<DevBuf>,
    pub ikv: Option<DevBuf>,
    pub isc: Option<DevBuf>,
    pub ring: DevBuf,
}
pub struct SlotSnap {
    pub layers: Vec<LayerSnap>,
}

pub struct Engine {
    pub prefix_snaps: RefCell<Vec<Option<SlotSnap>>>,
    pub cfg: ModelConfig,
    pub weights: ModelWeights,
    pub roce: RoceCtx,
    pub stream: CudaStream,
    pub pf_stream: CudaStream,
    pub pf_bytes: usize,
    pub rank: usize,
    pub max_batch: usize,
    pub cos_win: DevBuf,
    pub sin_win: DevBuf,
    pub cos_comp: DevBuf,
    pub sin_comp: DevBuf,
    pub main_kv: Vec<KvLayerCache>,
    pub mtp_kv: Vec<KvLayerCache>,
    pub d_tok_ids: DevBuf,
    pub d_pos: DevBuf,
    pub d_seq_ids: DevBuf,
    pub d_seq_lens: DevBuf,
    pub d_keep_idx: DevBuf,
    pub d_h: DevBuf,
    pub d_pre: DevBuf,
    pub d_post: DevBuf,
    pub d_comb: DevBuf,
    pub d_x_norm: DevBuf,
    pub d_x_fp16: DevBuf,
    pub d_qr: DevBuf,
    pub d_q: DevBuf,
    pub d_kv_cur: DevBuf,
    pub d_o: DevBuf,
    pub d_o_proj: DevBuf,
    pub d_ar_buf: DevBuf,
    pub d_top_ids: DevBuf,
    pub d_top_weights: DevBuf,
    pub d_sh_inter: DevBuf,
    pub d_exp_inter: DevBuf,
    pub d_main_hidden: DevBuf,
    pub d_main_x: DevBuf,
    pub d_logits: DevBuf,
    pub d_max_val: DevBuf,
    pub d_max_idx: DevBuf,
    pub d_inv_temps: DevBuf,
    pub d_top_vals: DevBuf,
    pub d_top_idxs: DevBuf,
    pub d_lse: DevBuf,
    pub max_seqs: usize,
    pub max_seq_len: usize,
    pub d_draft_pos: DevBuf,
    pub d_main_pos: DevBuf,
    pub d_draft_seq_ids: DevBuf,
    pub d_mtp_h: DevBuf,
    pub d_snap_dsts: DevBuf,
    pub d_snap_srcs: DevBuf,
    pub d_snap_bytes: DevBuf,
    pub n_snap_bufs: usize,
    pub graphs: RefCell<HashMap<(usize, bool, bool), MainGraphSet>>,
    pub mtp_graphs: RefCell<HashMap<usize, MainGraphSet>>,
    pub rollback_graphs: RefCell<HashMap<usize, V4CudaGraphExec>>,
    pub mtp_kv_graphs: RefCell<HashMap<usize, V4CudaGraphExec>>,
    pub use_graphs: bool,
    pub use_indexer: bool,
    pub idx_stride: usize,
    pub idx_score_rows: usize,
    pub d_idx_q: DevBuf,
    pub d_idx_w: DevBuf,
    pub d_idx_scores: DevBuf,
    pub d_idx_topk: DevBuf,
}

pub const TOPK_K: usize = 64;

#[derive(Clone, Debug)]
pub struct TopKRow {
    pub lse: f32,
    pub items: Vec<(i32, f32)>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        for &g in self.rollback_graphs.borrow().values() { unsafe { v4_cuda_graph_exec_destroy(g) }; }
        for &g in self.mtp_kv_graphs.borrow().values() { unsafe { v4_cuda_graph_exec_destroy(g) }; }
        if !self.roce.is_null() {
            unsafe { roce_destroy(self.roce) };
            self.roce = std::ptr::null_mut();
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ArgmaxPair {
    val: f32,
    idx: i32,
}

impl Engine {
    pub fn new(
        cfg: ModelConfig,
        weights: ModelWeights,
        rank: usize,
        peer_ip: &str,
        tcp_port: i32,
        ib_dev: &str,
        max_seqs: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        let c_peer = CString::new(peer_ip).unwrap();
        let c_dev = CString::new(ib_dev).unwrap();
        let roce = unsafe { roce_init(rank as c_int, c_peer.as_ptr(), tcp_port as c_int, c_dev.as_ptr()) };
        if roce.is_null() {
            return Err("roce_init failed".into());
        }
        let stream = unsafe { v4_cuda_stream_create() };
        unsafe { v4_prealloc_scratch(4096) };
        let max_batch = 4096usize;

        let rope_elems = max_seq_len * (cfg.rope_head_dim / 2);
        let cos_win = DevBuf::alloc(rope_elems * 4)?;
        let sin_win = DevBuf::alloc(rope_elems * 4)?;
        let cos_comp = DevBuf::alloc(rope_elems * 4)?;
        let sin_comp = DevBuf::alloc(rope_elems * 4)?;
        unsafe {
            v4_precompute_rope(
                cos_win.ptr as *mut f32, sin_win.ptr as *mut f32,
                max_seq_len as c_int, cfg.rope_head_dim as c_int,
                cfg.rope_theta, 0, 1.0, cfg.rope_beta_fast, cfg.rope_beta_slow, stream,
            );
            v4_precompute_rope(
                cos_comp.ptr as *mut f32, sin_comp.ptr as *mut f32,
                max_seq_len as c_int, cfg.rope_head_dim as c_int,
                cfg.compress_rope_theta, cfg.rope_orig_max_pos as c_int,
                cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, stream,
            );
            v4_cuda_stream_sync(stream);
        }

        let mut main_kv = Vec::with_capacity(cfg.n_layers);
        let main_win_ring = 4096usize; // supports B=3840 prefill chunks (2 chunks for 7.4K!) AND speculative rollback!
        for l in &weights.layers {
            let comp_slots = if l.compress_ratio > 0 { max_seq_len / l.compress_ratio + 4 } else { 0 };
            let stride = main_win_ring + comp_slots;
            let kv_cache = DevBuf::alloc(max_seqs * stride * cfg.head_dim * 2)?;
            let (comp_kv_state, comp_sc_state, comp_kv_snap, comp_sc_snap, comp_tmp_kv_save, comp_tmp_sc_save) = if l.compress_ratio > 0 {
                let coff = if l.compress_ratio == 4 { 2 } else { 1 };
                let cdim = coff * cfg.head_dim;
                let n_elems = max_seqs * (coff * l.compress_ratio) * cdim;
                let tmp_bytes = 32 * cdim * 4;
                (
                    Some(DevBuf::alloc(n_elems * 4)?),
                    Some(DevBuf::alloc(n_elems * 4)?),
                    Some(DevBuf::alloc(n_elems * 4)?),
                    Some(DevBuf::alloc(n_elems * 4)?),
                    Some(DevBuf::alloc(tmp_bytes)?),
                    Some(DevBuf::alloc(tmp_bytes)?),
                )
            } else {
                (None, None, None, None, None, None)
            };
            let idx = if l.indexer.is_some() {
                let id = cfg.index_head_dim;
                let istride = max_seq_len / 4 + 4;
                let n_state = max_seqs * 8 * (2 * id);
                Some(IdxLayerCache {
                    cache: DevBuf::alloc(max_seqs * istride * id * 2)?,
                    kv_state: DevBuf::alloc(n_state * 4)?,
                    sc_state: DevBuf::alloc(n_state * 4)?,
                    kv_snap: DevBuf::alloc(n_state * 4)?,
                    sc_snap: DevBuf::alloc(n_state * 4)?,
                    kv_save: DevBuf::alloc(32 * 2 * id * 4)?,
                    sc_save: DevBuf::alloc(32 * 2 * id * 4)?,
                    stride: istride,
                })
            } else {
                None
            };
            main_kv.push(KvLayerCache {
                kv_cache, comp_kv_state, comp_sc_state, comp_kv_snap, comp_sc_snap,
                comp_tmp_kv_save, comp_tmp_sc_save,
                win_ring: main_win_ring, kv_stride_slots: stride, idx,
            });
        }

        let mut mtp_kv = Vec::with_capacity(weights.mtp_layers.len());
        for _ in &weights.mtp_layers {
            let stride = cfg.sliding_window;
            mtp_kv.push(KvLayerCache {
                kv_cache: DevBuf::alloc(max_seqs * stride * cfg.head_dim * 2)?,
                comp_kv_state: None,
                comp_sc_state: None,
                comp_kv_snap: None,
                comp_sc_snap: None,
                comp_tmp_kv_save: None,
                comp_tmp_sc_save: None,
                win_ring: cfg.sliding_window,
                kv_stride_slots: stride,
                idx: None,
            });
        }

        let local_heads = cfg.n_heads / 2;
        let inter_loc = cfg.moe_inter_dim / 2;
        let local_vocab = cfg.vocab_size / 2;

        // Pre-build GPU pointer tables for 1-launch batched compressor snapshot & restore!
        let mut h_snap_dsts: Vec<*mut c_void> = Vec::new();
        let mut h_snap_srcs: Vec<*const c_void> = Vec::new();
        let mut h_snap_bytes: Vec<usize> = Vec::new();
        for kv in &main_kv {
            if let (Some(st), Some(sn)) = (&kv.comp_kv_state, &kv.comp_kv_snap) {
                h_snap_dsts.push(sn.ptr);
                h_snap_srcs.push(st.ptr as *const c_void);
                h_snap_bytes.push(st.bytes);
            }
            if let (Some(st), Some(sn)) = (&kv.comp_sc_state, &kv.comp_sc_snap) {
                h_snap_dsts.push(sn.ptr);
                h_snap_srcs.push(st.ptr as *const c_void);
                h_snap_bytes.push(st.bytes);
            }
            if let Some(ix) = &kv.idx {
                h_snap_dsts.push(ix.kv_snap.ptr);
                h_snap_srcs.push(ix.kv_state.ptr as *const c_void);
                h_snap_bytes.push(ix.kv_state.bytes);
                h_snap_dsts.push(ix.sc_snap.ptr);
                h_snap_srcs.push(ix.sc_state.ptr as *const c_void);
                h_snap_bytes.push(ix.sc_state.bytes);
            }
        }
        let n_snap_bufs = h_snap_dsts.len();
        let d_snap_dsts = DevBuf::alloc((n_snap_bufs * std::mem::size_of::<*mut c_void>()).max(16))?;
        let d_snap_srcs = DevBuf::alloc((n_snap_bufs * std::mem::size_of::<*const c_void>()).max(16))?;
        let d_snap_bytes = DevBuf::alloc((n_snap_bufs * std::mem::size_of::<usize>()).max(16))?;
        if n_snap_bufs > 0 {
            unsafe {
                v4_cuda_memcpy_h2d(d_snap_dsts.ptr, h_snap_dsts.as_ptr() as *const c_void, n_snap_bufs * std::mem::size_of::<*mut c_void>());
                v4_cuda_memcpy_h2d(d_snap_srcs.ptr, h_snap_srcs.as_ptr() as *const c_void, n_snap_bufs * std::mem::size_of::<*const c_void>());
                v4_cuda_memcpy_h2d(d_snap_bytes.ptr, h_snap_bytes.as_ptr() as *const c_void, n_snap_bufs * std::mem::size_of::<usize>());
            }
        }

        let use_indexer = std::env::var("DSV4_INDEXER").map(|v| v != "0").unwrap_or(true);
        let idx_stride = max_seq_len / 4 + 4;
        let idx_score_rows = 256usize;
        let ih = cfg.index_n_heads;
        eprintln!("[engine] lightning indexer: {} (topk={}, heads={}, score rows/pass={idx_score_rows})",
            if use_indexer { "on" } else { "off (ratio-4 layers attend to all compressed slots)" }, cfg.index_topk, ih);
        let mut eng = Self {
            cfg: cfg.clone(),
            weights,
            roce,
            stream,
            pf_stream: unsafe { v4_cuda_stream_create() },
            pf_bytes: std::env::var("DSV4_L2_PF_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) << 20,
            rank,
            max_batch,
            cos_win,
            sin_win,
            cos_comp,
            sin_comp,
            main_kv,
            mtp_kv,
            d_tok_ids: DevBuf::alloc(max_batch * 4)?,
            d_pos: DevBuf::alloc(max_batch * 4)?,
            d_seq_ids: DevBuf::alloc(max_batch * 4)?,
            d_seq_lens: DevBuf::alloc(max_batch * 4)?,
            d_keep_idx: DevBuf::alloc(max_batch * 4)?,
            d_h: DevBuf::alloc(max_batch * cfg.hc_mult * cfg.dim * 2)?,
            d_pre: DevBuf::alloc(max_batch * cfg.hc_mult * 4)?,
            d_post: DevBuf::alloc(max_batch * cfg.hc_mult * 4)?,
            d_comb: DevBuf::alloc(max_batch * cfg.hc_mult * cfg.hc_mult * 4)?,
            d_x_norm: DevBuf::alloc(max_batch * cfg.dim * 2)?,
            d_x_fp16: DevBuf::alloc(max_batch * cfg.dim * 2)?,
            d_qr: DevBuf::alloc(max_batch * cfg.q_lora_rank * 2)?,
            d_q: DevBuf::alloc(max_batch * local_heads * cfg.head_dim * 2)?,
            d_kv_cur: DevBuf::alloc(max_batch * cfg.head_dim * 2)?,
            d_o: DevBuf::alloc(max_batch * local_heads * cfg.head_dim * 2)?,
            d_o_proj: DevBuf::alloc(max_batch * cfg.dim * 2)?,
            d_ar_buf: DevBuf::alloc(max_batch * cfg.dim * 2)?,
            d_top_ids: DevBuf::alloc(max_batch * cfg.n_activated_experts * 4)?,
            d_top_weights: DevBuf::alloc(max_batch * cfg.n_activated_experts * 4)?,
            d_sh_inter: DevBuf::alloc(max_batch * inter_loc * 2)?,
            d_exp_inter: DevBuf::alloc(max_batch * cfg.n_activated_experts * inter_loc * 2)?,
            d_main_hidden: DevBuf::alloc(max_batch * 3 * cfg.dim * 2)?,
            d_main_x: DevBuf::alloc(max_batch * cfg.dim * 2)?,
            d_logits: DevBuf::alloc((max_seqs * (cfg.dspark_block_size + 1)).max(32) * local_vocab * 4)?,
            d_max_val: DevBuf::alloc(max_batch * 4)?,
            d_max_idx: DevBuf::alloc(max_batch * 4)?,
            d_inv_temps: DevBuf::alloc(32 * 4)?,
            d_top_vals: DevBuf::alloc(32 * TOPK_K * 4)?,
            d_top_idxs: DevBuf::alloc(32 * TOPK_K * 4)?,
            d_lse: DevBuf::alloc(32 * 4)?,
            max_seqs,
            max_seq_len,
            d_draft_pos: DevBuf::alloc(max_seqs * cfg.dspark_block_size * 4)?,
            d_main_pos: DevBuf::alloc(max_seqs * 4)?,
            d_draft_seq_ids: DevBuf::alloc(max_seqs * 4)?,
            d_mtp_h: DevBuf::alloc(max_seqs * cfg.dspark_block_size * cfg.hc_mult * cfg.dim * 2)?,
            d_snap_dsts,
            d_snap_srcs,
            d_snap_bytes,
            n_snap_bufs,
            prefix_snaps: RefCell::new((0..max_seqs).map(|_| None).collect()),
            graphs: RefCell::new(HashMap::new()),
            mtp_graphs: RefCell::new(HashMap::new()),
            rollback_graphs: RefCell::new(HashMap::new()),
            mtp_kv_graphs: RefCell::new(HashMap::new()),
            use_graphs: true,
            use_indexer,
            idx_stride,
            idx_score_rows,
            d_idx_q: DevBuf::alloc(max_batch * ih * cfg.index_head_dim * 2)?,
            d_idx_w: DevBuf::alloc(max_batch * ih * 4)?,
            d_idx_scores: DevBuf::alloc(idx_score_rows * idx_stride * 4)?,
            d_idx_topk: DevBuf::alloc(max_batch * cfg.index_topk.max(1) * 4)?,
        };
        eng.reset_caches()?;
        unsafe { roce_barrier(eng.roce) };
        Ok(eng)
    }

    pub fn snapshot_compressors(&self) {
        if self.n_snap_bufs > 0 {
            unsafe {
                v4_copy_bufs_batched(
                    self.d_snap_dsts.ptr as *const *mut c_void,
                    self.d_snap_srcs.ptr as *const *const c_void,
                    self.d_snap_bytes.ptr as *const usize,
                    self.n_snap_bufs as c_int,
                    self.stream,
                );
            }
        }
    }

    fn enqueue_rollback_compressors(&self, n_keep: usize) {
        let cfg = &self.cfg;
        if self.n_snap_bufs > 0 {
            unsafe {
                // Reverse direction: restore state (d_snap_srcs) from snap (d_snap_dsts)!
                v4_copy_bufs_batched(
                    self.d_snap_srcs.ptr as *const *mut c_void,
                    self.d_snap_dsts.ptr as *const *const c_void,
                    self.d_snap_bytes.ptr as *const usize,
                    self.n_snap_bufs as c_int,
                    self.stream,
                );
            }
        }
        if n_keep > 0 {
            for (li, l) in self.weights.layers.iter().enumerate() {
                if let Some(comp) = &l.compressor {
                    let kv = &self.main_kv[li];
                    let st_kv = kv.comp_kv_state.as_ref().unwrap();
                    let st_sc = kv.comp_sc_state.as_ref().unwrap();
                    let sv_kv = kv.comp_tmp_kv_save.as_ref().unwrap();
                    let sv_sc = kv.comp_tmp_sc_save.as_ref().unwrap();
                    unsafe {
                        v4_compressor_replay_subset(
                            sv_kv.ptr as *const f32, sv_sc.ptr as *const f32,
                            self.d_keep_idx.ptr as *const i32,
                            comp.ape.ptr as *const f32, comp.norm.ptr,
                            self.cos_comp.ptr as *const f32, self.sin_comp.ptr as *const f32,
                            st_kv.ptr as *mut f32, st_sc.ptr as *mut f32, kv.kv_cache.ptr,
                            self.d_pos.ptr as *const i32, self.d_seq_ids.ptr as *const i32,
                            n_keep as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                            comp.ratio as c_int, if comp.overlap { 1 } else { 0 },
                            kv.win_ring as c_int, kv.kv_stride_slots as c_int, cfg.norm_eps, 0, self.stream,
                        );
                    }
                }
                if let (Some(ixw), Some(ix)) = (&l.indexer, &self.main_kv[li].idx) {
                    unsafe {
                        v4_compressor_replay_subset(
                            ix.kv_save.ptr as *const f32, ix.sc_save.ptr as *const f32,
                            self.d_keep_idx.ptr as *const i32,
                            ixw.comp.ape.ptr as *const f32, ixw.comp.norm.ptr,
                            self.cos_comp.ptr as *const f32, self.sin_comp.ptr as *const f32,
                            ix.kv_state.ptr as *mut f32, ix.sc_state.ptr as *mut f32, ix.cache.ptr,
                            self.d_pos.ptr as *const i32, self.d_seq_ids.ptr as *const i32,
                            n_keep as c_int, cfg.index_head_dim as c_int, cfg.rope_head_dim as c_int,
                            4, 1, 0, ix.stride as c_int, cfg.norm_eps, 1, self.stream,
                        );
                    }
                }
            }
        }
    }

    pub fn rollback_compressors(&self, keep_slots: &[i32], keep_pos: &[i32], keep_sids: &[i32]) {
        let n_keep = keep_slots.len();
        unsafe {
            if n_keep > 0 {
                v4_cuda_memcpy_h2d_async_staged(self.d_keep_idx.ptr, keep_slots.as_ptr() as *const c_void, n_keep * 4, self.stream);
                v4_cuda_memcpy_h2d_async_staged(self.d_pos.ptr, keep_pos.as_ptr() as *const c_void, n_keep * 4, self.stream);
                v4_cuda_memcpy_h2d_async_staged(self.d_seq_ids.ptr, keep_sids.as_ptr() as *const c_void, n_keep * 4, self.stream);
            }
        }
        if self.use_graphs {
            if !self.rollback_graphs.borrow().contains_key(&n_keep) {
                unsafe {
                    v4_cuda_stream_sync(self.stream);
                    assert_eq!(v4_cuda_stream_begin_capture(self.stream), 0);
                    self.enqueue_rollback_compressors(n_keep);
                    let g = v4_cuda_stream_end_capture_instantiate(self.stream);
                    assert!(!g.is_null(), "rollback graph capture failed");
                    self.rollback_graphs.borrow_mut().insert(n_keep, g);
                }
            }
            let g = self.rollback_graphs.borrow()[&n_keep];
            unsafe { v4_cuda_graph_launch(g, self.stream) };
        } else {
            self.enqueue_rollback_compressors(n_keep);
        }
    }

    pub fn reset_caches(&mut self) -> Result<(), String> {
        for kv in &self.main_kv {
            unsafe { v4_cuda_memset_async(kv.kv_cache.ptr, 0, kv.kv_cache.bytes, self.stream) };
            if let Some(st) = &kv.comp_kv_state {
                unsafe { v4_cuda_memset_async(st.ptr, 0, st.bytes, self.stream) };
            }
            if let Some(sc) = &kv.comp_sc_state {
                let n = sc.bytes / 4;
                let neg_inf = vec![f32::NEG_INFINITY; n];
                sc.copy_h2d(0, unsafe { std::slice::from_raw_parts(neg_inf.as_ptr() as *const u8, sc.bytes) })?;
            }
            if let Some(ix) = &kv.idx {
                unsafe {
                    v4_cuda_memset_async(ix.cache.ptr, 0, ix.cache.bytes, self.stream);
                    v4_cuda_memset_async(ix.kv_state.ptr, 0, ix.kv_state.bytes, self.stream);
                }
                let neg_inf = vec![f32::NEG_INFINITY; ix.sc_state.bytes / 4];
                ix.sc_state.copy_h2d(0, unsafe { std::slice::from_raw_parts(neg_inf.as_ptr() as *const u8, ix.sc_state.bytes) })?;
            }
        }
        for kv in &self.mtp_kv {
            unsafe { v4_cuda_memset_async(kv.kv_cache.ptr, 0, kv.kv_cache.bytes, self.stream) };
        }
        unsafe { v4_cuda_stream_sync(self.stream) };
        Ok(())
    }

    /// R4-1: copy slot state to (save) or from (restore) its prefix snapshot. `r` is the chunk
    /// start position (a multiple of 3840). Stream ordered, no sync.
    fn prefix_snap_copy(&self, seq_id: usize, r: usize, save: bool) -> Result<(), String> {
        assert!(seq_id < self.max_seqs);
        let n_win = self.cfg.sliding_window;
        assert!(r >= n_win);
        let row_bytes = self.cfg.head_dim * 2;
        let mut snaps = self.prefix_snaps.borrow_mut();
        if snaps[seq_id].is_none() {
            if !save {
                return Err("prefix restore without snapshot".into());
            }
            let mut layers = Vec::with_capacity(self.main_kv.len());
            for kv in &self.main_kv {
                let per = |b: &Option<DevBuf>| -> Result<Option<DevBuf>, String> {
                    match b { Some(x) => Ok(Some(DevBuf::alloc(x.bytes / self.max_seqs)?)), None => Ok(None) }
                };
                layers.push(LayerSnap {
                    kv: per(&kv.comp_kv_state)?,
                    sc: per(&kv.comp_sc_state)?,
                    ikv: match &kv.idx { Some(ix) => Some(DevBuf::alloc(ix.kv_state.bytes / self.max_seqs)?), None => None },
                    isc: match &kv.idx { Some(ix) => Some(DevBuf::alloc(ix.sc_state.bytes / self.max_seqs)?), None => None },
                    ring: DevBuf::alloc(n_win * row_bytes)?,
                });
            }
            snaps[seq_id] = Some(SlotSnap { layers });
        }
        let snap = snaps[seq_id].as_ref().unwrap();
        let cp = |live: *mut c_void, sn: *mut c_void, bytes: usize| unsafe {
            if save { v4_cuda_memcpy_d2d_async(sn, live as *const c_void, bytes, self.stream); }
            else { v4_cuda_memcpy_d2d_async(live, sn as *const c_void, bytes, self.stream); }
        };
        for (li, kv) in self.main_kv.iter().enumerate() {
            let ls = &snap.layers[li];
            if let (Some(st), Some(sn)) = (&kv.comp_kv_state, &ls.kv) {
                cp(unsafe { (st.ptr as *mut u8).add(seq_id * sn.bytes) } as *mut c_void, sn.ptr, sn.bytes);
            }
            if let (Some(st), Some(sn)) = (&kv.comp_sc_state, &ls.sc) {
                cp(unsafe { (st.ptr as *mut u8).add(seq_id * sn.bytes) } as *mut c_void, sn.ptr, sn.bytes);
            }
            if let (Some(ix), Some(sn)) = (&kv.idx, &ls.ikv) {
                cp(unsafe { (ix.kv_state.ptr as *mut u8).add(seq_id * sn.bytes) } as *mut c_void, sn.ptr, sn.bytes);
            }
            if let (Some(ix), Some(sn)) = (&kv.idx, &ls.isc) {
                cp(unsafe { (ix.sc_state.ptr as *mut u8).add(seq_id * sn.bytes) } as *mut c_void, sn.ptr, sn.bytes);
            }
            // Ring rows for positions r-n_win .. r-1, row = pos % win_ring (at most two runs).
            let first = (r - n_win) % kv.win_ring;
            let run1 = n_win.min(kv.win_ring - first);
            let base = kv.kv_cache.ptr as *mut u8;
            let live1 = unsafe { base.add((seq_id * kv.kv_stride_slots + first) * row_bytes) } as *mut c_void;
            cp(live1, ls.ring.ptr, run1 * row_bytes);
            if run1 < n_win {
                let live2 = unsafe { base.add((seq_id * kv.kv_stride_slots) * row_bytes) } as *mut c_void;
                cp(live2, unsafe { (ls.ring.ptr as *mut u8).add(run1 * row_bytes) } as *mut c_void, (n_win - run1) * row_bytes);
            }
        }
        if !save {
            for kv in &self.mtp_kv {
                let per_seq = kv.kv_cache.bytes / self.max_seqs;
                unsafe {
                    v4_cuda_memset_async((kv.kv_cache.ptr as *mut u8).add(seq_id * per_seq) as *mut c_void, 0, per_seq, self.stream);
                }
            }
        }
        Ok(())
    }
    pub fn prefix_snap_save(&self, seq_id: usize, r: usize) -> Result<(), String> { self.prefix_snap_copy(seq_id, r, true) }
    pub fn prefix_snap_restore(&self, seq_id: usize, r: usize) -> Result<(), String> { self.prefix_snap_copy(seq_id, r, false) }

    pub fn reset_seq_cache(&self, seq_id: usize) -> Result<(), String> {
        assert!(seq_id < self.max_seqs);
        for kv in &self.main_kv {
            if let Some(st) = &kv.comp_kv_state {
                let per_seq = st.bytes / self.max_seqs;
                unsafe {
                    v4_cuda_memset_async(
                        (st.ptr as *mut u8).add(seq_id * per_seq) as *mut c_void,
                        0, per_seq, self.stream,
                    );
                }
            }
            if let Some(sc) = &kv.comp_sc_state {
                let per_seq = sc.bytes / self.max_seqs;
                let neg_inf = vec![f32::NEG_INFINITY; per_seq / 4];
                sc.copy_h2d(seq_id * per_seq, unsafe {
                    std::slice::from_raw_parts(neg_inf.as_ptr() as *const u8, per_seq)
                })?;
            }
            if let Some(ix) = &kv.idx {
                let per_seq = ix.kv_state.bytes / self.max_seqs;
                unsafe {
                    v4_cuda_memset_async(
                        (ix.kv_state.ptr as *mut u8).add(seq_id * per_seq) as *mut c_void,
                        0, per_seq, self.stream,
                    );
                }
                let neg_inf = vec![f32::NEG_INFINITY; per_seq / 4];
                ix.sc_state.copy_h2d(seq_id * per_seq, unsafe {
                    std::slice::from_raw_parts(neg_inf.as_ptr() as *const u8, per_seq)
                })?;
            }
        }
        for kv in &self.mtp_kv {
            let per_seq = kv.kv_cache.bytes / self.max_seqs;
            unsafe {
                v4_cuda_memset_async(
                    (kv.kv_cache.ptr as *mut u8).add(seq_id * per_seq) as *mut c_void,
                    0, per_seq, self.stream,
                );
            }
        }
        unsafe { v4_cuda_stream_sync(self.stream) };
        Ok(())
    }

    pub fn ctrl_send(&self, data: &[u8]) -> Result<(), String> {
        let rc = unsafe { roce_ctrl_send(self.roce, data.as_ptr() as *const c_void, data.len()) };
        if rc != 0 { return Err("roce_ctrl_send failed".into()); }
        Ok(())
    }

    pub fn ctrl_recv(&self, buf: &mut [u8]) -> Result<(), String> {
        let rc = unsafe { roce_ctrl_recv(self.roce, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if rc != 0 { return Err("roce_ctrl_recv failed".into()); }
        Ok(())
    }

    pub fn extract_topk_lse(&self, n: usize, inv_temps: &[f32]) -> Vec<TopKRow> {
        assert!(n > 0 && n <= 32 && inv_temps.len() == n);
        let local_vocab = self.cfg.vocab_size / 2;
        unsafe {
            v4_cuda_memcpy_h2d_async_staged(
                self.d_inv_temps.ptr,
                inv_temps.as_ptr() as *const c_void,
                n * 4,
                self.stream,
            );
            v4_topk_lse_f32(
                self.d_logits.ptr as *const f32,
                self.d_inv_temps.ptr as *const f32,
                self.d_top_vals.ptr as *mut f32,
                self.d_top_idxs.ptr as *mut i32,
                self.d_lse.ptr as *mut f32,
                n as c_int,
                local_vocab as c_int,
                TOPK_K as c_int,
                self.stream,
            );
            v4_cuda_stream_sync(self.stream);
        }
        let mut h_vals = vec![0.0f32; n * TOPK_K];
        let mut h_idxs = vec![0i32; n * TOPK_K];
        let mut h_lse = vec![0.0f32; n];
        unsafe {
            v4_cuda_memcpy_d2h(h_vals.as_mut_ptr() as *mut c_void, self.d_top_vals.ptr, n * TOPK_K * 4);
            v4_cuda_memcpy_d2h(h_idxs.as_mut_ptr() as *mut c_void, self.d_top_idxs.ptr, n * TOPK_K * 4);
            v4_cuda_memcpy_d2h(h_lse.as_mut_ptr() as *mut c_void, self.d_lse.ptr, n * 4);
        }
        let offset = (self.rank * local_vocab) as i32;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct TopKWire {
            lse: f32,
            vals: [f32; TOPK_K],
            idxs: [i32; TOPK_K],
        }
        let mut tx = Vec::with_capacity(n);
        for i in 0..n {
            let mut vals = [f32::NEG_INFINITY; TOPK_K];
            let mut idxs = [-1i32; TOPK_K];
            for k in 0..TOPK_K {
                vals[k] = h_vals[i * TOPK_K + k];
                let idx = h_idxs[i * TOPK_K + k];
                idxs[k] = if idx >= 0 { idx + offset } else { -1 };
            }
            tx.push(TopKWire { lse: h_lse[i], vals, idxs });
        }
        let mut rx = vec![TopKWire { lse: f32::NEG_INFINITY, vals: [f32::NEG_INFINITY; TOPK_K], idxs: [-1; TOPK_K] }; n];
        let rc = unsafe {
            roce_exchange_small(
                self.roce,
                tx.as_ptr() as *const c_void,
                rx.as_mut_ptr() as *mut c_void,
                n * std::mem::size_of::<TopKWire>(),
            )
        };
        assert_eq!(rc, 0, "roce_exchange_small topk_lse failed");

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = tx[i].lse;
            let b = rx[i].lse;
            let m = a.max(b);
            let lse = if m.is_finite() { m + ((a - m).exp() + (b - m).exp()).ln() } else { m };
            let mut merged: Vec<(i32, f32)> = Vec::with_capacity(TOPK_K * 2);
            for k in 0..TOPK_K {
                if tx[i].idxs[k] >= 0 { merged.push((tx[i].idxs[k], tx[i].vals[k])); }
                if rx[i].idxs[k] >= 0 { merged.push((rx[i].idxs[k], rx[i].vals[k])); }
            }
            merged.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
            merged.truncate(TOPK_K);
            out.push(TopKRow { lse, items: merged });
        }
        out
    }

    #[inline]
    fn roce_allreduce_sync(&self, bytes: usize) {
        unsafe {
            v4_cuda_stream_sync(self.stream);
            let rc = roce_exchange_bytes(self.roce, bytes);
            assert_eq!(rc, 0, "roce_exchange_bytes failed");
        }
    }

    /// Sync the compute stream, warm L2 with the next sublayer's dense weights on a
    /// side stream while the GPU would otherwise wait for RoCE, then exchange.
    fn roce_allreduce_pf(&self, bytes: usize, targets: &[&DevBuf]) {
        unsafe {
            v4_cuda_stream_sync(self.stream);
            let mut left = self.pf_bytes;
            for t in targets {
                if left == 0 { break; }
                let n = t.bytes.min(left);
                v4_l2_prefetch(t.ptr as *const c_void, n, self.pf_stream);
                left -= n;
            }
            let rc = roce_exchange_bytes(self.roce, bytes);
            assert_eq!(rc, 0, "roce_exchange_bytes failed");
        }
    }

    fn exchange_argmax(&self, n: usize) -> Vec<i32> {
        let mut h_val = vec![0.0f32; n];
        let mut h_idx = vec![0i32; n];
        unsafe {
            v4_cuda_stream_sync(self.stream);
            v4_cuda_memcpy_d2h(h_val.as_mut_ptr() as *mut c_void, self.d_max_val.ptr, n * 4);
            v4_cuda_memcpy_d2h(h_idx.as_mut_ptr() as *mut c_void, self.d_max_idx.ptr, n * 4);
        }
        let offset = (self.rank * (self.cfg.vocab_size / 2)) as i32;
        let mut tx = Vec::with_capacity(n);
        for i in 0..n {
            tx.push(ArgmaxPair { val: h_val[i], idx: h_idx[i] + offset });
        }
        let mut rx = vec![ArgmaxPair::default(); n];
        let rc = unsafe {
            roce_exchange_small(
                self.roce,
                tx.as_ptr() as *const c_void,
                rx.as_mut_ptr() as *mut c_void,
                n * std::mem::size_of::<ArgmaxPair>(),
            )
        };
        assert_eq!(rc, 0, "roce_exchange_small argmax failed");
        (0..n).map(|i| if tx[i].val >= rx[i].val { tx[i].idx } else { rx[i].idx }).collect()
    }

    fn run_layer_ffn(&self, l: &LayerWeights, b: usize, h_buf: *mut c_void) {
        let cfg = &self.cfg;
        let d_tx = unsafe { roce_tx_dev_ptr(self.roce) };
        let d_rx = unsafe { roce_rx_dev_ptr(self.roce) };
        let inter_loc = cfg.moe_inter_dim / 2;

        unsafe {
            v4_hc_pre_sinkhorn(
                h_buf, l.hc_ffn_fn.ptr as *const f32, l.hc_ffn_scale.ptr as *const f32, l.hc_ffn_base.ptr as *const f32,
                self.d_pre.ptr as *mut f32, self.d_post.ptr as *mut f32, self.d_comb.ptr as *mut f32,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.hc_sinkhorn_iters as c_int,
                cfg.norm_eps, cfg.hc_eps, self.stream,
            );
            v4_hc_reduce_rmsnorm(
                h_buf, self.d_pre.ptr as *const f32, l.ffn_norm.ptr, self.d_x_norm.ptr,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.norm_eps, self.stream,
            );
            let bias_ptr = l.gate_bias.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
            let tid_ptr = l.gate_tid2eid.as_ref().map(|t| t.ptr as *const i64).unwrap_or(std::ptr::null());
            v4_moe_gate(
                self.d_x_norm.ptr, l.gate_w.ptr, bias_ptr, tid_ptr, self.d_tok_ids.ptr as *const i32,
                self.d_top_ids.ptr as *mut i32, self.d_top_weights.ptr as *mut f32,
                b as c_int, cfg.dim as c_int, cfg.n_routed_experts as c_int, cfg.n_activated_experts as c_int,
                cfg.routed_scaling_factor, if l.is_hash { 1 } else { 0 }, self.stream,
            );
            v4_shared_fp8_w13_swiglu(
                self.d_x_norm.ptr,
                l.sh_w1.w.ptr as *const u8, l.sh_w1.s.ptr as *const u8,
                l.sh_w3.w.ptr as *const u8, l.sh_w3.s.ptr as *const u8,
                self.d_sh_inter.ptr,
                b as c_int, inter_loc as c_int, cfg.dim as c_int, cfg.swiglu_limit, self.stream,
            );
            v4_fp8_b128_gemm(
                self.d_sh_inter.ptr, l.sh_w2.w.ptr as *const u8, l.sh_w2.s.ptr as *const u8, self.d_ar_buf.ptr,
                b as c_int, cfg.dim as c_int, inter_loc as c_int, 0, self.stream,
            );
            v4_bf16_to_fp16(self.d_x_norm.ptr, self.d_x_fp16.ptr, (b * cfg.dim) as c_int, self.stream);
            v4_moe_fp4_w13_swiglu(
                self.d_x_fp16.ptr,
                l.exp_w1.ptr as *const u8, l.exp_s1.ptr as *const u8,
                l.exp_w3.ptr as *const u8, l.exp_s3.ptr as *const u8,
                self.d_top_ids.ptr as *const i32, self.d_top_weights.ptr as *const f32,
                self.d_exp_inter.ptr,
                b as c_int, cfg.n_activated_experts as c_int, inter_loc as c_int, cfg.dim as c_int,
                cfg.swiglu_limit, self.stream,
            );
            v4_moe_fp4_w2_add(
                self.d_exp_inter.ptr,
                l.exp_w2.ptr as *const u8, l.exp_s2.ptr as *const u8,
                self.d_top_ids.ptr as *const i32, self.d_ar_buf.ptr,
                b as c_int, cfg.n_activated_experts as c_int, cfg.dim as c_int, inter_loc as c_int,
                self.stream,
            );
            v4_cuda_memcpy_d2d_async(d_tx, self.d_ar_buf.ptr, b * cfg.dim * 2, self.stream);
        }
        self.roce_allreduce_sync(b * cfg.dim * 2);
        unsafe {
            v4_hc_post_add(
                self.d_ar_buf.ptr, d_rx, h_buf, h_buf,
                self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
            );
        }
    }


    /// Lightning Indexer for layer `li` (ratio-4 layers only): updates the indexer compressor and cache,
    /// then writes the top-k compressed slots per row to d_idx_topk. Returns the top-k pointer for the
    /// attention kernel, or null when the layer has no indexer (attention then reads all compressed slots).
    /// Needs d_x_norm (attention input) and d_qr (q_norm output) for this layer. `save` keeps the
    /// projected compressor inputs for speculative rollback (B <= 32 only).
    /// `select` = false skips the scoring and top-k (every row has at most index_topk compressed slots,
    /// so attention reads them all; the result is the same).
    fn enqueue_indexer(&self, li: usize, b: usize, save: bool, select: bool) -> *const i32 {
        let cfg = &self.cfg;
        let l = &self.weights.layers[li];
        let (ixw, ix) = match (&l.indexer, &self.main_kv[li].idx) {
            (Some(w), Some(c)) => (w, c),
            _ => return std::ptr::null(),
        };
        let (save_kv, save_sc) = if save {
            (ix.kv_save.ptr as *mut f32, ix.sc_save.ptr as *mut f32)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        unsafe {
            v4_compressor_step(
                self.d_x_norm.ptr,
                ixw.comp.wkv.ptr, ixw.comp.wgate.ptr, ixw.comp.ape.ptr as *const f32, ixw.comp.norm.ptr,
                self.cos_comp.ptr as *const f32, self.sin_comp.ptr as *const f32,
                ix.kv_state.ptr as *mut f32, ix.sc_state.ptr as *mut f32, ix.cache.ptr,
                self.d_pos.ptr as *const i32, self.d_seq_ids.ptr as *const i32,
                save_kv, save_sc,
                b as c_int, cfg.dim as c_int, cfg.index_head_dim as c_int, cfg.rope_head_dim as c_int,
                4, 1, 0, ix.stride as c_int, cfg.norm_eps, 1, self.stream,
            );
        }
        if !self.use_indexer || !select {
            return std::ptr::null();
        }
        unsafe {
            v4_indexer_select(
                self.d_x_norm.ptr, self.d_qr.ptr,
                ixw.wq_b.w.ptr as *const u8, ixw.wq_b.s.ptr as *const u8, ixw.weights_proj.ptr,
                self.cos_comp.ptr as *const f32, self.sin_comp.ptr as *const f32,
                self.d_pos.ptr as *const i32, self.d_seq_ids.ptr as *const i32,
                ix.cache.ptr, self.d_idx_q.ptr, self.d_idx_w.ptr as *mut f32,
                self.d_idx_scores.ptr as *mut f32, self.d_idx_topk.ptr as *mut i32,
                b as c_int, cfg.dim as c_int, cfg.q_lora_rank as c_int,
                cfg.index_n_heads as c_int, cfg.index_head_dim as c_int, cfg.rope_head_dim as c_int,
                4, cfg.index_topk as c_int,
                ix.stride as c_int, self.idx_stride as c_int, self.idx_score_rows as c_int, self.stream,
            );
        }
        self.d_idx_topk.ptr as *const i32
    }

    fn enqueue_attn_segment(&self, li: usize, b: usize, capture_main_hidden: bool, idx_select: bool) {
        let cfg = &self.cfg;
        let l = &self.weights.layers[li];
        let kv = &self.main_kv[li];
        let local_heads = cfg.n_heads / 2;
        let local_groups = cfg.o_groups / 2;
        let d_tx = unsafe { roce_tx_dev_ptr(self.roce) };
        let d_rx = unsafe { roce_rx_dev_ptr(self.roce) };
        let (cos_p, sin_p) = if l.compress_ratio > 0 {
            (self.cos_comp.ptr as *const f32, self.sin_comp.ptr as *const f32)
        } else {
            (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
        };

        unsafe {
            if li == 0 {
                v4_embed_hc_expand(
                    self.weights.embed.ptr, self.d_tok_ids.ptr as *const i32, self.d_h.ptr,
                    b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
                );
            } else {
                // Fuse previous layer's FFN hc_post_add + optional DSpark target store!
                v4_hc_post_add(
                    self.d_ar_buf.ptr, d_rx, self.d_h.ptr, self.d_h.ptr,
                    self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                    b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
                );
                if capture_main_hidden {
                    if let Some(slot) = cfg.dspark_target_layer_ids.iter().position(|&id| id == li - 1) {
                        v4_hc_mean_store(
                            self.d_h.ptr, self.d_main_hidden.ptr,
                            b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int,
                            slot as c_int, cfg.dspark_target_layer_ids.len() as c_int, self.stream,
                        );
                    }
                }
            }
            v4_hc_pre_sinkhorn(
                self.d_h.ptr, l.hc_attn_fn.ptr as *const f32, l.hc_attn_scale.ptr as *const f32, l.hc_attn_base.ptr as *const f32,
                self.d_pre.ptr as *mut f32, self.d_post.ptr as *mut f32, self.d_comb.ptr as *mut f32,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.hc_sinkhorn_iters as c_int,
                cfg.norm_eps, cfg.hc_eps, self.stream,
            );
            v4_hc_reduce_rmsnorm(
                self.d_h.ptr, self.d_pre.ptr as *const f32, l.attn_norm.ptr, self.d_x_norm.ptr,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.norm_eps, self.stream,
            );
            v4_fp8_b128_gemm(
                self.d_x_norm.ptr, l.wq_a.w.ptr as *const u8, l.wq_a.s.ptr as *const u8, self.d_qr.ptr,
                b as c_int, cfg.q_lora_rank as c_int, cfg.dim as c_int, 0, self.stream,
            );
            v4_rmsnorm_bf16(self.d_qr.ptr, l.q_norm.ptr, self.d_qr.ptr, b as c_int, cfg.q_lora_rank as c_int, cfg.norm_eps, self.stream);
            v4_fp8_b128_gemm(
                self.d_qr.ptr, l.wq_b.w.ptr as *const u8, l.wq_b.s.ptr as *const u8, self.d_q.ptr,
                b as c_int, (local_heads * cfg.head_dim) as c_int, cfg.q_lora_rank as c_int, 0, self.stream,
            );
            v4_q_norm_rope(
                self.d_q.ptr, cos_p, sin_p, self.d_pos.ptr as *const i32,
                b as c_int, local_heads as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int, cfg.norm_eps, self.stream,
            );
            v4_fp8_b128_gemm(
                self.d_x_norm.ptr, l.wkv.w.ptr as *const u8, l.wkv.s.ptr as *const u8, self.d_kv_cur.ptr,
                b as c_int, cfg.head_dim as c_int, cfg.dim as c_int, 0, self.stream,
            );
            v4_kv_norm_rope_store(
                self.d_kv_cur.ptr, l.kv_norm.ptr, cos_p, sin_p, self.d_pos.ptr as *const i32,
                kv.kv_cache.ptr, self.d_seq_ids.ptr as *const i32,
                b as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                kv.win_ring as c_int, kv.kv_stride_slots as c_int, cfg.norm_eps, self.stream,
            );
            if let Some(comp) = &l.compressor {
                let (save_kv, save_sc) = if capture_main_hidden {
                    (
                        kv.comp_tmp_kv_save.as_ref().unwrap().ptr as *mut f32,
                        kv.comp_tmp_sc_save.as_ref().unwrap().ptr as *mut f32,
                    )
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut())
                };
                v4_compressor_step(
                    self.d_x_norm.ptr,
                    comp.wkv.ptr, comp.wgate.ptr, comp.ape.ptr as *const f32, comp.norm.ptr,
                    cos_p, sin_p,
                    kv.comp_kv_state.as_ref().unwrap().ptr as *mut f32,
                    kv.comp_sc_state.as_ref().unwrap().ptr as *mut f32,
                    kv.kv_cache.ptr,
                    self.d_pos.ptr as *const i32, self.d_seq_ids.ptr as *const i32,
                    save_kv, save_sc,
                    b as c_int, cfg.dim as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                    comp.ratio as c_int, if comp.overlap { 1 } else { 0 },
                    kv.win_ring as c_int, kv.kv_stride_slots as c_int, cfg.norm_eps, 0, self.stream,
                );
            }
            let topk_ptr = self.enqueue_indexer(li, b, capture_main_hidden, idx_select);
            v4_mqa_attn_irope(
                self.d_q.ptr, kv.kv_cache.ptr, l.attn_sink.ptr as *const f32,
                cos_p, sin_p,
                self.d_pos.ptr as *const i32, self.d_seq_ids.ptr as *const i32, self.d_seq_lens.ptr as *const i32,
                self.d_o.ptr,
                b as c_int, local_heads as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                cfg.sliding_window as c_int, kv.win_ring as c_int, l.compress_ratio as c_int, kv.kv_stride_slots as c_int,
                topk_ptr, cfg.index_topk as c_int, self.stream,
            );
            v4_grouped_wo_a_fp8(
                self.d_o.ptr, l.wo_a.w.ptr as *const u8, l.wo_a.s.ptr as *const u8, self.d_o_proj.ptr,
                b as c_int, local_groups as c_int, cfg.o_lora_rank as c_int, cfg.dim as c_int, self.stream,
            );
            v4_fp8_b128_gemm(
                self.d_o_proj.ptr, l.wo_b.w.ptr as *const u8, l.wo_b.s.ptr as *const u8, self.d_ar_buf.ptr,
                b as c_int, cfg.dim as c_int, (local_groups * cfg.o_lora_rank) as c_int, 0, self.stream,
            );
            v4_cuda_memcpy_d2d_async(d_tx, self.d_ar_buf.ptr, b * cfg.dim * 2, self.stream);
        }
    }

    fn enqueue_ffn_segment(&self, li: usize, b: usize) {
        let cfg = &self.cfg;
        let l = &self.weights.layers[li];
        let d_tx = unsafe { roce_tx_dev_ptr(self.roce) };
        let d_rx = unsafe { roce_rx_dev_ptr(self.roce) };
        let inter_loc = cfg.moe_inter_dim / 2;

        unsafe {
            v4_hc_post_add(
                self.d_ar_buf.ptr, d_rx, self.d_h.ptr, self.d_h.ptr,
                self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
            );
            v4_hc_pre_sinkhorn(
                self.d_h.ptr, l.hc_ffn_fn.ptr as *const f32, l.hc_ffn_scale.ptr as *const f32, l.hc_ffn_base.ptr as *const f32,
                self.d_pre.ptr as *mut f32, self.d_post.ptr as *mut f32, self.d_comb.ptr as *mut f32,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.hc_sinkhorn_iters as c_int,
                cfg.norm_eps, cfg.hc_eps, self.stream,
            );
            v4_hc_reduce_rmsnorm(
                self.d_h.ptr, self.d_pre.ptr as *const f32, l.ffn_norm.ptr, self.d_x_norm.ptr,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.norm_eps, self.stream,
            );
            let bias_ptr = l.gate_bias.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
            let tid_ptr = l.gate_tid2eid.as_ref().map(|t| t.ptr as *const i64).unwrap_or(std::ptr::null());
            v4_moe_gate(
                self.d_x_norm.ptr, l.gate_w.ptr, bias_ptr, tid_ptr, self.d_tok_ids.ptr as *const i32,
                self.d_top_ids.ptr as *mut i32, self.d_top_weights.ptr as *mut f32,
                b as c_int, cfg.dim as c_int, cfg.n_routed_experts as c_int, cfg.n_activated_experts as c_int,
                cfg.routed_scaling_factor, if l.is_hash { 1 } else { 0 }, self.stream,
            );
            v4_shared_fp8_w13_swiglu(
                self.d_x_norm.ptr, l.sh_w1.w.ptr as *const u8, l.sh_w1.s.ptr as *const u8,
                l.sh_w3.w.ptr as *const u8, l.sh_w3.s.ptr as *const u8, self.d_sh_inter.ptr,
                b as c_int, inter_loc as c_int, cfg.dim as c_int, cfg.swiglu_limit, self.stream,
            );
            v4_fp8_b128_gemm(
                self.d_sh_inter.ptr, l.sh_w2.w.ptr as *const u8, l.sh_w2.s.ptr as *const u8, self.d_ar_buf.ptr,
                b as c_int, cfg.dim as c_int, inter_loc as c_int, 0, self.stream,
            );
            v4_bf16_to_fp16(self.d_x_norm.ptr, self.d_x_fp16.ptr, (b * cfg.dim) as c_int, self.stream);
            v4_moe_fp4_w13_swiglu(
                self.d_x_fp16.ptr, l.exp_w1.ptr as *const u8, l.exp_s1.ptr as *const u8,
                l.exp_w3.ptr as *const u8, l.exp_s3.ptr as *const u8,
                self.d_top_ids.ptr as *const i32, self.d_top_weights.ptr as *const f32,
                self.d_exp_inter.ptr, b as c_int, cfg.n_activated_experts as c_int,
                inter_loc as c_int, cfg.dim as c_int, cfg.swiglu_limit, self.stream,
            );
            v4_moe_fp4_w2_add(
                self.d_exp_inter.ptr, l.exp_w2.ptr as *const u8, l.exp_s2.ptr as *const u8,
                self.d_top_ids.ptr as *const i32, self.d_ar_buf.ptr,
                b as c_int, cfg.n_activated_experts as c_int, cfg.dim as c_int, inter_loc as c_int, self.stream,
            );
            v4_cuda_memcpy_d2d_async(d_tx, self.d_ar_buf.ptr, b * cfg.dim * 2, self.stream);
        }
    }

    fn enqueue_head_segment(&self, b: usize, capture_main_hidden: bool) {
        let cfg = &self.cfg;
        let d_rx = unsafe { roce_rx_dev_ptr(self.roce) };
        unsafe {
            v4_hc_post_add(
                self.d_ar_buf.ptr, d_rx, self.d_h.ptr, self.d_h.ptr,
                self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
            );
            if capture_main_hidden {
                let last_li = cfg.n_layers - 1;
                if let Some(slot) = cfg.dspark_target_layer_ids.iter().position(|&id| id == last_li) {
                    v4_hc_mean_store(
                        self.d_h.ptr, self.d_main_hidden.ptr,
                        b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int,
                        slot as c_int, cfg.dspark_target_layer_ids.len() as c_int, self.stream,
                    );
                }
            }
            v4_hc_head_rmsnorm(
                self.d_h.ptr,
                self.weights.hc_head_fn.ptr as *const f32,
                self.weights.hc_head_scale.ptr as *const f32,
                self.weights.hc_head_base.ptr as *const f32,
                self.weights.norm.ptr, self.d_x_norm.ptr,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int,
                cfg.norm_eps, cfg.hc_eps, self.stream,
            );
            let logits_ptr = if b <= 32 { self.d_logits.ptr as *mut f32 } else { std::ptr::null_mut() };
            v4_bf16_lm_head(
                self.d_x_norm.ptr, self.weights.head.ptr,
                logits_ptr,
                self.d_max_val.ptr as *mut f32,
                self.d_max_idx.ptr as *mut i32,
                b as c_int, (cfg.vocab_size / 2) as c_int, cfg.dim as c_int, self.stream,
            );
        }
    }

    fn capture_main_graphs(&self, b: usize, capture_main_hidden: bool, idx_select: bool) -> MainGraphSet {
        let n_layers = self.cfg.n_layers;
        let mut attn_graphs = Vec::with_capacity(n_layers);
        let mut ffn_graphs = Vec::with_capacity(n_layers);
        unsafe { v4_cuda_stream_sync(self.stream) };

        for li in 0..n_layers {
            unsafe {
                assert_eq!(v4_cuda_stream_begin_capture(self.stream), 0);
                self.enqueue_attn_segment(li, b, capture_main_hidden, idx_select);
                let g = v4_cuda_stream_end_capture_instantiate(self.stream);
                assert!(!g.is_null(), "attn graph capture failed at layer {li}");
                attn_graphs.push(g);

                assert_eq!(v4_cuda_stream_begin_capture(self.stream), 0);
                self.enqueue_ffn_segment(li, b);
                let gf = v4_cuda_stream_end_capture_instantiate(self.stream);
                assert!(!gf.is_null(), "ffn graph capture failed at layer {li}");
                ffn_graphs.push(gf);
            }
        }
        let head_graph = unsafe {
            assert_eq!(v4_cuda_stream_begin_capture(self.stream), 0);
            self.enqueue_head_segment(b, capture_main_hidden);
            let gh = v4_cuda_stream_end_capture_instantiate(self.stream);
            assert!(!gh.is_null(), "head graph capture failed");
            gh
        };
        MainGraphSet { attn_graphs, ffn_graphs, head_graph }
    }

    pub fn forward_main(
        &self,
        tok_ids: &[i32],
        pos: &[i32],
        seq_ids: &[i32],
        seq_lens: &[i32],
        capture_main_hidden: bool,
        profile_breakdown: bool,
    ) -> Vec<i32> {
        self.forward_main_ex(tok_ids, pos, seq_ids, seq_lens, capture_main_hidden, profile_breakdown, 2)
    }

    // logits_mode: 0 = skip LM head (prefill non-final chunk), 1 = last token only (prefill final chunk), 2 = all tokens
    pub fn forward_main_ex(
        &self,
        tok_ids: &[i32],
        pos: &[i32],
        seq_ids: &[i32],
        seq_lens: &[i32],
        capture_main_hidden: bool,
        profile_breakdown: bool,
        logits_mode: u8,
    ) -> Vec<i32> {
        let b = tok_ids.len();
        assert!(b > 0 && b <= self.max_batch);
        let cfg = &self.cfg;
        // Indexer top-k only matters once a row has more than index_topk compressed (ratio-4) slots.
        let idx_select = self.use_indexer
            && pos.iter().any(|&p| (p.max(0) as usize + 1) / 4 > cfg.index_topk);
        let local_heads = cfg.n_heads / 2;
        let local_groups = cfg.o_groups / 2;
        let d_tx = unsafe { roce_tx_dev_ptr(self.roce) };
        let d_rx = unsafe { roce_rx_dev_ptr(self.roce) };

        unsafe {
            v4_cuda_memcpy_h2d_async_staged(self.d_tok_ids.ptr, tok_ids.as_ptr() as *const c_void, b * 4, self.stream);
            v4_cuda_memcpy_h2d_async_staged(self.d_pos.ptr, pos.as_ptr() as *const c_void, b * 4, self.stream);
            v4_cuda_memcpy_h2d_async_staged(self.d_seq_ids.ptr, seq_ids.as_ptr() as *const c_void, b * 4, self.stream);
            v4_cuda_memcpy_h2d_async_staged(self.d_seq_lens.ptr, seq_lens.as_ptr() as *const c_void, b * 4, self.stream);
        }

        if self.use_graphs && !profile_breakdown && logits_mode == 2 && b <= 32 {
            let key = (b, capture_main_hidden, idx_select);
            if !self.graphs.borrow().contains_key(&key) {
                let gset = self.capture_main_graphs(b, capture_main_hidden, idx_select);
                self.graphs.borrow_mut().insert(key, gset);
            }
            let gmap = self.graphs.borrow();
            let gset = &gmap[&key];
            let ar_bytes = b * cfg.dim * 2;
            for li in 0..cfg.n_layers {
                unsafe { v4_cuda_graph_launch(gset.attn_graphs[li], self.stream) };
                if self.pf_bytes > 0 {
                    let l = &self.weights.layers[li];
                    self.roce_allreduce_pf(ar_bytes, &[&l.sh_w1.w, &l.sh_w3.w, &l.sh_w2.w, &l.wo_b.w]);
                } else { self.roce_allreduce_sync(ar_bytes); }
                unsafe { v4_cuda_graph_launch(gset.ffn_graphs[li], self.stream) };
                if self.pf_bytes > 0 && li + 1 < cfg.n_layers {
                    let l = &self.weights.layers[li + 1];
                    self.roce_allreduce_pf(ar_bytes, &[&l.wq_a.w, &l.wkv.w, &l.wq_b.w, &l.wo_a.w]);
                } else { self.roce_allreduce_sync(ar_bytes); }
            }
            unsafe { v4_cuda_graph_launch(gset.head_graph, self.stream) };
            return self.exchange_argmax(b);
        }

        unsafe {
            v4_embed_hc_expand(
                self.weights.embed.ptr, self.d_tok_ids.ptr as *const i32, self.d_h.ptr,
                b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
            );
        }

        let (mut t_hc_a, mut t_qkv, mut t_comp, mut t_mqa, mut t_wo, mut t_roce_a) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut t_gate, mut t_sh, mut t_w13, mut t_w2, mut t_roce_f) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let tick = |en: bool, s: CudaStream| -> Option<Instant> {
            if en { unsafe { v4_cuda_stream_sync(s) }; Some(Instant::now()) } else { None }
        };
        let tock = |t: Option<Instant>, acc: &mut f64, s: CudaStream| {
            if let Some(t0) = t { unsafe { v4_cuda_stream_sync(s) }; *acc += t0.elapsed().as_secs_f64() * 1000.0; }
        };

        for (li, l) in self.weights.layers.iter().enumerate() {
            let kv = &self.main_kv[li];
            let (cos_p, sin_p) = if l.compress_ratio > 0 {
                (self.cos_comp.ptr as *const f32, self.sin_comp.ptr as *const f32)
            } else {
                (self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32)
            };

            let t0 = tick(profile_breakdown, self.stream);
            unsafe {
                v4_hc_pre_sinkhorn(
                    self.d_h.ptr, l.hc_attn_fn.ptr as *const f32, l.hc_attn_scale.ptr as *const f32, l.hc_attn_base.ptr as *const f32,
                    self.d_pre.ptr as *mut f32, self.d_post.ptr as *mut f32, self.d_comb.ptr as *mut f32,
                    b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.hc_sinkhorn_iters as c_int,
                    cfg.norm_eps, cfg.hc_eps, self.stream,
                );
                v4_hc_reduce_rmsnorm(
                    self.d_h.ptr, self.d_pre.ptr as *const f32, l.attn_norm.ptr, self.d_x_norm.ptr,
                    b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.norm_eps, self.stream,
                );
            }
            tock(t0, &mut t_hc_a, self.stream);

            let t0 = tick(profile_breakdown, self.stream);
            unsafe {
                v4_fp8_b128_gemm(
                    self.d_x_norm.ptr, l.wq_a.w.ptr as *const u8, l.wq_a.s.ptr as *const u8, self.d_qr.ptr,
                    b as c_int, cfg.q_lora_rank as c_int, cfg.dim as c_int, 0, self.stream,
                );
                v4_rmsnorm_bf16(self.d_qr.ptr, l.q_norm.ptr, self.d_qr.ptr, b as c_int, cfg.q_lora_rank as c_int, cfg.norm_eps, self.stream);
                v4_fp8_b128_gemm(
                    self.d_qr.ptr, l.wq_b.w.ptr as *const u8, l.wq_b.s.ptr as *const u8, self.d_q.ptr,
                    b as c_int, (local_heads * cfg.head_dim) as c_int, cfg.q_lora_rank as c_int, 0, self.stream,
                );
                v4_q_norm_rope(
                    self.d_q.ptr, cos_p, sin_p, self.d_pos.ptr as *const i32,
                    b as c_int, local_heads as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int, cfg.norm_eps, self.stream,
                );
                v4_fp8_b128_gemm(
                    self.d_x_norm.ptr, l.wkv.w.ptr as *const u8, l.wkv.s.ptr as *const u8, self.d_kv_cur.ptr,
                    b as c_int, cfg.head_dim as c_int, cfg.dim as c_int, 0, self.stream,
                );
                v4_kv_norm_rope_store(
                    self.d_kv_cur.ptr, l.kv_norm.ptr, cos_p, sin_p, self.d_pos.ptr as *const i32,
                    kv.kv_cache.ptr, self.d_seq_ids.ptr as *const i32,
                    b as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                    kv.win_ring as c_int, kv.kv_stride_slots as c_int, cfg.norm_eps, self.stream,
                );
            }
            tock(t0, &mut t_qkv, self.stream);

            let t0 = tick(profile_breakdown, self.stream);
            if let Some(comp) = &l.compressor {
                let (save_kv, save_sc) = if capture_main_hidden && b <= 32 {
                    (
                        kv.comp_tmp_kv_save.as_ref().unwrap().ptr as *mut f32,
                        kv.comp_tmp_sc_save.as_ref().unwrap().ptr as *mut f32,
                    )
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut())
                };
                unsafe {
                    v4_compressor_step(
                        self.d_x_norm.ptr,
                        comp.wkv.ptr, comp.wgate.ptr, comp.ape.ptr as *const f32, comp.norm.ptr,
                        cos_p, sin_p,
                        kv.comp_kv_state.as_ref().unwrap().ptr as *mut f32,
                        kv.comp_sc_state.as_ref().unwrap().ptr as *mut f32,
                        kv.kv_cache.ptr,
                        self.d_pos.ptr as *const i32, self.d_seq_ids.ptr as *const i32,
                        save_kv, save_sc,
                        b as c_int, cfg.dim as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                        comp.ratio as c_int, if comp.overlap { 1 } else { 0 },
                        kv.win_ring as c_int, kv.kv_stride_slots as c_int, cfg.norm_eps, 0, self.stream,
                    );
                }
            }
            let topk_ptr = self.enqueue_indexer(li, b, capture_main_hidden && b <= 32, idx_select);
            tock(t0, &mut t_comp, self.stream);

            let t0 = tick(profile_breakdown, self.stream);
            unsafe {
                v4_mqa_attn_irope(
                    self.d_q.ptr, kv.kv_cache.ptr, l.attn_sink.ptr as *const f32,
                    cos_p, sin_p,
                    self.d_pos.ptr as *const i32, self.d_seq_ids.ptr as *const i32, self.d_seq_lens.ptr as *const i32,
                    self.d_o.ptr,
                    b as c_int, local_heads as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                    cfg.sliding_window as c_int, kv.win_ring as c_int, l.compress_ratio as c_int, kv.kv_stride_slots as c_int,
                    topk_ptr, cfg.index_topk as c_int, self.stream,
                );
            }
            tock(t0, &mut t_mqa, self.stream);

            let t0 = tick(profile_breakdown, self.stream);
            unsafe {
                v4_grouped_wo_a_fp8(
                    self.d_o.ptr, l.wo_a.w.ptr as *const u8, l.wo_a.s.ptr as *const u8, self.d_o_proj.ptr,
                    b as c_int, local_groups as c_int, cfg.o_lora_rank as c_int, cfg.dim as c_int, self.stream,
                );
                v4_fp8_b128_gemm(
                    self.d_o_proj.ptr, l.wo_b.w.ptr as *const u8, l.wo_b.s.ptr as *const u8, self.d_ar_buf.ptr,
                    b as c_int, cfg.dim as c_int, (local_groups * cfg.o_lora_rank) as c_int, 0, self.stream,
                );
                v4_cuda_memcpy_d2d_async(d_tx, self.d_ar_buf.ptr, b * cfg.dim * 2, self.stream);
                }
                tock(t0, &mut t_wo, self.stream);

                let tr = if profile_breakdown { Some(Instant::now()) } else { None };
                self.roce_allreduce_sync(b * cfg.dim * 2);
                if let Some(t) = tr { t_roce_a += t.elapsed().as_secs_f64() * 1000.0; }
                unsafe {
                v4_hc_post_add(
                    self.d_ar_buf.ptr, d_rx, self.d_h.ptr, self.d_h.ptr,
                    self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                    b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
                );
                }

                if !profile_breakdown {
                self.run_layer_ffn(l, b, self.d_h.ptr);
                } else {
                let inter_loc = cfg.moe_inter_dim / 2;
                let t0 = tick(true, self.stream);
                unsafe {
                    v4_hc_pre_sinkhorn(
                        self.d_h.ptr, l.hc_ffn_fn.ptr as *const f32, l.hc_ffn_scale.ptr as *const f32, l.hc_ffn_base.ptr as *const f32,
                        self.d_pre.ptr as *mut f32, self.d_post.ptr as *mut f32, self.d_comb.ptr as *mut f32,
                        b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.hc_sinkhorn_iters as c_int,
                        cfg.norm_eps, cfg.hc_eps, self.stream,
                    );
                    v4_hc_reduce_rmsnorm(
                        self.d_h.ptr, self.d_pre.ptr as *const f32, l.ffn_norm.ptr, self.d_x_norm.ptr,
                        b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.norm_eps, self.stream,
                    );
                    let bias_ptr = l.gate_bias.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
                    let tid_ptr = l.gate_tid2eid.as_ref().map(|t| t.ptr as *const i64).unwrap_or(std::ptr::null());
                    v4_moe_gate(
                        self.d_x_norm.ptr, l.gate_w.ptr, bias_ptr, tid_ptr, self.d_tok_ids.ptr as *const i32,
                        self.d_top_ids.ptr as *mut i32, self.d_top_weights.ptr as *mut f32,
                        b as c_int, cfg.dim as c_int, cfg.n_routed_experts as c_int, cfg.n_activated_experts as c_int,
                        cfg.routed_scaling_factor, if l.is_hash { 1 } else { 0 }, self.stream,
                    );
                }
                tock(t0, &mut t_gate, self.stream);

                let t0 = tick(true, self.stream);
                unsafe {
                    v4_shared_fp8_w13_swiglu(
                        self.d_x_norm.ptr, l.sh_w1.w.ptr as *const u8, l.sh_w1.s.ptr as *const u8,
                        l.sh_w3.w.ptr as *const u8, l.sh_w3.s.ptr as *const u8, self.d_sh_inter.ptr,
                        b as c_int, inter_loc as c_int, cfg.dim as c_int, cfg.swiglu_limit, self.stream,
                    );
                    v4_fp8_b128_gemm(
                        self.d_sh_inter.ptr, l.sh_w2.w.ptr as *const u8, l.sh_w2.s.ptr as *const u8, self.d_ar_buf.ptr,
                        b as c_int, cfg.dim as c_int, inter_loc as c_int, 0, self.stream,
                    );
                }
                tock(t0, &mut t_sh, self.stream);

                let t0 = tick(true, self.stream);
                unsafe {
                    v4_bf16_to_fp16(self.d_x_norm.ptr, self.d_x_fp16.ptr, (b * cfg.dim) as c_int, self.stream);
                    v4_moe_fp4_w13_swiglu(
                        self.d_x_fp16.ptr, l.exp_w1.ptr as *const u8, l.exp_s1.ptr as *const u8,
                        l.exp_w3.ptr as *const u8, l.exp_s3.ptr as *const u8,
                        self.d_top_ids.ptr as *const i32, self.d_top_weights.ptr as *const f32,
                        self.d_exp_inter.ptr, b as c_int, cfg.n_activated_experts as c_int,
                        inter_loc as c_int, cfg.dim as c_int, cfg.swiglu_limit, self.stream,
                    );
                }
                tock(t0, &mut t_w13, self.stream);

                let t0 = tick(true, self.stream);
                unsafe {
                    v4_moe_fp4_w2_add(
                        self.d_exp_inter.ptr, l.exp_w2.ptr as *const u8, l.exp_s2.ptr as *const u8,
                        self.d_top_ids.ptr as *const i32, self.d_ar_buf.ptr,
                        b as c_int, cfg.n_activated_experts as c_int, cfg.dim as c_int, inter_loc as c_int, self.stream,
                    );
                    v4_cuda_memcpy_d2d_async(d_tx, self.d_ar_buf.ptr, b * cfg.dim * 2, self.stream);
                }
                tock(t0, &mut t_w2, self.stream);

                let tr = Instant::now();
                self.roce_allreduce_sync(b * cfg.dim * 2);
                t_roce_f += tr.elapsed().as_secs_f64() * 1000.0;
                unsafe {
                    v4_hc_post_add(
                        self.d_ar_buf.ptr, d_rx, self.d_h.ptr, self.d_h.ptr,
                        self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                        b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
                    );
                }
            }

            if capture_main_hidden {
                if let Some(slot) = cfg.dspark_target_layer_ids.iter().position(|&id| id == li) {
                    unsafe {
                        v4_hc_mean_store(
                            self.d_h.ptr, self.d_main_hidden.ptr,
                            b as c_int, cfg.dim as c_int, cfg.hc_mult as c_int,
                            slot as c_int, cfg.dspark_target_layer_ids.len() as c_int, self.stream,
                        );
                    }
                }
            }
        }

        if logits_mode == 0 {
            if profile_breakdown && self.rank == 0 {
                let tot = t_hc_a + t_qkv + t_comp + t_mqa + t_wo + t_roce_a + t_gate + t_sh + t_w13 + t_w2 + t_roce_f;
                eprintln!(
                    "[profile PREFILL B={b}] hc_a={t_hc_a:.1} qkv={t_qkv:.1} comp={t_comp:.1} mqa={t_mqa:.1} wo={t_wo:.1} roce_a={t_roce_a:.1} | gate={t_gate:.1} sh={t_sh:.1} w13={t_w13:.1} w2={t_w2:.1} roce_f={t_roce_f:.1} => {tot:.1}ms"
                );
            }
            return Vec::new();
        }
        let th = if profile_breakdown { Some(Instant::now()) } else { None };
        let (h_ptr, b_head) = if logits_mode == 1 {
            let off = (b - 1) * cfg.hc_mult * cfg.dim * 2;
            (unsafe { (self.d_h.ptr as *const u8).add(off) as *const c_void }, 1usize)
        } else {
            (self.d_h.ptr as *const c_void, b)
        };
        unsafe {
            v4_hc_head_rmsnorm(
                h_ptr,
                self.weights.hc_head_fn.ptr as *const f32,
                self.weights.hc_head_scale.ptr as *const f32,
                self.weights.hc_head_base.ptr as *const f32,
                self.weights.norm.ptr,
                self.d_x_norm.ptr,
                b_head as c_int, cfg.dim as c_int, cfg.hc_mult as c_int,
                cfg.norm_eps, cfg.hc_eps, self.stream,
            );
            let logits_ptr = if b_head <= 32 { self.d_logits.ptr as *mut f32 } else { std::ptr::null_mut() };
            v4_bf16_lm_head(
                self.d_x_norm.ptr, self.weights.head.ptr,
                logits_ptr,
                self.d_max_val.ptr as *mut f32,
                self.d_max_idx.ptr as *mut i32,
                b_head as c_int, (cfg.vocab_size / 2) as c_int, cfg.dim as c_int, self.stream,
            );
        }
        let next_toks = self.exchange_argmax(b_head);
        if let Some(t) = th {
            let head_ms = t.elapsed().as_secs_f64() * 1000.0;
            let tot = t_hc_a + t_qkv + t_comp + t_mqa + t_wo + t_roce_a + t_gate + t_sh + t_w13 + t_w2 + t_roce_f + head_ms;
            if self.rank == 0 {
                eprintln!(
                    "[profile B={b}] hc_a={t_hc_a:.2} qkv={t_qkv:.2} comp={t_comp:.2} mqa={t_mqa:.2} wo={t_wo:.2} roce_a={t_roce_a:.2} | gate={t_gate:.2} sh={t_sh:.2} w13={t_w13:.2} w2={t_w2:.2} roce_f={t_roce_f:.2} | head={head_ms:.2} => {tot:.2}ms"
                );
            }
        }
        next_toks
    }

    fn enqueue_mtp_update_kv(&self, n: usize) {
        let extra = self.weights.mtp_extra.as_ref().expect("MTP weights not loaded");
        let cfg = &self.cfg;
        let in_dim = cfg.dim * cfg.dspark_target_layer_ids.len();
        unsafe {
            v4_fp8_b128_gemm(
                self.d_main_hidden.ptr,
                extra.main_proj.w.ptr as *const u8, extra.main_proj.s.ptr as *const u8,
                self.d_main_x.ptr,
                n as c_int, cfg.dim as c_int, in_dim as c_int, 0, self.stream,
            );
            v4_rmsnorm_bf16(
                self.d_main_x.ptr, extra.main_norm.ptr, self.d_main_x.ptr,
                n as c_int, cfg.dim as c_int, cfg.norm_eps, self.stream,
            );
            for (mi, ml) in self.weights.mtp_layers.iter().enumerate() {
                v4_fp8_b128_gemm(
                    self.d_main_x.ptr, ml.wkv.w.ptr as *const u8, ml.wkv.s.ptr as *const u8, self.d_kv_cur.ptr,
                    n as c_int, cfg.head_dim as c_int, cfg.dim as c_int, 0, self.stream,
                );
                v4_kv_norm_rope_store(
                    self.d_kv_cur.ptr, ml.kv_norm.ptr,
                    self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32,
                    self.d_pos.ptr as *const i32,
                    self.mtp_kv[mi].kv_cache.ptr, self.d_seq_ids.ptr as *const i32,
                    n as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                    cfg.sliding_window as c_int, self.mtp_kv[mi].kv_stride_slots as c_int, cfg.norm_eps, self.stream,
                );
            }
        }
    }

    pub fn mtp_update_kv(&self, main_positions: &[i32], main_seq_ids: &[i32]) {
        let n = main_positions.len();
        if n == 0 { return; }
        unsafe {
            v4_cuda_memcpy_h2d_async_staged(self.d_pos.ptr, main_positions.as_ptr() as *const c_void, n * 4, self.stream);
            v4_cuda_memcpy_h2d_async_staged(self.d_seq_ids.ptr, main_seq_ids.as_ptr() as *const c_void, n * 4, self.stream);
        }
        if self.use_graphs && n <= 32 {
            if !self.mtp_kv_graphs.borrow().contains_key(&n) {
                unsafe {
                    v4_cuda_stream_sync(self.stream);
                    assert_eq!(v4_cuda_stream_begin_capture(self.stream), 0);
                    self.enqueue_mtp_update_kv(n);
                    let g = v4_cuda_stream_end_capture_instantiate(self.stream);
                    assert!(!g.is_null(), "mtp_update_kv graph capture failed");
                    self.mtp_kv_graphs.borrow_mut().insert(n, g);
                }
            }
            let g = self.mtp_kv_graphs.borrow()[&n];
            unsafe { v4_cuda_graph_launch(g, self.stream) };
        } else {
            self.enqueue_mtp_update_kv(n);
        }
    }

    fn capture_mtp_graphs(&self, b_seq: usize) -> MainGraphSet {
        let extra = self.weights.mtp_extra.as_ref().expect("MTP weights not loaded");
        let cfg = &self.cfg;
        let blk = cfg.dspark_block_size;
        let b_tot = b_seq * blk;
        let local_heads = cfg.n_heads / 2;
        let local_groups = cfg.o_groups / 2;
        let local_vocab = cfg.vocab_size / 2;
        let inter_loc = cfg.moe_inter_dim / 2;
        let d_tx = unsafe { roce_tx_dev_ptr(self.roce) };
        let d_rx = unsafe { roce_rx_dev_ptr(self.roce) };

        let mut attn_graphs = Vec::with_capacity(self.weights.mtp_layers.len());
        let mut ffn_graphs = Vec::with_capacity(self.weights.mtp_layers.len());
        unsafe { v4_cuda_stream_sync(self.stream) };

        for (mi, ml) in self.weights.mtp_layers.iter().enumerate() {
            unsafe {
                assert_eq!(v4_cuda_stream_begin_capture(self.stream), 0);
                if mi == 0 {
                    v4_embed_hc_expand(
                        self.weights.embed.ptr, self.d_tok_ids.ptr as *const i32, self.d_mtp_h.ptr,
                        b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
                    );
                } else {
                    v4_hc_post_add(
                        self.d_ar_buf.ptr, d_rx, self.d_mtp_h.ptr, self.d_mtp_h.ptr,
                        self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                        b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
                    );
                }
                v4_hc_pre_sinkhorn(
                    self.d_mtp_h.ptr, ml.hc_attn_fn.ptr as *const f32, ml.hc_attn_scale.ptr as *const f32, ml.hc_attn_base.ptr as *const f32,
                    self.d_pre.ptr as *mut f32, self.d_post.ptr as *mut f32, self.d_comb.ptr as *mut f32,
                    b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.hc_sinkhorn_iters as c_int,
                    cfg.norm_eps, cfg.hc_eps, self.stream,
                );
                v4_hc_reduce_rmsnorm(
                    self.d_mtp_h.ptr, self.d_pre.ptr as *const f32, ml.attn_norm.ptr, self.d_x_norm.ptr,
                    b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.norm_eps, self.stream,
                );
                v4_fp8_b128_gemm(
                    self.d_x_norm.ptr, ml.wq_a.w.ptr as *const u8, ml.wq_a.s.ptr as *const u8, self.d_qr.ptr,
                    b_tot as c_int, cfg.q_lora_rank as c_int, cfg.dim as c_int, 0, self.stream,
                );
                v4_rmsnorm_bf16(self.d_qr.ptr, ml.q_norm.ptr, self.d_qr.ptr, b_tot as c_int, cfg.q_lora_rank as c_int, cfg.norm_eps, self.stream);
                v4_fp8_b128_gemm(
                    self.d_qr.ptr, ml.wq_b.w.ptr as *const u8, ml.wq_b.s.ptr as *const u8, self.d_q.ptr,
                    b_tot as c_int, (local_heads * cfg.head_dim) as c_int, cfg.q_lora_rank as c_int, 0, self.stream,
                );
                v4_q_norm_rope(
                    self.d_q.ptr, self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32,
                    self.d_draft_pos.ptr as *const i32,
                    b_tot as c_int, local_heads as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int, cfg.norm_eps, self.stream,
                );
                v4_fp8_b128_gemm(
                    self.d_x_norm.ptr, ml.wkv.w.ptr as *const u8, ml.wkv.s.ptr as *const u8, self.d_kv_cur.ptr,
                    b_tot as c_int, cfg.head_dim as c_int, cfg.dim as c_int, 0, self.stream,
                );
                v4_kv_norm_rope_store(
                    self.d_kv_cur.ptr, ml.kv_norm.ptr,
                    self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32,
                    self.d_draft_pos.ptr as *const i32,
                    std::ptr::null_mut(), std::ptr::null(),
                    b_tot as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                    cfg.sliding_window as c_int, self.mtp_kv[mi].kv_stride_slots as c_int, cfg.norm_eps, self.stream,
                );
                v4_dspark_attn_irope(
                    self.d_q.ptr, self.mtp_kv[mi].kv_cache.ptr, self.d_kv_cur.ptr, ml.attn_sink.ptr as *const f32,
                    self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32,
                    self.d_draft_pos.ptr as *const i32, self.d_main_pos.ptr as *const i32, self.d_draft_seq_ids.ptr as *const i32,
                    self.d_o.ptr,
                    b_seq as c_int, blk as c_int, local_heads as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                    cfg.sliding_window as c_int, self.mtp_kv[mi].kv_stride_slots as c_int, self.stream,
                );
                v4_grouped_wo_a_fp8(
                    self.d_o.ptr, ml.wo_a.w.ptr as *const u8, ml.wo_a.s.ptr as *const u8, self.d_o_proj.ptr,
                    b_tot as c_int, local_groups as c_int, cfg.o_lora_rank as c_int, cfg.dim as c_int, self.stream,
                );
                v4_fp8_b128_gemm(
                    self.d_o_proj.ptr, ml.wo_b.w.ptr as *const u8, ml.wo_b.s.ptr as *const u8, self.d_ar_buf.ptr,
                    b_tot as c_int, cfg.dim as c_int, (local_groups * cfg.o_lora_rank) as c_int, 0, self.stream,
                );
                v4_cuda_memcpy_d2d_async(d_tx, self.d_ar_buf.ptr, b_tot * cfg.dim * 2, self.stream);
                let ga = v4_cuda_stream_end_capture_instantiate(self.stream);
                assert!(!ga.is_null(), "mtp attn graph capture failed at {mi}");
                attn_graphs.push(ga);

                assert_eq!(v4_cuda_stream_begin_capture(self.stream), 0);
                v4_hc_post_add(
                    self.d_ar_buf.ptr, d_rx, self.d_mtp_h.ptr, self.d_mtp_h.ptr,
                    self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                    b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
                );
                v4_hc_pre_sinkhorn(
                    self.d_mtp_h.ptr, ml.hc_ffn_fn.ptr as *const f32, ml.hc_ffn_scale.ptr as *const f32, ml.hc_ffn_base.ptr as *const f32,
                    self.d_pre.ptr as *mut f32, self.d_post.ptr as *mut f32, self.d_comb.ptr as *mut f32,
                    b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.hc_sinkhorn_iters as c_int,
                    cfg.norm_eps, cfg.hc_eps, self.stream,
                );
                v4_hc_reduce_rmsnorm(
                    self.d_mtp_h.ptr, self.d_pre.ptr as *const f32, ml.ffn_norm.ptr, self.d_x_norm.ptr,
                    b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.norm_eps, self.stream,
                );
                let bias_ptr = ml.gate_bias.as_ref().map(|b| b.ptr as *const f32).unwrap_or(std::ptr::null());
                let tid_ptr = ml.gate_tid2eid.as_ref().map(|t| t.ptr as *const i64).unwrap_or(std::ptr::null());
                v4_moe_gate(
                    self.d_x_norm.ptr, ml.gate_w.ptr, bias_ptr, tid_ptr, self.d_tok_ids.ptr as *const i32,
                    self.d_top_ids.ptr as *mut i32, self.d_top_weights.ptr as *mut f32,
                    b_tot as c_int, cfg.dim as c_int, cfg.n_routed_experts as c_int, cfg.n_activated_experts as c_int,
                    cfg.routed_scaling_factor, if ml.is_hash { 1 } else { 0 }, self.stream,
                );
                v4_shared_fp8_w13_swiglu(
                    self.d_x_norm.ptr, ml.sh_w1.w.ptr as *const u8, ml.sh_w1.s.ptr as *const u8,
                    ml.sh_w3.w.ptr as *const u8, ml.sh_w3.s.ptr as *const u8, self.d_sh_inter.ptr,
                    b_tot as c_int, inter_loc as c_int, cfg.dim as c_int, cfg.swiglu_limit, self.stream,
                );
                v4_fp8_b128_gemm(
                    self.d_sh_inter.ptr, ml.sh_w2.w.ptr as *const u8, ml.sh_w2.s.ptr as *const u8, self.d_ar_buf.ptr,
                    b_tot as c_int, cfg.dim as c_int, inter_loc as c_int, 0, self.stream,
                );
                v4_bf16_to_fp16(self.d_x_norm.ptr, self.d_x_fp16.ptr, (b_tot * cfg.dim) as c_int, self.stream);
                v4_moe_fp4_w13_swiglu(
                    self.d_x_fp16.ptr, ml.exp_w1.ptr as *const u8, ml.exp_s1.ptr as *const u8,
                    ml.exp_w3.ptr as *const u8, ml.exp_s3.ptr as *const u8,
                    self.d_top_ids.ptr as *const i32, self.d_top_weights.ptr as *const f32,
                    self.d_exp_inter.ptr, b_tot as c_int, cfg.n_activated_experts as c_int,
                    inter_loc as c_int, cfg.dim as c_int, cfg.swiglu_limit, self.stream,
                );
                v4_moe_fp4_w2_add(
                    self.d_exp_inter.ptr, ml.exp_w2.ptr as *const u8, ml.exp_s2.ptr as *const u8,
                    self.d_top_ids.ptr as *const i32, self.d_ar_buf.ptr,
                    b_tot as c_int, cfg.n_activated_experts as c_int, cfg.dim as c_int, inter_loc as c_int, self.stream,
                );
                v4_cuda_memcpy_d2d_async(d_tx, self.d_ar_buf.ptr, b_tot * cfg.dim * 2, self.stream);
                let gf = v4_cuda_stream_end_capture_instantiate(self.stream);
                assert!(!gf.is_null(), "mtp ffn graph capture failed at {mi}");
                ffn_graphs.push(gf);
            }
        }
        let head_graph = unsafe {
            assert_eq!(v4_cuda_stream_begin_capture(self.stream), 0);
            v4_hc_post_add(
                self.d_ar_buf.ptr, d_rx, self.d_mtp_h.ptr, self.d_mtp_h.ptr,
                self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
            );
            v4_hc_head_rmsnorm(
                self.d_mtp_h.ptr,
                extra.hc_head_fn.ptr as *const f32,
                extra.hc_head_scale.ptr as *const f32,
                extra.hc_head_base.ptr as *const f32,
                extra.final_norm.ptr,
                self.d_x_norm.ptr,
                b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int,
                cfg.norm_eps, cfg.hc_eps, self.stream,
            );
            v4_fp8_lm_head(
                self.d_x_norm.ptr,
                self.weights.head_fp8_w.ptr as *const u8,
                self.weights.head_fp8_s.ptr as *const f32,
                self.d_logits.ptr as *mut f32,
                self.d_max_val.ptr as *mut f32,
                self.d_max_idx.ptr as *mut i32,
                b_tot as c_int, local_vocab as c_int, cfg.dim as c_int, self.stream,
            );
            let gh = v4_cuda_stream_end_capture_instantiate(self.stream);
            assert!(!gh.is_null(), "mtp head graph capture failed");
            gh
        };
        MainGraphSet { attn_graphs, ffn_graphs, head_graph }
    }

    pub fn mtp_draft(&self, last_toks: &[i32], main_last_pos: &[i32], seq_ids: &[i32], draft_k: usize) -> Vec<Vec<i32>> {
        let extra = self.weights.mtp_extra.as_ref().expect("MTP weights not loaded");
        let cfg = &self.cfg;
        let b_seq = last_toks.len();
        let blk = cfg.dspark_block_size;
        let b_tot = b_seq * blk;
        let local_vocab = cfg.vocab_size / 2;

        let mut draft_in = vec![cfg.dspark_noise_token_id; b_tot];
        let mut draft_pos = vec![0i32; b_tot];
        for s in 0..b_seq {
            draft_in[s * blk] = last_toks[s];
            let p0 = main_last_pos[s] + 1;
            for j in 0..blk {
                draft_pos[s * blk + j] = p0 + j as i32;
            }
        }

        unsafe {
            v4_cuda_memcpy_h2d_async_staged(self.d_tok_ids.ptr, draft_in.as_ptr() as *const c_void, b_tot * 4, self.stream);
            v4_cuda_memcpy_h2d_async_staged(self.d_draft_pos.ptr, draft_pos.as_ptr() as *const c_void, b_tot * 4, self.stream);
            v4_cuda_memcpy_h2d_async_staged(self.d_main_pos.ptr, main_last_pos.as_ptr() as *const c_void, b_seq * 4, self.stream);
            v4_cuda_memcpy_h2d_async_staged(self.d_draft_seq_ids.ptr, seq_ids.as_ptr() as *const c_void, b_seq * 4, self.stream);
        }

        if self.use_graphs {
            if !self.mtp_graphs.borrow().contains_key(&b_seq) {
                let gset = self.capture_mtp_graphs(b_seq);
                self.mtp_graphs.borrow_mut().insert(b_seq, gset);
            }
            let gmap = self.mtp_graphs.borrow();
            let gset = &gmap[&b_seq];
            let ar_bytes = b_tot * cfg.dim * 2;
            for mi in 0..self.weights.mtp_layers.len() {
                unsafe { v4_cuda_graph_launch(gset.attn_graphs[mi], self.stream) };
                self.roce_allreduce_sync(ar_bytes);
                unsafe { v4_cuda_graph_launch(gset.ffn_graphs[mi], self.stream) };
                self.roce_allreduce_sync(ar_bytes);
            }
            unsafe { v4_cuda_graph_launch(gset.head_graph, self.stream) };
        } else {
            let local_heads = cfg.n_heads / 2;
            let local_groups = cfg.o_groups / 2;
            let d_tx = unsafe { roce_tx_dev_ptr(self.roce) };
            let d_rx = unsafe { roce_rx_dev_ptr(self.roce) };
            unsafe {
                v4_embed_hc_expand(
                    self.weights.embed.ptr, self.d_tok_ids.ptr as *const i32, self.d_mtp_h.ptr,
                    b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
                );
            }
            for (mi, ml) in self.weights.mtp_layers.iter().enumerate() {
                unsafe {
                    v4_hc_pre_sinkhorn(
                        self.d_mtp_h.ptr, ml.hc_attn_fn.ptr as *const f32, ml.hc_attn_scale.ptr as *const f32, ml.hc_attn_base.ptr as *const f32,
                        self.d_pre.ptr as *mut f32, self.d_post.ptr as *mut f32, self.d_comb.ptr as *mut f32,
                        b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.hc_sinkhorn_iters as c_int,
                        cfg.norm_eps, cfg.hc_eps, self.stream,
                    );
                    v4_hc_reduce_rmsnorm(
                        self.d_mtp_h.ptr, self.d_pre.ptr as *const f32, ml.attn_norm.ptr, self.d_x_norm.ptr,
                        b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, cfg.norm_eps, self.stream,
                    );
                    v4_fp8_b128_gemm(
                        self.d_x_norm.ptr, ml.wq_a.w.ptr as *const u8, ml.wq_a.s.ptr as *const u8, self.d_qr.ptr,
                        b_tot as c_int, cfg.q_lora_rank as c_int, cfg.dim as c_int, 0, self.stream,
                    );
                    v4_rmsnorm_bf16(self.d_qr.ptr, ml.q_norm.ptr, self.d_qr.ptr, b_tot as c_int, cfg.q_lora_rank as c_int, cfg.norm_eps, self.stream);
                    v4_fp8_b128_gemm(
                        self.d_qr.ptr, ml.wq_b.w.ptr as *const u8, ml.wq_b.s.ptr as *const u8, self.d_q.ptr,
                        b_tot as c_int, (local_heads * cfg.head_dim) as c_int, cfg.q_lora_rank as c_int, 0, self.stream,
                    );
                    v4_q_norm_rope(
                        self.d_q.ptr, self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32,
                        self.d_draft_pos.ptr as *const i32,
                        b_tot as c_int, local_heads as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int, cfg.norm_eps, self.stream,
                    );
                    v4_fp8_b128_gemm(
                        self.d_x_norm.ptr, ml.wkv.w.ptr as *const u8, ml.wkv.s.ptr as *const u8, self.d_kv_cur.ptr,
                        b_tot as c_int, cfg.head_dim as c_int, cfg.dim as c_int, 0, self.stream,
                    );
                    v4_kv_norm_rope_store(
                        self.d_kv_cur.ptr, ml.kv_norm.ptr,
                        self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32,
                        self.d_draft_pos.ptr as *const i32,
                        std::ptr::null_mut(), std::ptr::null(),
                        b_tot as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                        cfg.sliding_window as c_int, self.mtp_kv[mi].kv_stride_slots as c_int, cfg.norm_eps, self.stream,
                    );
                    v4_dspark_attn_irope(
                        self.d_q.ptr, self.mtp_kv[mi].kv_cache.ptr, self.d_kv_cur.ptr, ml.attn_sink.ptr as *const f32,
                        self.cos_win.ptr as *const f32, self.sin_win.ptr as *const f32,
                        self.d_draft_pos.ptr as *const i32, self.d_main_pos.ptr as *const i32, self.d_draft_seq_ids.ptr as *const i32,
                        self.d_o.ptr,
                        b_seq as c_int, blk as c_int, local_heads as c_int, cfg.head_dim as c_int, cfg.rope_head_dim as c_int,
                        cfg.sliding_window as c_int, self.mtp_kv[mi].kv_stride_slots as c_int, self.stream,
                    );
                    v4_grouped_wo_a_fp8(
                        self.d_o.ptr, ml.wo_a.w.ptr as *const u8, ml.wo_a.s.ptr as *const u8, self.d_o_proj.ptr,
                        b_tot as c_int, local_groups as c_int, cfg.o_lora_rank as c_int, cfg.dim as c_int, self.stream,
                    );
                    v4_fp8_b128_gemm(
                        self.d_o_proj.ptr, ml.wo_b.w.ptr as *const u8, ml.wo_b.s.ptr as *const u8, self.d_ar_buf.ptr,
                        b_tot as c_int, cfg.dim as c_int, (local_groups * cfg.o_lora_rank) as c_int, 0, self.stream,
                    );
                    v4_cuda_memcpy_d2d_async(d_tx, self.d_ar_buf.ptr, b_tot * cfg.dim * 2, self.stream);
                }
                self.roce_allreduce_sync(b_tot * cfg.dim * 2);
                unsafe {
                    v4_hc_post_add(
                        self.d_ar_buf.ptr, d_rx, self.d_mtp_h.ptr, self.d_mtp_h.ptr,
                        self.d_post.ptr as *const f32, self.d_comb.ptr as *const f32,
                        b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int, self.stream,
                    );
                }
                self.run_layer_ffn(ml, b_tot, self.d_mtp_h.ptr);
            }
            unsafe {
                v4_hc_head_rmsnorm(
                    self.d_mtp_h.ptr,
                    extra.hc_head_fn.ptr as *const f32,
                    extra.hc_head_scale.ptr as *const f32,
                    extra.hc_head_base.ptr as *const f32,
                    extra.final_norm.ptr,
                    self.d_x_norm.ptr,
                    b_tot as c_int, cfg.dim as c_int, cfg.hc_mult as c_int,
                    cfg.norm_eps, cfg.hc_eps, self.stream,
                );
                v4_fp8_lm_head(
                    self.d_x_norm.ptr,
                    self.weights.head_fp8_w.ptr as *const u8,
                    self.weights.head_fp8_s.ptr as *const f32,
                    self.d_logits.ptr as *mut f32,
                    self.d_max_val.ptr as *mut f32,
                    self.d_max_idx.ptr as *mut i32,
                    b_tot as c_int, local_vocab as c_int, cfg.dim as c_int, self.stream,
                );
            }
        }

        let mut out: Vec<Vec<i32>> = (0..b_seq).map(|s| {
            let mut v = Vec::with_capacity(blk + 1);
            v.push(last_toks[s]);
            v
        }).collect();

        let n_markov = draft_k.min(blk);
        let mut step_toks = vec![0i32; b_seq];
        for step in 0..n_markov {
            for s in 0..b_seq {
                step_toks[s] = out[s][step];
            }
            unsafe {
                v4_dspark_markov_add_argmax_batch(
                    extra.markov_w1.ptr, extra.markov_w2.ptr,
                    step_toks.as_ptr(), self.d_logits.ptr as *mut f32,
                    blk as c_int, step as c_int, b_seq as c_int,
                    self.d_max_val.ptr as *mut f32, self.d_max_idx.ptr as *mut i32,
                    local_vocab as c_int, cfg.dspark_markov_rank as c_int, self.stream,
                );
            }
            let picked = self.exchange_argmax(b_seq);
            for s in 0..b_seq {
                out[s].push(picked[s]);
            }
        }
        out
    }
}
