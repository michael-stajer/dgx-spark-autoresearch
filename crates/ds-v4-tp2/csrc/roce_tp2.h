#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RoceCtx RoceCtx;

// Initialize 2-node RoCE v2 RDMA transport with coherent GPU-mapped TX/RX buffers (32 MB each).
// rank: 0 (server/head c463) or 1 (client/worker fc01).
// peer_ip: IPv4 of rank 0 when rank==1 (unused when rank==0).
// dev_name: e.g. "rocep1s0f0".
RoceCtx* roce_init(int rank, const char* peer_ip, int tcp_port, const char* dev_name);

// Device-accessible pointers to unified pinned TX/RX buffers (valid in CUDA kernels).
void* roce_tx_dev_ptr(RoceCtx* ctx);
void* roce_rx_dev_ptr(RoceCtx* ctx);
void* roce_tx_host_ptr(RoceCtx* ctx);
void* roce_rx_host_ptr(RoceCtx* ctx);

// Bidirectional RDMA_WRITE_WITH_IMM: sends [0..bytes) of tx_buf to peer's rx_buf,
// and waits until peer's [0..bytes) arrives in local rx_buf.
int roce_exchange_bytes(RoceCtx* ctx, size_t bytes);

// Bidirectional small exchange (<= 4096 B) using dedicated small slots.
int roce_exchange_small(RoceCtx* ctx, const void* tx_src, void* rx_dst, size_t bytes);

// Lightweight synchronization barrier between rank 0 and rank 1.
int roce_barrier(RoceCtx* ctx);

// Blocking TCP control channel between rank 0 and rank 1 (0% CPU when idle).
int roce_ctrl_send(RoceCtx* ctx, const void* buf, size_t bytes);
int roce_ctrl_recv(RoceCtx* ctx, void* buf, size_t bytes);

void roce_destroy(RoceCtx* ctx);

#ifdef __cplusplus
}
#endif
