#include "roce_tp2.h"

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define ROCE_BUF_BYTES (64ULL * 1024 * 1024)
#define ROCE_SMALL_OFFSET (ROCE_BUF_BYTES - 2 * 65536ULL)
#define ROCE_RECV_DEPTH 32

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t vaddr;
    union ibv_gid gid;
} QPInfo;

struct RoceCtx {
    int rank;
    int ctrl_fd;
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    struct ibv_mr* mr_tx;
    struct ibv_mr* mr_rx;
    void* h_tx;
    void* h_rx;
    void* d_tx;
    void* d_rx;
    uint32_t remote_rkey;
    uint64_t remote_vaddr;
    uint32_t seq;
    uint32_t recv_seq;
};

static int find_roce_v2_ipv4_gid(struct ibv_context* ctx, const char* dev_name, int port) {
    for (int idx = 0; idx < 32; ++idx) {
        union ibv_gid gid;
        if (ibv_query_gid(ctx, port, idx, &gid) != 0) continue;
        int is_v4 = 1;
        for (int i = 0; i < 10; ++i) {
            if (gid.raw[i] != 0) { is_v4 = 0; break; }
        }
        if (!is_v4 || gid.raw[10] != 0xff || gid.raw[11] != 0xff) continue;

        char path[256];
        snprintf(path, sizeof(path),
                 "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                 dev_name, port, idx);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        char buf[128] = {0};
        if (fgets(buf, sizeof(buf), f) && strstr(buf, "RoCE v2") != NULL) {
            fclose(f);
            return idx;
        }
        fclose(f);
    }
    return -1;
}

static int tcp_exchange(int rank, const char* peer_ip, int port, const QPInfo* local, QPInfo* remote, int* out_fd) {
    int fd = -1;
    if (rank == 0) {
        int srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { perror("socket"); return -1; }
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons((uint16_t)port);
        if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
            perror("bind");
            close(srv);
            return -1;
        }
        listen(srv, 1);
        fd = accept(srv, NULL, NULL);
        close(srv);
    } else {
        for (int tries = 0; tries < 300; ++tries) {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return -1;
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons((uint16_t)port);
            inet_pton(AF_INET, peer_ip, &addr.sin_addr);
            if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) break;
            close(fd);
            fd = -1;
            usleep(100000);
        }
    }
    if (fd < 0) {
        fprintf(stderr, "[roce] rank %d failed TCP handshake on port %d\n", rank, port);
        return -1;
    }
    int nodelay = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    if (write(fd, local, sizeof(QPInfo)) != (ssize_t)sizeof(QPInfo)) {
        close(fd);
        return -1;
    }
    size_t got = 0;
    while (got < sizeof(QPInfo)) {
        ssize_t n = read(fd, ((char*)remote) + got, sizeof(QPInfo) - got);
        if (n <= 0) { close(fd); return -1; }
        got += (size_t)n;
    }
    *out_fd = fd;
    return 0;
}

static void post_one_recv(struct ibv_qp* qp) {
    struct ibv_recv_wr rwr;
    struct ibv_recv_wr* bad = NULL;
    memset(&rwr, 0, sizeof(rwr));
    rwr.wr_id = 2;
    rwr.num_sge = 0;
    if (ibv_post_recv(qp, &rwr, &bad) != 0) {
        fprintf(stderr, "[roce] ibv_post_recv failed\n");
        abort();
    }
}

RoceCtx* roce_init(int rank, const char* peer_ip, int tcp_port, const char* dev_name) {
    const int port = 1;
    int num_dev = 0;
    struct ibv_device** devs = ibv_get_device_list(&num_dev);
    if (!devs || num_dev == 0) {
        fprintf(stderr, "[roce] no IB devices found\n");
        return NULL;
    }
    struct ibv_device* dev = NULL;
    for (int i = 0; i < num_dev; ++i) {
        if (strcmp(ibv_get_device_name(devs[i]), dev_name) == 0) {
            dev = devs[i];
            break;
        }
    }
    if (!dev) {
        fprintf(stderr, "[roce] HCA %s not found\n", dev_name);
        ibv_free_device_list(devs);
        return NULL;
    }

    struct ibv_context* ctx = ibv_open_device(dev);
    ibv_free_device_list(devs);
    if (!ctx) {
        fprintf(stderr, "[roce] ibv_open_device failed\n");
        return NULL;
    }

    int gid_idx = find_roce_v2_ipv4_gid(ctx, dev_name, port);
    if (gid_idx < 0) {
        fprintf(stderr, "[roce] failed to find RoCE v2 IPv4 GID on %s\n", dev_name);
        ibv_close_device(ctx);
        return NULL;
    }

    struct ibv_pd* pd = ibv_alloc_pd(ctx);
    struct ibv_cq* cq = ibv_create_cq(ctx, 128, NULL, NULL, 0);
    if (!pd || !cq) {
        fprintf(stderr, "[roce] pd/cq creation failed\n");
        return NULL;
    }

    void* h_tx = NULL;
    void* h_rx = NULL;
    void* d_tx = NULL;
    void* d_rx = NULL;
    if (cudaHostAlloc(&h_tx, ROCE_BUF_BYTES, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(&h_rx, ROCE_BUF_BYTES, cudaHostAllocMapped) != cudaSuccess) {
        fprintf(stderr, "[roce] cudaHostAlloc failed\n");
        return NULL;
    }
    memset(h_tx, 0, ROCE_BUF_BYTES);
    memset(h_rx, 0, ROCE_BUF_BYTES);
    cudaHostGetDevicePointer(&d_tx, h_tx, 0);
    cudaHostGetDevicePointer(&d_rx, h_rx, 0);

    struct ibv_mr* mr_tx = ibv_reg_mr(pd, h_tx, ROCE_BUF_BYTES,
                                      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    struct ibv_mr* mr_rx = ibv_reg_mr(pd, h_rx, ROCE_BUF_BYTES,
                                      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!mr_tx || !mr_rx) {
        fprintf(stderr, "[roce] ibv_reg_mr failed\n");
        return NULL;
    }

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = cq;
    qia.recv_cq = cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 64;
    qia.cap.max_recv_wr = 64;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 128;
    struct ibv_qp* qp = ibv_create_qp(pd, &qia);
    if (!qp) {
        fprintf(stderr, "[roce] ibv_create_qp failed\n");
        return NULL;
    }

    struct ibv_qp_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_INIT;
    qa.pkey_index = 0;
    qa.port_num = (uint8_t)port;
    qa.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(qp, &qa,
                      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        fprintf(stderr, "[roce] INIT modify_qp failed\n");
        return NULL;
    }

    QPInfo local, remote;
    memset(&local, 0, sizeof(local));
    memset(&remote, 0, sizeof(remote));
    local.qpn = qp->qp_num;
    local.psn = (uint32_t)(0x4242 + rank);
    local.rkey = mr_rx->rkey;
    local.vaddr = (uint64_t)(uintptr_t)h_rx;
    ibv_query_gid(ctx, port, gid_idx, &local.gid);

    int ctrl_fd = -1;
    if (tcp_exchange(rank, peer_ip, tcp_port, &local, &remote, &ctrl_fd) != 0) {
        return NULL;
    }

    memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_RTR;
    qa.path_mtu = IBV_MTU_1024;
    qa.dest_qp_num = remote.qpn;
    qa.rq_psn = remote.psn;
    qa.max_dest_rd_atomic = 1;
    qa.min_rnr_timer = 12;
    qa.ah_attr.is_global = 1;
    qa.ah_attr.port_num = (uint8_t)port;
    qa.ah_attr.grh.dgid = remote.gid;
    qa.ah_attr.grh.sgid_index = (uint8_t)gid_idx;
    qa.ah_attr.grh.hop_limit = 1;
    if (ibv_modify_qp(qp, &qa,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                      IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
        fprintf(stderr, "[roce] RTR modify_qp failed\n");
        return NULL;
    }

    memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_RTS;
    qa.timeout = 14;
    qa.retry_cnt = 7;
    qa.rnr_retry = 7;
    qa.sq_psn = local.psn;
    qa.max_rd_atomic = 1;
    if (ibv_modify_qp(qp, &qa,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                      IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
        fprintf(stderr, "[roce] RTS modify_qp failed\n");
        return NULL;
    }

    for (int i = 0; i < ROCE_RECV_DEPTH; ++i) {
        post_one_recv(qp);
    }

    RoceCtx* rc = (RoceCtx*)calloc(1, sizeof(RoceCtx));
    rc->rank = rank;
    rc->ctrl_fd = ctrl_fd;
    rc->ctx = ctx;
    rc->pd = pd;
    rc->cq = cq;
    rc->qp = qp;
    rc->mr_tx = mr_tx;
    rc->mr_rx = mr_rx;
    rc->h_tx = h_tx;
    rc->h_rx = h_rx;
    rc->d_tx = d_tx;
    rc->d_rx = d_rx;
    rc->remote_rkey = remote.rkey;
    rc->remote_vaddr = remote.vaddr;
    rc->seq = 1;

    fprintf(stderr, "[roce] rank %d connected via %s gid_idx=%d (tx=%p rx=%p)\n",
            rank, dev_name, gid_idx, d_tx, d_rx);
    return rc;
}

void* roce_tx_dev_ptr(RoceCtx* ctx) { return ctx->d_tx; }
void* roce_rx_dev_ptr(RoceCtx* ctx) { return ctx->d_rx; }
void* roce_tx_host_ptr(RoceCtx* ctx) { return ctx->h_tx; }
void* roce_rx_host_ptr(RoceCtx* ctx) { return ctx->h_rx; }

static int exchange_at_offset(RoceCtx* ctx, size_t offset, size_t bytes, int use_inline) {
    struct ibv_sge sge;
    sge.addr = (uint64_t)(uintptr_t)((char*)ctx->h_tx + offset);
    sge.length = (uint32_t)bytes;
    sge.lkey = ctx->mr_tx->lkey;

    struct ibv_send_wr swr;
    struct ibv_send_wr* bad = NULL;
    memset(&swr, 0, sizeof(swr));
    swr.wr_id = 1;
    swr.sg_list = &sge;
    swr.num_sge = 1;
    swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    swr.send_flags = IBV_SEND_SIGNALED | (use_inline && bytes <= 128 ? IBV_SEND_INLINE : 0);
    const uint32_t sequence = ctx->seq++;
    swr.imm_data = htonl(sequence);
    swr.wr.rdma.remote_addr = ctx->remote_vaddr + offset;
    swr.wr.rdma.rkey = ctx->remote_rkey;

    if (ibv_post_send(ctx->qp, &swr, &bad) != 0) {
        fprintf(stderr, "[roce] ibv_post_send failed\n");
        return -1;
    }

    int got_send = 0;
    int got_recv = (int32_t)(ctx->recv_seq - sequence) >= 0;
    struct ibv_wc wcs[8];
    while (!got_send || !got_recv) {
        int n = ibv_poll_cq(ctx->cq, 8, wcs);
        if (n < 0) return -1;
        for (int i = 0; i < n; ++i) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[roce] WC error status=%d wr_id=%llu\n",
                        wcs[i].status, (unsigned long long)wcs[i].wr_id);
                return -1;
            }
            if (wcs[i].wr_id == 1) {
                got_send = 1;
            } else if (wcs[i].wr_id == 2) {
                if (!(wcs[i].wc_flags & IBV_WC_WITH_IMM) ||
                    ntohl(wcs[i].imm_data) != ctx->recv_seq + 1) {
                    fprintf(stderr, "[roce] receive completion sequence mismatch\n");
                    return -1;
                }
                ctx->recv_seq = ntohl(wcs[i].imm_data);
                got_recv = (int32_t)(ctx->recv_seq - sequence) >= 0;
                post_one_recv(ctx->qp);
            }
        }
    }
    return 0;
}

int roce_exchange_bytes(RoceCtx* ctx, size_t bytes) {
    if (bytes > ROCE_SMALL_OFFSET) return -1;
    // The caller synchronized the stream after consuming the previous payload.
    // Wait for the peer to consume it too before reusing its receive mailbox.
    int rc = roce_barrier(ctx);
    return rc == 0 ? exchange_at_offset(ctx, 0, bytes, 0) : rc;
}

int roce_exchange_small(RoceCtx* ctx, const void* tx_src, void* rx_dst, size_t bytes) {
    if (bytes > 65536) return -1;
    // A peer can enter one subsequent exchange while our send CQE is pending.
    // Alternate small mailboxes so that advance cannot overwrite this result.
    size_t offset = ROCE_SMALL_OFFSET + (ctx->seq & 1U) * 65536ULL;
    memcpy((char*)ctx->h_tx + offset, tx_src, bytes);
    int rc = exchange_at_offset(ctx, offset, bytes, 1);
    if (rc == 0) {
        memcpy(rx_dst, (char*)ctx->h_rx + offset, bytes);
    }
    return rc;
}

int roce_barrier(RoceCtx* ctx) {
    uint32_t tx = 0x5a5a0000u | (uint32_t)ctx->rank;
    uint32_t rx = 0;
    return roce_exchange_small(ctx, &tx, &rx, sizeof(tx));
}

int roce_ctrl_send(RoceCtx* ctx, const void* buf, size_t bytes) {
    const char* p = (const char*)buf;
    size_t sent = 0;
    while (sent < bytes) {
        ssize_t n = write(ctx->ctrl_fd, p + sent, bytes - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

int roce_ctrl_recv(RoceCtx* ctx, void* buf, size_t bytes) {
    char* p = (char*)buf;
    size_t got = 0;
    while (got < bytes) {
        ssize_t n = read(ctx->ctrl_fd, p + got, bytes - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

void roce_destroy(RoceCtx* ctx) {
    if (!ctx) return;
    if (ctx->ctrl_fd >= 0) close(ctx->ctrl_fd);
    if (ctx->qp) ibv_destroy_qp(ctx->qp);
    if (ctx->mr_tx) ibv_dereg_mr(ctx->mr_tx);
    if (ctx->mr_rx) ibv_dereg_mr(ctx->mr_rx);
    if (ctx->h_tx) cudaFreeHost(ctx->h_tx);
    if (ctx->h_rx) cudaFreeHost(ctx->h_rx);
    if (ctx->cq) ibv_destroy_cq(ctx->cq);
    if (ctx->pd) ibv_dealloc_pd(ctx->pd);
    if (ctx->ctx) ibv_close_device(ctx->ctx);
    free(ctx);
}
