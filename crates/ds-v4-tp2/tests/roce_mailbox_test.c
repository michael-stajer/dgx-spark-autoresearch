// Compile on a Spark with ROCE_SOURCE pointing to the candidate roce_tp2.c.
// Mock CQ scheduling exercises a fast peer without a GPU or network connection.
#include <assert.h>
#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static int fake_post_send(struct ibv_qp*, struct ibv_send_wr*, struct ibv_send_wr**);
static int fake_post_recv(struct ibv_qp*, struct ibv_recv_wr*, struct ibv_recv_wr**);
static int fake_poll(struct ibv_cq*, int, struct ibv_wc*);
#define ibv_post_send fake_post_send
#define ibv_post_recv fake_post_recv
#define ibv_poll_cq fake_poll
#include ROCE_SOURCE

static int posts, polled, ahead;
static uint32_t sent_sequence;
static uint64_t offsets[8];
static int fake_post_send(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** bad) {
    (void)qp; (void)bad;
    assert(posts < 8);
    offsets[posts++] = wr->wr.rdma.remote_addr;
    sent_sequence = ntohl(wr->imm_data);
    polled = 0;
    return 0;
}
static int fake_post_recv(struct ibv_qp* qp, struct ibv_recv_wr* wr, struct ibv_recv_wr** bad) {
    (void)qp; (void)wr; (void)bad; return 0;
}
static int fake_poll(struct ibv_cq* cq, int count, struct ibv_wc* wc) {
    (void)cq; assert(count >= 3);
    if (polled++) return -1; // A missing remembered completion must fail, never hang.
    memset(wc, 0, 3 * sizeof(*wc));
    wc[0].wr_id = 1; wc[0].status = IBV_WC_SUCCESS;
    if (ahead && sent_sequence == 2) return 1;
    wc[1].wr_id = 2; wc[1].status = IBV_WC_SUCCESS;
    wc[1].wc_flags = IBV_WC_WITH_IMM; wc[1].imm_data = htonl(sent_sequence);
    if (!ahead) return 2;
    wc[2] = wc[1]; wc[2].imm_data = htonl(sent_sequence + 1); return 3;
}
static RoceCtx make_ctx(struct ibv_mr* mr) {
    RoceCtx c = {0}; c.seq = 1; c.mr_tx = mr;
    c.h_tx = calloc(1, ROCE_BUF_BYTES); c.h_rx = calloc(1, ROCE_BUF_BYTES);
    assert(c.h_tx && c.h_rx); return c;
}
static void clear_ctx(RoceCtx* c) { free(c->h_tx); free(c->h_rx); }
int main(void) {
    struct ibv_mr mr = {0};
    RoceCtx c = make_ctx(&mr);
    posts = 0; ahead = 1;
    assert(exchange_at_offset(&c, 0, 4, 0) == 0);
    assert(exchange_at_offset(&c, 0, 4, 0) == 0);
    assert(posts == 2); // Receive #2 arrived with #1 and must survive the first poll.
    clear_ctx(&c);

    c = make_ctx(&mr); posts = 0; ahead = 1;
    uint32_t first = 111, future = 222, tx = 7, rx = 0;
    memcpy((char*)c.h_rx + ROCE_BUF_BYTES - 65536, &first, 4);
    memcpy((char*)c.h_rx + ROCE_BUF_BYTES - 2 * 65536, &future, 4);
    assert(roce_exchange_small(&c, &tx, &rx, 4) == 0 && rx == first);
    assert(roce_exchange_small(&c, &tx, &rx, 4) == 0 && rx == future);
    assert(offsets[0] != offsets[1]); // One early peer send cannot replace our result.
    clear_ctx(&c);

    c = make_ctx(&mr); posts = 0; ahead = 0;
    assert(roce_exchange_bytes(&c, 16) == 0);
    assert(posts == 2 && offsets[0] >= ROCE_SMALL_OFFSET && offsets[1] == 0);
    clear_ctx(&c);
    puts("PASS: early completions, alternating mailboxes, payload readiness barrier");
    return 0;
}
