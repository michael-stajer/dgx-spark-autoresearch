// Exercise the real transport against an in-process ordered RDMA/CQ simulator.
#include <assert.h>
#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <cuda_runtime.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static int fake_post_send(struct ibv_qp*, struct ibv_send_wr*, struct ibv_send_wr**);
static int fake_post_recv(struct ibv_qp*, struct ibv_recv_wr*, struct ibv_recv_wr**);
static int fake_poll(struct ibv_cq*, int, struct ibv_wc*);
#define ibv_post_send fake_post_send
#define ibv_post_recv fake_post_recv
#define ibv_poll_cq fake_poll
#include ROCE_SOURCE
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static FILE* trace;
struct FakeDevice { int rank; struct ibv_wc q[128]; unsigned head, tail; } devices[2];
static RoceCtx contexts[2];
static void observe(const char* action, int rank, int bad) {
    fprintf(trace, "{\"action\":\"%s\",\"params\":[%d],\"state\":{\"badRead\":%s}}\n", action,rank,bad?"true":"false");
}
static void enqueue(int rank, int receive, uint32_t immediate) {
    struct FakeDevice* d=&devices[rank]; assert(d->tail-d->head<128);
    struct ibv_wc* wc=&d->q[d->tail++%128]; memset(wc,0,sizeof(*wc));
    wc->wr_id=receive?2:1; wc->status=IBV_WC_SUCCESS;
    if(receive) {wc->wc_flags=IBV_WC_WITH_IMM;wc->imm_data=immediate;}
}
static int fake_post_send(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** bad) {
    (void)bad; int rank=((struct FakeDevice*)qp)->rank;
    pthread_mutex_lock(&mu);
    size_t offset=(size_t)(wr->wr.rdma.remote_addr-contexts[rank].remote_vaddr);
    if(offset==0) observe("Send",rank,0);
    memcpy((char*)contexts[1-rank].h_rx+offset,(void*)(uintptr_t)wr->sg_list->addr,wr->sg_list->length);
    enqueue(1-rank,1,wr->imm_data);enqueue(rank,0,0);
    pthread_mutex_unlock(&mu);return 0;
}
static int fake_post_recv(struct ibv_qp* qp, struct ibv_recv_wr* wr, struct ibv_recv_wr** bad) {
    (void)qp;(void)wr;(void)bad;return 0;
}
static int fake_poll(struct ibv_cq* cq, int count, struct ibv_wc* out) {
    struct FakeDevice* d=(struct FakeDevice*)cq;int n=0;
    pthread_mutex_lock(&mu);
    while(n<count&&d->head<d->tail)out[n++]=d->q[d->head++%128];
    pthread_mutex_unlock(&mu);if(!n)usleep(10);return n;
}
static void* rank_thread(void* arg) {
    int rank=(int)(intptr_t)arg;RoceCtx* c=&contexts[rank];
    for(uint32_t n=1;n<=3;n++) {
        pthread_mutex_lock(&mu);memcpy(c->h_tx,&n,4);observe("Ready",rank,0);pthread_mutex_unlock(&mu);
        assert(roce_exchange_bytes(c,4)==0);
        pthread_mutex_lock(&mu);observe("Receive",rank,0);pthread_mutex_unlock(&mu);
        // The peer GPU can be much faster; the slow GPU still owns this payload.
        if(rank==1)usleep(2000);
        pthread_mutex_lock(&mu);uint32_t received=0;memcpy(&received,c->h_rx,4);observe("Consume",rank,received!=n);pthread_mutex_unlock(&mu);
        assert(received==n);
    }
    return NULL;
}
int main(int argc,char** argv) {
    assert(argc==2);trace=fopen(argv[1],"w");assert(trace);fputs("{\"state\":{\"badRead\":false}}\n",trace);
    struct ibv_mr mr[2]={{0},{0}};
    for(int r=0;r<2;r++) {
        devices[r].rank=r;contexts[r].rank=r;contexts[r].seq=1;contexts[r].mr_tx=&mr[r];
        contexts[r].qp=(struct ibv_qp*)&devices[r];contexts[r].cq=(struct ibv_cq*)&devices[r];
        contexts[r].h_tx=calloc(1,ROCE_BUF_BYTES);contexts[r].h_rx=calloc(1,ROCE_BUF_BYTES);assert(contexts[r].h_tx&&contexts[r].h_rx);
    }
    pthread_t threads[2];for(int r=0;r<2;r++)assert(!pthread_create(&threads[r],NULL,rank_thread,(void*)(intptr_t)r));
    for(int r=0;r<2;r++){pthread_join(threads[r],NULL);free(contexts[r].h_tx);free(contexts[r].h_rx);}fclose(trace);
    puts("PASS: actual transport preserves payloads under asymmetric GPU-consume delays");return 0;
}
