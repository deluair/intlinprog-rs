#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>

typedef struct {
    const int16_t *data;
    int64_t *out;
    int first, last, n, w, k;
} Job;

static inline unsigned tick(int16_t x) { return x + 32768; }

// Exact rolling capped-simplex objective. As in Rust, count/sum exclude ties.
static void rolling(const int16_t *r, int n, int w, int64_t k, int64_t *out, uint32_t *freq) {
    unsigned cut = tick(r[0]);
    for (int t=0; t<w; ++t) {
        unsigned v=tick(r[t]);
        ++freq[v];
        if (v<cut) cut=v;
    }
    int64_t count=0, sum=0;
    for (int t=0; t<=n-w; ++t) {
        if (t) {
            unsigned a=tick(r[t-1]), b=tick(r[t+w-1]);
            --freq[a];
            ++freq[b];
            if (a>cut && b>cut) {
                out[t]=out[t-1];
                continue;
            }
            if (a<cut) {--count; sum-=a;}
            if (b<cut) {++count; sum+=b;}
        }
        while (count>=k) {
            int64_t f=freq[--cut];
            count-=f;
            sum-=f*cut;
        }
        while (count+freq[cut]<k) {
            int64_t f=freq[cut];
            count+=f;
            sum+=f*cut++;
        }
        out[t]=k*32768-sum-(k-count)*cut;
    }
    for (int t=n-w;t<n;++t) freq[tick(r[t])]=0;
}
static void *worker(void *arg) {
    const Job *j=arg;
    uint32_t *freq = calloc(65536, sizeof *freq);
    assert(freq);
    for (int i=j->first; i<j->last; ++i)
        rolling(j->data+i*j->n,j->n,j->w,j->k,j->out+i*(j->n-j->w+1),freq);
    free(freq);
    return NULL;
}
static int64_t ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (int64_t)t.tv_sec*1000000000+t.tv_nsec;
}
int main(int argc, char **argv) {
    assert(argc==8);
    int n=atoi(argv[3]), m=atoi(argv[4]), w=atoi(argv[5]), k=atoi(argv[6]), p=atoi(argv[7]);
    assert(n>=w && k>0 && k<=w && p>0 && m>=p);
    size_t size=(size_t)m*(n-w+1);
    int16_t *data=malloc(sizeof *data*n*m);
    int64_t *out=malloc(sizeof *out*size);
    FILE *in=fopen(argv[1],"rb");
    assert(in && data && out && fread(data,sizeof *data,(size_t)n*m,in)==(size_t)n*m);
    fclose(in);
    Job jobs[p];
    pthread_t threads[p];
    for (int run=0;run<10;++run) {
        int64_t start=ns();
        int chunk=(m+p-1)/p;
        for (int i=0;i<p;++i) {
            int end=(i+1)*chunk;
            jobs[i]=(Job){data,out,i*chunk,end<m?end:m,n,w,k};
            if (i+1==p) worker(&jobs[i]);
            else assert(!pthread_create(&threads[i],NULL,worker,&jobs[i]));
        }
        for (int i=0;i<p-1;++i) assert(!pthread_join(threads[i],NULL));
        int64_t elapsed=ns()-start, sum=0;
        for (size_t i=0;i<size;++i) sum+=(int64_t)(i%13+1)*out[i];
        if (run) printf("%lld %lld\n",(long long)elapsed,(long long)sum);
    }
    FILE *f=fopen(argv[2],"wb");
    assert(f);
    for (size_t i=0;i<size;++i) {
        int32_t v=(int32_t)out[i];
        assert(fwrite(&v,sizeof v,1,f)==1);
    }
    fclose(f);
    return 0;
}
