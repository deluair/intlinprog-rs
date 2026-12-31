#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>
enum { N=262144, M=256 };
typedef struct { double cap, value, cost; } Point;
static Point p[M];
static double load[N], out[N];

static void dispatch(void) {
    for (int i=0; i<N; ++i) {
        double d=load[i];
        if (!(d>=0 && d<=p[M-1].cap)) return;
        int lo=0, hi=M;
        while (lo<hi) {
            int mid=(lo+hi)/2;
            if (p[mid].cap<d) lo=mid+1;
            else hi=mid;
        }
        double base=lo?p[lo-1].value:0;
        double cap=lo?p[lo-1].cap:0;
        out[i]=base+(d-cap)*p[lo].cost;
    }
}
static long long ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (long long)t.tv_sec*1000000000+t.tv_nsec;
}
#include <string.h>
// Dual simplex on the covering LP. Last row stores reduced costs and -z.
enum { R=1024, V=R+1, B=R+V };
static double tab[R+1][B+1];
static double covering(void) {
    memset(tab,0,sizeof(tab));
    for (int j=0;j<V;j++) tab[R][j]=1+j*17%31;
    for (int i=0;i<R;i++) {
        tab[i][i]=tab[i][i+1]=-1;
        tab[i][V+i]=1;
        tab[i][B]=-(1+i*19%37);
    }
    for (;;) {
        int r=0;
        for (int i=1;i<R;i++) if (tab[i][B]<tab[r][B]) r=i;
        if (tab[r][B]>=0) return -tab[R][B];
        int k=-1;
        for (int j=0;j<B;j++) {
            if (tab[r][j]<0 && (k<0 || tab[R][j]/-tab[r][j]<tab[R][k]/-tab[r][k])) k=j;
        }
        if (k<0) return -1;
        double pivot=tab[r][k];
        for (int j=0;j<=B;j++) tab[r][j]/=pivot;
        for (int i=0;i<=R;i++) {
            double a=tab[i][k];
            if (i==r || a==0) continue;
            for (int j=0;j<=B;j++) tab[i][j]-=a*tab[r][j];
        }
    }
}
int main(int argc, char **argv) {
    if (argc==2 && !strcmp(argv[1],"lp")) {
        for (int run=0;run<10;run++) {
            long long start=ns();
            double z=covering();
            long long elapsed=ns()-start;
            if (run) printf("%lld %.17g\n",elapsed,z);
        }
        return 0;
    }
    double cap=0,value=0;
    for (int j=0;j<M;++j) {
        cap+=1+j%7;
        value+=(j+1)*(1+j%7);
        p[j]=(Point){cap,value,j+1};
    }
    for (int i=0;i<N;++i) load[i]=(i*37)%1019;
    for (int run=0;run<10;++run) {
        long long start=ns();
        dispatch();
        long long elapsed=ns()-start;
        double sum=0;
        for (int i=0;i<N;++i) sum+=(i%13+1)*out[i];
        if (run) printf("%lld %.17g\n",elapsed,sum);
    }
}
