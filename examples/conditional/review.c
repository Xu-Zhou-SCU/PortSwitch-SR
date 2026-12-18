/* Conditional review of a synchronous three-phase bridge.
 * Input rows are complete calibrated values after IEEE binary16 history
 * storage. Gates, previous discrete states and drop remain binary64.
 * Include generated profile with slot mappings and coefficients first.
 * No use of labels, group ids, trajectory offsets or floating histories
 * prior to quantization. No allocation, cache or shared mutable state.
 */
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <immintrin.h>

typedef struct {
    int gate2, gate3, invalid, projections, votes, accepted;
    int lag1, lag2, branch_fail, cell_fail, disagreement;
} review_log;
typedef struct {
    double q[16], lo[16], hi[16], scale[16];
    double a[16][3], b[16];  /* affine map of bus, L0, L1 */
} sheet;

static inline double dot3(const double a[3], const double b[3]) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
/* Form exact neighboring binary16 cell midpoints. At signed zero only
 * one half of the interval belongs to the observed sign. */
static int interval(double x, double *lo, double *hi) {
    if (!(fabs(x)<65504.)) return 0;
    if (x==0.) {
        *lo=signbit(x)?-0x1p-25:0.;
        *hi=signbit(x)?-0.:0x1p-25;
        return 1;
    }
    unsigned h=_cvtss_sh((float)x,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    if ((double)_cvtsh_ss((unsigned short)h)!=x) return 0;
    int k=(x>0.)?1:-1;
    *lo=.5*(x+_cvtsh_ss((unsigned short)(h-k)));
    *hi=.5*(x+_cvtsh_ss((unsigned short)(h+k)));
    return 1;
}
static int geometry(const double *x, int lag, sheet *m) {
    double g[6], b[6];
    memset(m,0,sizeof(*m));
    for (int i=0;i<16;i++) {
        double q=m->q[i]=x[where_slot[lag][i]];
        if (!interval(q,&m->lo[i],&m->hi[i])) return 0;
        m->scale[i]=.5*(m->hi[i]-m->lo[i]);
    }
    /* A branch state is admissible only if its affine line intersects
     * the measured voltage/current rectangle. Require uniqueness. */
    for (int j=0;j<6;j++) {
        int s=-1;
        for (int t=0;t<3;t++) {
            double bias=offsets[t]*x[drop_slot];
            if (m->lo[10+j]*slope[t]+bias>m->hi[4+j] ||
                m->hi[10+j]*slope[t]+bias<m->lo[4+j]) continue;
            if (s>=0) return 0;
            s=t;
        }
        if (s<0 || (lag==0 && x[state_slot[j]]!=s)) return 0;
        g[j]=slope[s]; b[j]=offsets[s]*x[drop_slot];
    }
    m->a[0][0]=m->a[1][1]=m->a[2][2]=1.;
    m->a[3][1]=m->a[3][2]=-1.;
    for (int j=0;j<6;j++) {
        int other=j^1, row=10+j, i=4+j;
        double denom=g[j]+g[other], sign=(j&1)?-1.:1.;
        m->a[row][0]=g[other]/denom;
        for (int k=1;k<3;k++) m->a[row][k]=sign*m->a[1+j/2][k]/denom;
        m->b[row]=(b[other]-b[j])/denom;
        for (int k=0;k<3;k++) m->a[i][k]=m->a[row][k]*g[j];
        m->b[i]=m->b[row]*g[j]+b[j];
    }
    return 1;
}
static void line_vote(const sheet *m, double *out, int lag) {
    double den=0., err=m->q[1]+m->q[2]+m->q[3];
    for (int j=1;j<=3;j++) den+=m->scale[j]*m->scale[j];
    double point[3]={m->q[0],m->q[1],m->q[2]};
    for (int j=1;j<=2;j++) point[j]-=err*m->scale[j]*m->scale[j]/den;
    for (int i=0;i<16;i++)
        out[where_slot[lag][i]]=dot3(m->a[i],point)+m->b[i];
}
/* Normalize by half-cell width. Project weighted least squares onto the
 * box constraints via dual coordinate ascent in an orthonormal basis.
 * Minimize ||w||^2/2 subject to lower <= Q w <= upper.
 * A cap or a near-singular solve rejects the intervention. */
static int project_cell(const sheet *m, double *out, int lag) {
    double Q[16][3],R[3][3]={{0}},rhs[16],p[3]={0},w[3]={0},lambda[16]={0};
    double lower[16],upper[16],norm[16],anchor[3]={m->q[0],m->q[1],m->q[2]};
    for (int i=0;i<16;i++) {
        for (int k=0;k<3;k++) Q[i][k]=m->a[i][k]/m->scale[i];
        rhs[i]=(m->q[i]-m->b[i]-dot3(m->a[i],anchor))/m->scale[i];
    }
    for (int k=0;k<3;k++) {
        double n=0.;
        for (int i=0;i<16;i++) n+=Q[i][k]*Q[i][k];
        R[k][k]=sqrt(n);
        if (!(R[k][k]>0.) || !isfinite(R[k][k])) return 0;
        for (int i=0;i<16;i++) {
            Q[i][k]/=R[k][k];
            p[k]+=Q[i][k]*rhs[i];
        }
        for (int j=k+1;j<3;j++) {
            for (int i=0;i<16;i++) R[k][j]+=Q[i][k]*Q[i][j];
            for (int i=0;i<16;i++) Q[i][j]-=R[k][j]*Q[i][k];
        }
    }
    int active=0;
    for (int i=0;i<16;i++) {
        double d=rhs[i]-dot3(Q[i],p);
        lower[i]=(m->lo[i]-m->q[i])/m->scale[i]+d+1.e-6;
        upper[i]=(m->hi[i]-m->q[i])/m->scale[i]+d-1.e-6;
        norm[i]=dot3(Q[i],Q[i]);
        if (!(norm[i]>0.) || !(lower[i]<upper[i])) return 0;
        active|=lower[i]>0. || upper[i]<0.;
    }
    if (active) {
        int converged=0;
        for (int iter=0;iter<64;iter++) {
            double worst=0.;
            for (int i=0;i<16;i++) {
                double y=dot3(Q[i],w)-lambda[i]*norm[i];
                double v=y<lower[i]?lower[i]:(y>upper[i]?upper[i]:y);
                double next=(v-y)/norm[i],delta=next-lambda[i];
                for (int j=0;j<3;j++) w[j]+=Q[i][j]*delta;
                lambda[i]=next;
                double dist=delta*delta*norm[i];
                if (dist>worst) worst=dist;
            }
            if (worst<=1.e-20) {converged=1;break;}
        }
        if (!converged) return 0;
    }
    for (int k=2;k>=0;k--) {
        double t=p[k]+w[k];
        for (int j=k+1;j<3;j++) t-=R[k][j]*p[j];
        p[k]=t/R[k][k];
    }
    for (int j=0;j<3;j++) p[j]+=anchor[j];
    for (int i=0;i<16;i++) {
        double value=dot3(m->a[i],p)+m->b[i];
        /* Strict interior implies exactly the original half bits, even
         * for signed zero. No intermediate conversion through float. */
        if (!(value>m->lo[i] && value<m->hi[i])) return 0;
        out[where_slot[lag][i]]=value;
    }
    return active?2:1;
}

static int derive(const double *x,double *cell,double *line,review_log *log) {
    sheet m;
    memcpy(cell,x,67*sizeof(double)); if (line) memcpy(line,x,67*sizeof(double));
    for (int lag=0;lag<2;lag++) {
        if (!geometry(x,lag,&m)) {if(log) log->branch_fail++;return 0;}
        int passes=project_cell(&m,cell,lag);
        if (!passes) {if(log) log->cell_fail++;return 0;}
        if (log) {
            log->projections+=passes==2;
            if (lag==0) log->lag1=passes; else log->lag2=passes;
        }
        if (line) line_vote(&m,line,lag);
    }
    return 1;
}
static void reconsider(const double *x,int *s,unsigned mask,int dual_vote,review_log *log) {
    double cell[67],line[67];int a[6],b[6];
    if (!derive(x,cell,dual_vote?line:NULL,log) || step(cell,a) || (dual_vote && step(line,b))) {
        if (log) log->invalid++;
        return;
    }
    if(log) log->votes++;
    for (int j=0;j<6;j++) if ((mask>>j)&1u) {
        if (dual_vote && a[j]!=b[j]) {if(log) log->disagreement|=1<<j;continue;}
        if (a[j]==0 || s[j]==a[j]) continue;
        if (log) log->accepted|=1<<j;
        s[j]=a[j];
    }
}
