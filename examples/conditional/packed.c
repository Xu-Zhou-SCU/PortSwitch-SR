/* Packed storage layout is checked by the generator. 19 exact doubles
 * are gates, previous states and drop. 48 contiguous half words are the
 * electrical histories. Input arrays are row-major and read-only. */
static inline void unpack_row(double *x,const uint16_t *u,const double *v) {
    memcpy(x,v,18*sizeof(double));
    x[66]=v[18];
    for (int i=0;i<48;i+=4) {
        __m128i h=_mm_loadl_epi64((const __m128i *)(const void *)(u+i));
        _mm256_storeu_pd(x+18+i,_mm256_cvtps_pd(_mm_cvtph_ps(h)));
    }
}
static inline int reviewed(const double *x, int *s, int kind, review_log *log) {
    unsigned candidates=0;
    if (trial(x,s,&candidates)) return 1;
    if (!candidates) return 0;
    unsigned mask2=0,mask3=0;
    for (int j=0;j<6;j++) {
        if (s[j]==0) mask2|=candidates & (1u<<j);
        else if ((kind==2 || kind==3) && (candidates & (1u<<(j+6*s[j])))) mask3|=1u<<j;
    }
    if (log) {log->gate2=(int)mask2;log->gate3=(int)mask3;}
    if (mask2|mask3) reconsider(x,s,mask2|mask3,kind<3,log);
    return 0;
}
/* One call processes one contiguous group. The caller supplies space
 * for 48*n half words, 19*n doubles, 6*n outputs and (optionally) n logs.
 * kind 0: direct. 1/4: two-cycle. 2/3: also consider a three-cycle.
 * Kinds 1 and 2 require agreement between both reconstructions.
 * Returns -1 for invalid arguments, 0 for success, or the one-based row
 * of the first input or evaluation failure. Only earlier output is valid.
 */
int run_packed(const uint16_t *elec,const double *aux,signed char *out,
               int n,int feedback,int kind,review_log *audit) {
    if (!elec || !aux || !out || n<=0 || kind<0 || kind>4 ||
        (feedback!=0 && feedback!=1)) return -1;
    int s[6]={0};
    for (int r=0;r<n;r++) {
        double x[67];
        review_log *log=audit?audit+r:NULL;
        if (log) memset(log,0,sizeof(*log));
        unpack_row(x,elec+48*(size_t)r,aux+19*(size_t)r);
        /* Both step and trial check all 67 values for finiteness,
         * including the unpacked histories. Validate even the memory
         * slots replaced by state feedback before overwriting them. */
        for (int i=0;i<12;i++)
            if (x[i]!=0. && x[i]!=1.) return r+1;
        for (int i=12;i<18;i++)
            if (x[i]!=0. && x[i]!=1. && x[i]!=2.) return r+1;
        if (!isfinite(x[66]) || x[66]<0.) return r+1;
        if (feedback && r) for (int i=0;i<6;i++) x[12+i]=s[i];
        if (kind?reviewed(x,s,kind,log):step(x,s)) return r+1;
        for (int i=0;i<6;i++) out[r*(size_t)6+i]=(signed char)s[i];
    }
    return 0;
}
