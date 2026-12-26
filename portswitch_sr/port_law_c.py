"""Export one frozen split-bus model as a streaming C99 translation unit.

The electrical response table is computed once at the calibration step.
The dynamic step correction and the observed parallel branch enter the same
rank-one update. Supply dt in seconds at reset, before the first row.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .mirror import reversal
from .port_law import _basis, _maps


def _numbers(x):
    arr = np.asarray(x, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Cannot export non-finite coefficients")
    if not arr.ndim:
        return repr(float(arr))
    return "{" + ", ".join(_numbers(v) for v in arr) + "}"


def export(model):
    """Return C99 text. No target step, traces, or physical state are required."""
    names = model["names"]
    n = len(model["channels"])
    basis = _basis(model)
    if not 1 <= n <= 8 or len(set(names)) != len(names):
        raise ValueError("Expected a frozen split-bus cell")
    _, _, flip = reversal(names, model["channels"], model["symmetries"])
    mode, pair, weights = 0, [0, 0], []
    if "balance" in model:
        from .port_balance import checked
        observer = checked(model, flip)
        pair = observer['pair']
        weights = observer['weights']
        mode = ('path', 'bounded', 'dual', 'signed').index(observer['mode']) + 1
    path = np.asarray(model["network"]["path"])
    if path.ndim != 1 or not len(path) or path.dtype.kind not in 'iu' or np.any(path >= n) or np.any(path < 0):
        raise ValueError("Invalid positive path")
    passive = np.asarray(model["passive"])
    if passive.dtype.kind != 'b' or passive.shape != (n,) or not np.array_equal(passive[flip], passive):
        raise ValueError("Invalid passive channels")
    active = ~passive
    law = np.asarray(model["law"], dtype=float)
    if law.shape != (5,) or not np.isfinite(law).all() or law[0] <= 0:
        raise ValueError("Invalid recurrence")
    b, a, c, d, e = law
    first = d == 0 and e == 0
    poles = np.array([a, 0]) if first else np.roots([1., -a, -d])
    if (first and a <= 0) or (not first and np.any((poles.imag == 0) & (poles.real < 0))):
        raise ValueError("Continuous real rescaling requires nonnegative real poles or a conjugate pair")
    if 1-a-d == 0:
        raise ValueError("Undefined DC gain")
    states, V, U = _maps(model, active, b)
    if V.shape != (len(states), n, 4) or U.shape != (len(states), 4):
        raise ValueError("Invalid network shape")
    corr = model["correction"]
    coeff = [corr[k] if corr else 0. for k in ("held", "cut", "low", "high")]
    params = np.array([model["step"], model["scale"], model["signal"]], dtype=float)
    if np.any(params <= 0):
        raise ValueError("Invalid physical scale")

    def columns(prefix, suffix):
        return [names.index(f"{prefix}{j+1}{suffix}") if gated else -1
                for j, gated in enumerate(active)]

    def ints(values):
        return "{" + ", ".join(str(int(x)) for x in values) + "}"

    dual = "".join(f"        projected += {_numbers(w)}*(ice[{int(j)}]-ice[{int(k)}]);\n"
                   for j, k, w in weights)
    columns_i = [names.index(f'ice{j+1}_prev') if mode >= 3 else 0 for j in range(n)]
    boundary = model.get('boundary', {})
    variant = boundary.get('mode')
    gains = boundary.get('gains', [0., 0.])
    smooth = variant in ('history', 'joint') and d != 0.
    rails = variant in ('rails', 'joint')

    # Only validated numbers enter the generated source. Model strings are never emitted.
    out = [
        "/* PortSwitch-SR. C99, binary64. Compile without fast-math or FP contraction. */",
        "#include <math.h>", "#include <float.h>", "#include <stddef.h>",
        f"enum {{ PS_N={n}, PS_INPUTS={len(names)}, PS_PATH={len(path)}, PS_COUNT={len(states)} }};",
        f"static const int ps_flip[] = {ints(flip)};",
        f"static const int ps_path[] = {ints(path)};",
        f"static const int ps_gate[] = {ints(columns('G',''))};",
        f"static const int ps_last[] = {ints(columns('G','_prev'))};",
        f"static const int ps_v[] = {ints([names.index(f'vce{i+1}_prev') for i in range(n)])};",
        f"static const int ps_ice[] = {ints(columns_i)};",
        f"enum {{ PS_SMOOTH={int(smooth)}, PS_RAILS={int(rails)}, PS_BIAS={int(any(gains))} }};",
        f"static const double ps_bias[2] = {_numbers(gains)};",
        f"enum {{ PS_MODE={mode}, PS_J={int(pair[0])}, PS_K={int(pair[1])} }};",
        f"static const int ps_input[] = {ints([names.index(k) for k in ('Udcp1_prev','Udcn1_prev','io_prev','vfvd')])};",
        f"static const double ps_base[5] = {_numbers(law)};",
        f"static const double ps_scale[3] = {_numbers(params)};",
        f"static const double ps_corr[4] = {_numbers(coeff)};",
        f"static const double ps_radius[2] = {_numbers(abs(poles))};",
        f"static const double ps_angle[2] = {_numbers(np.angle(poles))};",
        f"enum {{ PS_FIRST={int(first)}, PS_CORRECT={int(bool(corr))} }};",
        "static const unsigned char ps_digits[PS_COUNT][PS_N] = {",
        ",\n".join(ints(row) for row in states) + "};",
        "static const double ps_maps[PS_COUNT][PS_N+1][4] = {",
        ",\n".join(_numbers(row) for row in np.concatenate([V, U[:, None]], axis=1)) + "};",
        _RUNTIME.replace("@DUAL@", dual).replace("@LIMIT@", {
            None: "ps_corr[1]",
            "voltage": "ps_corr[1]",
            "current": "ps_corr[1]*fabs(i)",
            "memory": "ps_corr[1]*fabs(i-h)",
        }[basis])]
    return "\n".join(out)


_RUNTIME = r"""
/* One independent context per cell. Do not share it between trajectories. */
typedef struct {
    double ratio2, b, a, c, d, e;
    double g, older, up, upp, h, rho, previous_radius;
    unsigned int prior, gate;
    int started;
} ps_context;

int ps_init(ps_context *ctx, double dt) {
    if (!ctx || !(dt > 0.) || !isfinite(dt)) return -1;
    ps_context t = {0};
    double r = dt/ps_scale[0];
    t.ratio2 = r*r;
    t.b = r*ps_base[0];
    t.a = ps_base[1]; t.c = ps_base[2]; t.d = ps_base[3]; t.e = ps_base[4];
    if (r != 1.) {
        double dc = (ps_base[0]+t.c+t.e)/(1.-t.a-t.d);
        double p = pow(ps_radius[0],r), q = pow(ps_radius[1],r);
        t.a = PS_FIRST ? p : p*cos(ps_angle[0]*r)+q*cos(ps_angle[1]*r);
        t.d = PS_FIRST ? 0. : -p*q;
        t.e *= r;
        t.c = dc*(1.-t.a-t.d)-t.b-t.e;
    }
    if (!(t.b > 0.) || !isfinite(t.ratio2) || !isfinite(t.b) || !isfinite(t.a)
        || !isfinite(t.c) || !isfinite(t.d) || !isfinite(t.e)) return -1;
    *ctx = t;
    return 0;
}

static inline double ps_max(double a, double b) { return a > b ? a : b; }

static inline void ps_observe(ps_context *s, double i, double u, int same, double radius) {
    double g=s->g, older=s->older, up=s->up, threshold=.001*ps_scale[2];
    if (!s->started) {
        older=i; up=u;
    } else {
        double drift=i-s->h-s->b*u, error=drift-g*u;
        if (g && fabs(error)>threshold+(s->b+g)*radius && fabs(drift)<.5*fabs(error)) {
            g=0.; older=i; up=u;
        } else if (!g && fabs(error)>threshold && u) {
            double candidate=drift/u;
            if (candidate>ps_scale[1] && ((same && fabs(u)<fabs(up)) || i/u>ps_scale[1])) {
                g=candidate; older=i-g*u; up=u;
            }
        } else if (g) {
            if (PS_MODE>=2) {
                double shift=error/(g+s->b);
                u+=shift>radius ? radius : (shift < -radius ? -radius : shift);
                error=i-s->h-(g+s->b)*u;
                if (PS_SMOOTH && s->a && s->previous_radius>radius) {
                    double limit=g*s->previous_radius;
                    double move=error/s->a;
                    move=move>limit ? limit : (move < -limit ? -limit : move);
                    older+=move*(1.-radius/s->previous_radius);
                }
            }
            if (u && fabs(i)>threshold) {
                double du=u-s->a*up-s->d*s->upp;
                if (fabs(du)>.5*ps_max(fabs(u),ps_max(fabs(up),fabs(s->upp)))) {
                    double change=error/du;
                    if (fabs(change)<.5*g) { older-=change*up; g+=change; }
                }
            }
        }
    }
    double j=i-g*u;
    s->h=s->a*j+s->c*u+s->d*older+s->e*up;
    s->older=j; s->upp=up; s->up=u; s->g=g;
    if (PS_SMOOTH) s->previous_radius=radius;
}

static inline double ps_dot(const double *p, const double *x) {
    return (p[0]*x[0]+p[2]*x[2])+(p[1]*x[1]+p[3]*x[3]);
}

static inline int ps_trial(int id, double delta, const double *x, double *v) {
    const double (*m)[4]=ps_maps[id];
    double den=1.-delta*m[PS_N][2];
    if (!(den>0.)) return -3;
    double update=delta*ps_dot(m[PS_N],x)/den;
    for (int j=0;j<PS_N;j++) {
        v[j]=ps_dot(m[j],x)+update*m[j][2];
        if (!isfinite(v[j])) return -3;
    }
    return 0;
}

static inline int ps_class(double v, double f, int gate) {
    return v < -f ? 1 : (gate && v > f ? 2 : 0);
}

static inline int ps_index(const double *v, double f, const int *gate) {
    int index=0;
    for (int j=0;j<PS_N;j++)
        index=index*(ps_gate[j]<0 ? 2 : 3)+ps_class(v[j],f,gate[j]);
    return index;
}

/* Enumerate only if the active-set iteration stalls or approaches zero. */
static int ps_fallback(const double *x, double delta, const int *gate,
                       const double *prev, int held, double tol, signed char *out) {
    double best=DBL_MAX, v[PS_N], f=x[3];
    int pick=-1;
    for (int id=0;id<PS_COUNT;id++) {
        int feasible=1;
        for (int j=0;j<PS_N;j++) if (!gate[j] && ps_digits[id][j]==2) feasible=0;
        if (!feasible) continue;
        if (ps_trial(id,delta,x,v)) return -3;
        double worst=-DBL_MAX;
        for (int j=0;j<PS_N;j++) {
            int q=ps_digits[id][j];
            double loss=q==1 ? v[j]+f : q==2 ? f-v[j] : (gate[j] ? fabs(v[j])-f : -v[j]-f);
            worst=ps_max(worst,loss);
        }
        if (worst < best) { best=worst; pick=id; }
    }
    double peak=1e-15;
    for (int j=0;j<4;j++) peak=ps_max(peak,fabs(x[j]));
    if (pick<0 || best>1e-8*peak || ps_trial(pick,delta,x,v)) return -3;
    for (int j=0;j<PS_N;j++)
        out[j]=(held && f==0. && fabs(v[j])<tol) ? ps_class(prev[j],0.,gate[j]) : ps_digits[pick][j];
    return 0;
}

/* Returns 0 on success. Negative status leaves the input context unchanged. */
int ps_step(ps_context *ctx, const double *row, signed char *out) {
    if (!ctx || !row || !out || !(ctx->b>0.)) return -1;
    ps_context t=*ctx;
    double p=row[ps_input[0]], n=row[ps_input[1]], f=row[ps_input[3]];
    double i=row[ps_input[2]];
    if (!(f>=0.) || !isfinite(f) || !isfinite(p) || !isfinite(n) || !isfinite(i)) return -1;
    unsigned int gates=0, last=0;
    double raw[PS_N], margin=-DBL_MAX;
    for (int j=0;j<PS_N;j++) {
        raw[j]=row[ps_v[j]];
        if (!isfinite(raw[j])) return -1;
        if (ps_gate[j]<0) continue;
        double a=row[ps_gate[j]], b=row[ps_last[j]];
        if ((a!=0. && a!=1.) || (b!=0. && b!=1.)) return -1;
        gates|=(unsigned int)a<<j;
        last|=(unsigned int)b<<j;
        if (b) margin=ps_max(margin,-(raw[j]+f));
    }
    if (t.started && last!=t.gate) return -2;
    int edge=t.started && last!=t.prior, held=last==gates;
    double top=0., bottom=0., ct=fabs(p), cb=fabs(n);
    for (int j=0;j<PS_PATH;j++) {
        top+=raw[ps_path[j]]; bottom+=raw[ps_flip[ps_path[j]]];
        ct+=fabs(raw[ps_path[j]]); cb+=fabs(raw[ps_flip[ps_path[j]]]);
    }
    double u=.5*((p-top)-(n-bottom)), radius=0.;
    if (PS_MODE) {
        int l=ps_flip[PS_K], r=ps_flip[PS_J];
        double x1=raw[PS_J]-raw[PS_K], x2=raw[l]-raw[r];
        double a=fabs(raw[PS_J])+fabs(raw[PS_K]), b=fabs(raw[l])+fabs(raw[r]);
        u=a<b ? x1 : (a>b ? x2 : .5*(x1+x2));
        if (PS_MODE>=2) {
            double hi=ps_max(ps_max(x1,x2),ps_max(p-top,bottom-n));
            double neg=ps_max(ps_max(-x1,-x2),ps_max(top-p,n-bottom));
            double amp=ps_max(ps_max(a,b),ps_max(ct,cb));
            if (amp) t.rho=ps_max(t.rho,(hi+neg)/amp);
            radius=t.rho*(2.*(a<b?a:b)+t.rho*(fabs(p)+fabs(n)));
            if (!isfinite(radius)) return -3;
        }
    }
    double ice[PS_N]={0};
    if (PS_MODE>=3) {
        double projected=0.;
        for (int j=0;j<PS_N;j++) {
            ice[j]=row[ps_ice[j]];
            if (!isfinite(ice[j])) return -1;
        }
@DUAL@        i=.5*(i+projected);
    }
    ps_observe(&t,i,u,!edge,radius);
    if (PS_RAILS) { p=top+u; n=bottom-u; }
    t.started=1; t.prior=last; t.gate=gates;
    double h=t.h;
    if (PS_CORRECT && held && margin>0. && t.g==0.) {
        double slope=edge ? (margin<=@LIMIT@ ? ps_corr[2] : ps_corr[3]) : ps_corr[0];
        h+=slope*i*t.ratio2;
    }
    if (PS_BIAS && i*u>0. && t.g==0.) h+=ps_bias[!held]*i*t.ratio2;
    if (!isfinite(h) || !isfinite(u) || !isfinite(t.g) || !isfinite(p) || !isfinite(n)) return -3;
    if (PS_MODE==4 && !i && !f && held) {
        /* Use matched signs only for the prior-state classifier. */
        for (int j=0;j<PS_N;j++) {
            int k=ps_flip[j];
            if (j<k && ((gates>>j)&(gates>>k)&1u)
                && !raw[j] && !raw[k] && !ice[j] && !ice[k]
                && !!signbit(raw[j])!=!!signbit(raw[k])
                && !!signbit(raw[j])==!!signbit(ice[j])
                && !!signbit(raw[k])==!!signbit(ice[k])) {
                raw[j]=copysign(1.,raw[j]); raw[k]=copysign(1.,raw[k]);
            }
        }
    }
    double direction=i ? i : p-n;
    for (int j=0;j<PS_N && !direction;j++) direction=raw[j]-raw[ps_flip[j]];
    for (int k=0;k<2 && !direction;k++) {
        unsigned int bits=k ? last : gates;
        for (int j=0;j<PS_N && !direction;j++)
            direction=(int)((bits>>j)&1u)-(int)((bits>>ps_flip[j])&1u);
    }
    if (!direction) direction=h;
    int swap=direction<0., gate[PS_N];
    double prev[PS_N], v[PS_N], x[4]={swap?n:p, swap?p:n, swap?-h:h, f};
    for (int j=0;j<PS_N;j++) {
        int k=swap ? ps_flip[j] : j;
        prev[j]=raw[k]; gate[j]=(gates>>k)&1u;
    }
    double delta=t.g+(t.b-ps_base[0]);
    double tol=128.*DBL_EPSILON*ps_max(fabs(p),fabs(n));
    int id=ps_index(prev,f,gate), done=0;
    signed char result[PS_N];
    for (int iteration=0;iteration<6;iteration++) {
        if (ps_trial(id,delta,x,v)) return -3;
        int next=ps_index(v,f,gate);
        if (next==id) {
            int tiny=0;
            if (!f) for (int j=0;j<PS_N;j++) tiny|=fabs(v[j])<=tol;
            if (!tiny) {
                for (int j=0;j<PS_N;j++) result[j]=ps_digits[id][j];
                done=1;
            }
            break;
        }
        id=next;
    }
    if (!done && ps_fallback(x,delta,gate,prev,held,tol,result)) return -3;
    if (!direction) {
        for (int j=0;j<PS_N;j++) if (result[j]!=result[ps_flip[j]]) return -4;
    }
    for (int j=0;j<PS_N;j++) out[j]=result[swap ? ps_flip[j] : j];
    *ctx=t;
    return 0;
}

/* Each batch starts with a reset. Keep ps_context for streaming or chunked use. */
int ps_batch(const double *x, signed char *out, size_t count, double dt) {
    ps_context t;
    if (!x || !out || !count || ps_init(&t,dt)) return -1;
    for (size_t k=0;k<count;k++) {
        int rc=ps_step(&t,x+k*PS_INPUTS,out+k*PS_N);
        if (rc) return rc;
    }
    return 0;
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = export(json.loads(args.model.read_bytes()))
    with args.output.open("x", encoding="ascii", newline="\n") as f:
        f.write(source)


if __name__ == "__main__":
    main()
