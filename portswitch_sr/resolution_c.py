"""C99 emission for the optional paired measurement observer."""
from .port_resolution import LOCAL, MODES, slopes


def emit(model, weights, numbers, dual):
    mode = model.get('resolution')
    default = dict(STATE='', PROPERTY='', DUAL=dual+"        i=.5*(i+projected);",
                   CHECK=' && !i', PAIR='!ice[j] && !ice[k]', SHRINK='')
    if mode is None:
        return default
    default.update(CHECK='', PAIR='((!i && !ice[j] && !ice[k]) || (ice[j] && ice[k]))')
    if mode == 'sign':
        return default
    code = dual + '        double norm=0.;\n'
    for j, k, w in weights:
        code += f'        norm+={numbers(abs(w))}*(fabs(ice[{j}])+fabs(ice[{k}]));\n'
    code += """        norm+=fabs(i);
        t.eta=ps_max(t.eta,fabs(i-projected)/ps_max(norm,.001*ps_scale[2]));
        double ri=.5*norm*t.eta;
        i=.5*(i+projected);
"""
    if mode in ('forward', 'reciprocal', *MODES):
        table, _ = slopes(model)
        default['PROPERTY'] = 'static const double ps_g[PS_N][3] = '+numbers(table)+';\n'
        code += """        if (t.eta*t.eta>ps_max(t.rho,DBL_EPSILON)) {
            double alt[PS_N];
            for (int j=0;j<PS_N;j++) {
                int state=ps_class(raw[j],f,(last>>j)&1u);
                double base=ps_g[j][0], g=ps_g[j][state];
                double shift=ps_gate[j]<0 ? g : state==1 ? g-base : base-g;
                alt[j]=g*raw[j]+f*shift;
            }
            i=0.;
"""
        for j, k, w in weights:
            code += f'            i+={numbers(w)}*(alt[{j}]-alt[{k}]);\n'
        code += """            ri=.5*norm*t.rho;
        }
"""
    if mode in ('reciprocal', *MODES):
        code += """        if (t.rho*t.rho>ps_max(t.eta,DBL_EPSILON)) {
            margin=-DBL_MAX;
            for (int j=0;j<PS_N;j++) {
                int on=(last>>j)&1u, passive=ps_gate[j]<0;
                double base=ps_g[j][0], knee=f*base;
                int state=ice[j]<(passive?0.:-knee) ? 1 : (on && ice[j]>knee ? 2 : 0);
                double g=ps_g[j][state], shift=passive ? g : state==1 ? g-base : base-g;
                raw[j]=(ice[j]-f*shift)/g;
                if (!isfinite(raw[j])) return -3;
                if (on) margin=ps_max(margin,-(raw[j]+f));
            }
            top=0.; bottom=0.;
            for (int j=0;j<PS_PATH;j++) {
                top+=raw[ps_path[j]]; bottom+=raw[ps_flip[ps_path[j]]];
            }
            int l=ps_flip[PS_K], r=ps_flip[PS_J];
            double x1=raw[PS_J]-raw[PS_K], x2=raw[l]-raw[r];
            double a=fabs(raw[PS_J])+fabs(raw[PS_K]), b=fabs(raw[l])+fabs(raw[r]);
            u=a<b ? x1 : (a>b ? x2 : .5*(x1+x2));
            radius=t.eta*(2.*(a<b?a:b)+t.eta*(fabs(p)+fabs(n)));
        }
"""
    if mode in LOCAL:
        code = code.replace('double ri=.5*norm*t.eta;', 'double ri=.5*fabs(i-projected);')
    if mode == 'instant':
        code += """        t.ri=ri;
        if (!isfinite(ri) || !isfinite(radius)) return -3;"""
        shrink = """            double err=t.ri+fabs(t.b)*radius;
            z=copysign(ps_max(0.,fabs(z)-err),z);
"""
        return dict(default, DUAL=code, STATE='    double eta, ri;\n', SHRINK=shrink)
    code += """        double old_i=ctx->started ? ctx->ri : ri, old_u=ctx->started ? ctx->ru : radius;
        t.ri=ri; t.ru=radius;
        t.rh=(fabs(t.a)*ri+fabs(t.c)*radius)+(fabs(t.d)*old_i+fabs(t.e)*old_u);
        if (!isfinite(t.rh) || !isfinite(ri) || !isfinite(radius)) return -3;"""
    shrink = """            double err=(t.ri+fabs(t.b)*radius)+ctx->rh;
            z=copysign(ps_max(0.,fabs(z)-err),z);
"""
    if mode in MODES:
        if mode == 'rms':
            code = code.replace('t.rh=(fabs(t.a)*ri+fabs(t.c)*radius)+(fabs(t.d)*old_i+fabs(t.e)*old_u);',
                                """if (!held) {
            double a=t.a*ri, c=t.c*radius, d=t.d*old_i, e=t.e*old_u;
            t.rh=(a*a+c*c)+(d*d+e*e);
        }""")
            shrink = """            double uerr=t.b*radius;
            double err=sqrt((t.ri*t.ri+uerr*uerr)+ctx->rh);
            z=copysign(ps_max(0.,fabs(z)-err),z);
"""
        else:
            code = code.replace('t.rh=(', 'if (!held) t.rh=(')
    return dict(default, DUAL=code, STATE='    double eta, ri, ru, rh;\n', SHRINK=shrink)
