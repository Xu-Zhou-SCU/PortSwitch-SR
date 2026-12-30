"""C99 emission for the optional paired measurement observer."""
from .port_resolution import (BAND, RAIL, DUAL, ORBIT, PAIRED, TRUST, JOINT, LAG, LOCAL,
                              MODES, ROBUST, SHUNT, SIGNED, SUPPORTED, slopes)


def _limited(mode):
    """C99 update in the same operation order as the array observer."""
    code = """            double half=.5*fabs(row[ps_input[2]]-projected);
            double delta=third-i, dist=fabs(delta);
"""
    if mode == 'bracket':
        return code + "            if (dist<half) i+=delta/3.;\n"
    if mode == 'winsor':
        return code + "            i+=(dist>half ? copysign(half,delta) : delta)/3.;\n"
    if mode == 'biweight':
        return code + """            if (dist<half) {
                double ratio=dist/half, taper=1.-ratio*ratio;
                i+=(delta/3.)*(taper*taper);
            }
"""
    if mode == 'cauchy':
        return code + """            if (half>0.) {
                double ratio=dist<half ? dist/half : half/dist;
                double square=ratio*ratio, w=(dist<half ? 1. : square)/(1.+square);
                i+=(delta/3.)*w;
            }
"""
    raise ValueError("Unknown bounded current estimator")


def _orbit_test(mode):
    """Generate only the predicates needed by this observer."""
    code = """
            int supported=last!=0;
            for (int j=0;j<PS_N;j++) {
                if (((last>>j)^(last>>ps_flip[j]))&1u) supported=0;
            }"""
    if mode != 'orbit_fixed':
        code += """
            int flow=0;
            for (int j=0;j<PS_N;j++) {
                int k=ps_flip[j];
                if (!((last>>j)&(last>>k)&1u)) continue;
                double drop=f, pos=f*ps_g[j][0], neg=f*ps_g[k][0];"""
        if mode == 'orbit_clear':
            code += """
                drop+=radius;
                pos+=t.eta*fabs(ice[j]);
                neg+=t.eta*fabs(ice[k]);"""
        code += """
                if (raw[j]>drop && raw[k]<-drop && ice[j]>pos && ice[k]<-neg) flow=1;
            }
            supported=supported && flow;"""
    return code


def emit(model, weights, numbers, dual):
    mode = model.get('resolution')
    default = dict(STATE='', PROPERTY='', MOVE='double move=error/s->a;',
                   CORRECT='older+=move*(1.-radius/s->previous_radius);',
                   EXCITATION='if (fabs(du)>.5*ps_max(fabs(u),ps_max(fabs(up),fabs(s->upp)))) {',
                   LAG_RADIUS='', OBSERVE='', NEW_SHUNT='', DUAL=dual+"        i=.5*(i+projected);",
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
    if mode in ('forward', 'reciprocal', *MODES, *JOINT, *SHUNT, *LAG):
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
    if mode in ('reciprocal', *MODES, *JOINT, *SHUNT, *LAG):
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
    if mode in PAIRED:
        # Generate only the chosen projection. No input-format or dt selector.
        balance = mode in ('pair_kcl', 'pair_clip')
        code += """
        if (t.eta*t.rho>DBL_EPSILON
                && !(t.eta*t.eta>ps_max(t.rho,DBL_EPSILON))
                && !(t.rho*t.rho>ps_max(t.eta,DBL_EPSILON))) {
            margin=-DBL_MAX;"""
        if balance:
            code += """
            double adjusted[PS_N], port=0.;"""
        code += """
            for (int j=0;j<PS_N;j++) {
                int on=(last>>j)&1u, passive=ps_gate[j]<0;
                double base=ps_g[j][0], knee=f*base;
                int state=ps_class(raw[j],f,on);
                int other=ice[j]<(passive?0.:-knee) ? 1 : (on && ice[j]>knee ? 2 : 0);"""
        if balance:
            code += """
                adjusted[j]=ice[j];"""
        code += """
                if (state==other && raw[j] && ice[j]) {
                    double g=ps_g[j][state], shift=passive ? g : state==1 ? g-base : base-g;
                    double target=(ice[j]-f*shift)/g;"""
        if mode == 'pair_mean':
            code += """
                    double w=.5;"""
        else:
            code += """
                    double sv=t.rho*fabs(raw[j]), si=t.eta*fabs(ice[j])/g;
                    double peak=ps_max(sv,si);
                    double rv=peak ? sv/peak : 0., ri0=peak ? si/peak : 0.;
                    double w=peak ? rv*rv/(rv*rv+ri0*ri0) : 0.;"""
        code += """
                    raw[j]+=w*(target-raw[j]);
                    if (!isfinite(raw[j])) return -3;"""
        if balance:
            code += """
                    adjusted[j]+=g*(raw[j]-target);"""
        code += """
                }
                if (on) margin=ps_max(margin,-(raw[j]+f));
            }
            top=0.; bottom=0.;
            for (int j=0;j<PS_PATH;j++) {
                top+=raw[ps_path[j]]; bottom+=raw[ps_flip[ps_path[j]]];
            }
            int l=ps_flip[PS_K], r=ps_flip[PS_J];
            double x1=raw[PS_J]-raw[PS_K], x2=raw[l]-raw[r];
            double a=fabs(raw[PS_J])+fabs(raw[PS_K]), b=fabs(raw[l])+fabs(raw[r]);
            double updated=a<b ? x1 : (a>b ? x2 : .5*(x1+x2));
            radius+=fabs(updated-u);
            u=updated;"""
        if balance:
            for j, k, w in weights:
                code += f"\n            port+={numbers(w)}*(adjusted[{j}]-adjusted[{k}]);"
            code += """
            double direct=row[ps_input[2]];
            updated=.5*(direct+port);"""
            if mode == 'pair_clip':
                code += """
            double lo=direct<projected?direct:projected, hi=direct>projected?direct:projected;
            updated=updated<lo?lo:updated>hi?hi:updated;"""
            code += """
            ri+=fabs(updated-i);
            i=updated;"""
        code += """
        }
"""
    if mode in DUAL or mode in ORBIT or mode in BAND:
        # Raw branch and rail arrays remain unchanged in the observer.
        code += """
        if (t.eta*t.rho>DBL_EPSILON
                && !(t.eta*t.eta>ps_max(t.rho,DBL_EPSILON))
                && !(t.rho*t.rho>ps_max(t.eta,DBL_EPSILON))) {"""
        if mode in SUPPORTED:
            code += _orbit_test(mode)
            code += """
            if (supported) {"""
        code += """
            double v[PS_N];"""
        if mode == 'dual_joint':
            code += """
            double adjusted[PS_N];"""
        code += """
            for (int j=0;j<PS_N;j++) {
                int on=(last>>j)&1u, passive=ps_gate[j]<0;
                double base=ps_g[j][0], knee=f*base;
                int state=ps_class(raw[j],f,on);
                int other=ice[j]<(passive?0.:-knee) ? 1 : (on && ice[j]>knee ? 2 : 0);
                v[j]=raw[j];"""
        if mode == 'dual_joint':
            code += """
                adjusted[j]=ice[j];"""
        code += """
                if (state==other && raw[j] && ice[j]) {
                    double g=ps_g[j][state], shift=passive ? g : state==1 ? g-base : base-g;
                    double target=(ice[j]-f*shift)/g;
                    double sv=t.rho*fabs(raw[j]), si=t.eta*fabs(ice[j])/g;
                    double peak=ps_max(sv,si);
                    double rv=peak ? sv/peak : 0., ri0=peak ? si/peak : 0.;
                    double w=peak ? rv*rv/(rv*rv+ri0*ri0) : 0.;
                    v[j]+=w*(target-raw[j]);
                    if (!isfinite(v[j])) return -3;"""
        if mode == 'dual_joint':
            code += """
                    adjusted[j]+=g*(v[j]-target);"""
        code += """
                }
            }
            int l=ps_flip[PS_K], r=ps_flip[PS_J];
            double x1=(v[PS_J]-v[PS_K])-(raw[PS_J]-raw[PS_K]);
            double x2=(v[l]-v[r])-(raw[l]-raw[r]);
            int agree=(x1>0. && x2>0.) || (x1<0. && x2<0.);"""
        if mode in ('dual_gate', 'orbit_fixed', 'orbit_flow', 'orbit_clear') or mode in BAND:
            code += """
            agree=agree && ps_max(fabs(x1),fabs(x2))<=radius;"""
        code += """
            double cap=fmin(radius,.5*fabs(u));
            double du=agree ? copysign(fmin(fmin(fabs(x1),fabs(x2)),cap),x1) : 0.;"""
        if mode not in BAND:
            code += "\n            double di=0.;"
        if mode in ('dual_state', 'dual_joint', 'orbit_ratio'):
            code += """
            double half=.5*fabs(row[ps_input[2]]-projected);"""
        if mode in ('dual_state', 'orbit_ratio'):
            code += """
            double bound=i ? fmin(half,fabs(i))/fabs(i) : 0.;
            double fraction=u ? du/u : 0.;
            double ratio=fmax(-bound,fmin(fraction,bound));
            du=ratio*u; di=ratio*i;"""
        if mode == 'dual_joint':
            code += """
            double port=0.;"""
            for j, k, w in weights:
                code += f"\n            port+={numbers(w)}*(adjusted[{j}]-adjusted[{k}]);"
            code += """
            di=du ? fmax(-half,fmin(.5*(port-projected),half)) : 0.;"""
        if mode in BAND:
            # No current displacement in the voltage-only observers.
            if mode in ('band_overlap', 'band_dual'):
                code += "\n            du*=.5;"
            if mode != 'band_move':
                code += "\n            radius=fmax(0.,radius-fabs(du));"
            code += "\n            u+=du;"
        else:
            code += """
            u+=du; radius+=fabs(du); i+=di; ri+=fabs(di);"""
        if mode in SUPPORTED:
            code += """
            }"""
        code += """
        }
"""
    if mode in RAIL:
        code += """
        if (t.eta*t.rho>DBL_EPSILON
                && !(t.eta*t.eta>ps_max(t.rho,DBL_EPSILON))
                && !(t.rho*t.rho>ps_max(t.eta,DBL_EPSILON))) {
            double ep=p-(top+u), en=n-(bottom-u);"""
        if mode == 'rail_concord':
            code += """
            double common=copysign(fmin(fabs(ep),fabs(en)),ep);
            int alike=(ep>0.)==(en>0.);
            double even=alike ? .5*common : 0., odd=alike ? 0. : common;"""
        else:
            if mode != 'rail_odd':
                code += "\n            double even=.25*(ep+en);"
            if mode != 'rail_even':
                code += "\n            double odd=.5*(ep-en);"
        if mode != 'rail_odd':
            code += "\n            top+=even; bottom+=even;"
        if mode != 'rail_even':
            code += """
            int l=ps_flip[PS_K], r=ps_flip[PS_J];
            double cost=fmin(fabs(raw[PS_J])+fabs(raw[PS_K]),fabs(raw[l])+fabs(raw[r]));
            double peak=ps_max(cost,ps_max(ct,cb));
            if (peak>0.) {
                double a=cost/peak, b=ct/peak, c=cb/peak;
                double w=a*a/(a*a+.25*(b*b+c*c));
                double bound=fmin(radius,.5*fabs(u));
                double shift=fmax(-bound,fmin(w*odd,bound));
                u+=shift; radius=fmax(0.,radius-fabs(shift));
            }"""
        code += """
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
    state = '    double eta, ri, ru, rh;\n'
    if mode in JOINT:
        code += """\n        int mixed=t.eta*t.rho>DBL_EPSILON
            && !(t.eta*t.eta>ps_max(t.rho,DBL_EPSILON))
            && !(t.rho*t.rho>ps_max(t.eta,DBL_EPSILON));"""
        if mode != 'transport':
            code += """\n        if (mixed) {
            double alt[PS_N], third=0.;
            for (int j=0;j<PS_N;j++) {
                int state=ps_class(raw[j],f,(last>>j)&1u);
                double base=ps_g[j][0], g=ps_g[j][state];
                double shift=ps_gate[j]<0 ? g : state==1 ? g-base : base-g;
                alt[j]=g*raw[j]+f*shift;
            }
"""
            for j, k, w in weights:
                code += f'            third+={numbers(w)}*(alt[{j}]-alt[{k}]);\n'
            if mode in ROBUST:
                code += _limited(mode)
            elif mode == 'consensus':
                code += """            double direct=row[ps_input[2]];
            double lo=direct<projected?direct:projected, hi=direct>projected?direct:projected;
            i=third<lo?lo:third>hi?hi:third;
"""
            else:
                code += "            i=(2.*i+third)/3.;\n"
            code += "        }"
        if mode in SIGNED:
            state += '    double di, du, dh;\n    unsigned int mixed;\n'
            code += """\n        t.mixed=((ctx->mixed<<1)|(unsigned int)mixed)&7u;
        if (mixed) {
            int left=ps_flip[PS_K], right=ps_flip[PS_J];
            double center=.5*((raw[PS_J]-raw[PS_K])+(raw[left]-raw[right]));
            t.di=.5*(row[ps_input[2]]-projected);
            t.du=u-center;
            t.dh=(t.a*t.di+t.c*t.du)+(t.d*ctx->di+t.e*ctx->du);
            if (!isfinite(t.dh)) return -3;
        }"""
            shrink = shrink.replace('            z=copysign', """            if (t.mixed==7u) {
                double projected_error=fabs((t.di-t.b*t.du)-ctx->dh);
                if (projected_error<err) err=projected_error;
            }
            z=copysign""")
    if mode in LAG:
        if mode in ('lag_equal', 'lag_joint', 'trust_joint'):
            default['MOVE'] = """int shared=limit>threshold && s->a*(s->a+s->d)>0.
                        && fabs(s->a+s->d)>=.5*fabs(s->a);
                    double coefficient=shared?s->a+s->d:s->a;
                    double move=error/coefficient;"""
        elif mode == 'lag_center' or mode in TRUST or mode in PAIRED or mode in DUAL or mode in ORBIT or mode in BAND or mode == 'budget_clip':
            default['MOVE'] = """double move=limit>threshold && s->d<0.
                        ? s->a*error/(1.-s->d) : error/s->a;"""
        if mode in TRUST or mode in PAIRED or mode in DUAL or mode in ORBIT or mode in BAND or mode == 'budget_clip':
            if mode == 'trust_linear':
                confidence = "weight=removed/limit;"
            elif mode == 'trust_ratio':
                confidence = """double ratio=removed/(removed+threshold);
                        weight=ratio*ratio/(ratio*ratio+(1.-ratio)*(1.-ratio));"""
            else:
                confidence = """double ratio=removed>=threshold ? 1. : removed/threshold;
                        weight=ratio*ratio;"""
            default['CORRECT'] = """double taper=1.-radius/s->previous_radius;
                    double weight=0.;
                    if (limit>threshold) {
                        double removed=(limit-threshold)*taper;
                        """ + confidence + """
                        double base=error/s->a;
                        base=base>limit ? limit : (base < -limit ? -limit : base);
                        move=base+weight*(move-base);
                    }
                    move*=taper;
                    older+=move;"""
            if mode == 'trust_joint':
                default['CORRECT'] += "\n                    if (limit>threshold) error-=coefficient*weight*move;"
        if mode in ('lag_budget', 'lag_joint'):
            coefficient = 'coefficient' if mode == 'lag_joint' else 's->a'
            default['CORRECT'] = f"""double applied=move*(1.-radius/s->previous_radius);
                    older+=applied;
                    if (limit>threshold) error-={coefficient}*applied;"""
        if mode == 'budget_lag':
            default['CORRECT'] += """
                    if (limit>threshold) error-=s->a*weight*move;"""
        if mode == 'budget_pair':
            default['MOVE'] = """double move=error/s->a, lag2=0.;
                    if (limit>threshold) {
                        double norm=s->a*s->a+s->d*s->d;
                        double bound2=g*s->older_radius;
                        move=s->a*error/norm;
                        lag2=s->d*error/norm;
                        lag2=lag2>bound2 ? bound2 : (lag2 < -bound2 ? -bound2 : lag2);
                    }"""
            default['CORRECT'] += """
                    if (limit>threshold) error-=s->a*move+s->d*(weight*taper*lag2);"""
        if mode in ('lag_joint', 'budget_pair', 'budget_span', 'budget_clip'):
            state += '    double older_radius;\n'
            default['LAG_RADIUS'] = 's->older_radius=s->previous_radius;\n    '
        if mode in ('budget_span', 'budget_clip'):
            update = ('error*=threshold/width;' if mode == 'budget_span'
                      else 'error=copysign(fmax(0.,fabs(error)-width),error);')
            default['EXCITATION'] = """
                double width=g*(fabs(s->a)*s->previous_radius+fabs(s->d)*s->older_radius);
                if (PS_SMOOTH && width>threshold) """ + update + """
                """ + default['EXCITATION']
        if mode == 'lag_joint':
            default['EXCITATION'] = """double cut=.5*ps_max(fabs(u),ps_max(fabs(up),fabs(s->upp)));
                double span=radius+fabs(s->a)*s->previous_radius+fabs(s->d)*s->older_radius;
                if (g*span>threshold) cut=ps_max(cut,span);
                if (fabs(du)>cut) {"""
    if mode in SHUNT:
        peak = mode in ('envelope', 'variance')
        observe = "\n                double q=(g+s->b)*radius;"
        if peak:
            state += '    double peak_error;\n'
            default['NEW_SHUNT'] = " s->peak_error=0.;"
            observe += "\n                q=s->peak_error=ps_max(s->peak_error,q);"
        observe += "\n                if (q>threshold) {"
        if mode in ('project', 'envelope'):
            observe += "\n                    error=0.;"
        else:
            observe += "\n                    double ratio=threshold/q;"
            observe += "\n                    error*=" + ("ratio*ratio;" if peak else "ratio;")
        default['OBSERVE'] = observe + """
                    u=(i-s->h-error)/(g+s->b);
                }"""
    return dict(default, DUAL=code, STATE=state, SHRINK=shrink)
