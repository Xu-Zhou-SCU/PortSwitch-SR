"""Synthetic independent network identities for absolute_gain; no archives required."""
import unittest
import numpy as np
from portswitch_sr.scale_consistency import reconcile_scales

G=np.array([.05,.2,.8]);B=np.array([.01,.03,-.07])
PORTS=('io27','io14','io93')
N=450;P=128

def signal(vf=.001):
    rng=np.random.default_rng(1834)
    n=N+2
    z=rng.normal(size=(n,2))*.02
    line=np.column_stack([z,-z.sum(axis=1)])
    dc=rng.uniform(.8,1.2,n)
    data={'vfvd':np.full(N,vf),'G1':rng.integers(0,2,N),'s9_prev':rng.integers(0,3,N)}
    def add(key,u):
        for lag in range(3):
            data[key+('_prev' if lag==0 else '_prev'+str(lag+1))]=u[2-lag:2-lag+N]
    add('udc',dc)
    for j,k in enumerate(PORTS):
        a,b=rng.integers(0,3,(2,n))
        u=(line[:,j]+dc*G[b]+(B[b]-B[a])*vf)/(G[a]+G[b])
        add(k,line[:,j])
        for state,v,dev in [(a,u,k[2]),(b,dc-u,k[3])]:
            add('vce'+dev,v)
            add('ice'+dev,G[state]*v+B[state]*vf)
    names=list(data);rng.shuffle(names)
    return np.column_stack([data[k] for k in names]),names

def perturb(z,names,gains):
    a=z.copy()
    for port,g in zip(PORTS,gains):
        ids=[j for j,k in enumerate(names) if k.startswith((port+'_','ice'+port[2]+'_','ice'+port[3]+'_'))]
        a[:,ids]*=g
    return a


def scale(x,names,current=(1.,)*3,voltage=1.,drop=1.):
    y=perturb(x,names,current)
    y[:,[j for j,k in enumerate(names) if k.startswith(('vce','udc'))]]*=voltage
    y[:,names.index('vfvd')]*=drop
    return y

def fit(x,names):
    return reconcile_scales(x,names,G,B,prefix=P,trusted_law=True)

class TestScaleConsistency(unittest.TestCase):
    def test_mixed_ratios(self):
        x,names=signal()
        g=(.99,1.002,1.013);b=1.003;d=.98
        observed=scale(x,names,g,b,d)
        before=observed.copy()
        a,info=fit(observed,names)
        self.assertEqual(info['corrected_rows'],N-P)
        self.assertFalse(info['absolute_scale_identified'])
        for port,c in zip(PORTS,g):
            self.assertAlmostEqual(info['current_factors'][port],b/c,places=12)
        self.assertAlmostEqual(info['drop_factor'],b/d,places=11)
        target=scale(x,names,(b,)*3,b,b)
        np.testing.assert_array_equal(observed,before)
        np.testing.assert_array_equal(a[:P],observed[:P])
        np.testing.assert_allclose(a[P:],target[P:],rtol=1e-11,atol=1e-14)

    def test_unknown_common_scale(self):
        x,names=signal()
        y=scale(x,names,(1.002,)*3,1.002,1.002)
        out,meta=fit(y,names)
        self.assertFalse(meta['applied'])
        np.testing.assert_array_equal(out,y)
        z=scale(x,names,voltage=1.002,drop=1.002)
        w=scale(x,names,current=(1/1.002,)*3)
        m1,m2=fit(z,names)[1],fit(w,names)[1]
        self.assertFalse(m1['absolute_scale_identified'])
        for k in PORTS:
            self.assertAlmostEqual(m1['current_factors'][k],m2['current_factors'][k],places=12)

    def test_unknown_drop(self):
        x,names=signal(0.)
        a,m=fit(perturb(x,names,(1.004,)*3),names)
        self.assertIsNone(m['drop_factor'])
        np.testing.assert_allclose(a[P:],x[P:],atol=1e-14)
        x,names=signal()
        x[:,names.index('vfvd')]=0.
        a,m=fit(x,names)
        self.assertFalse(m['applied'])
        np.testing.assert_array_equal(a,x)

    def test_stop_and_prefix(self):
        x,names=signal()
        y=scale(x,names,voltage=.998)
        expected,_=fit(y,names)
        for key in ('vce1_prev3','io27_prev','ice9_prev2','vfvd'):
            v=y.copy()
            v[300,names.index(key)]+=.001
            a,meta=fit(v,names)
            self.assertEqual(meta['first_invalid'],300)
            np.testing.assert_array_equal(a[:300],expected[:300])
            np.testing.assert_array_equal(a[300:],v[300:])

    def test_no_trust_and_degeneracy(self):
        x,names=signal()
        y=scale(x,names,voltage=1.002)
        a,m=reconcile_scales(y,names,G,B,prefix=P)
        self.assertFalse(m['applied'])
        np.testing.assert_array_equal(a,y)
        for z in (np.zeros_like(y),y[:P],y.astype(np.float16).astype(float)):
            a,m=fit(z,names)
            self.assertFalse(m['applied'])
            np.testing.assert_array_equal(a,z)
        with self.assertRaises(ValueError):
            reconcile_scales(x,names,G,B,trusted_law=1)
        with self.assertRaises(ValueError):
            reconcile_scales(x,names,G,[1.,np.nan,2.],trusted_law=True)
        with self.assertRaises(ValueError):
            fit(x[:,:-1],names)

if __name__=='__main__':unittest.main()
