"""Synthetic independent network identities for absolute_gain; no archives required."""
import unittest
import numpy as np
from portswitch_sr.absolute_gain import correct_absolute_gain

G=np.array([.05,.2,.8]);B=np.array([.01,.03,-.07])
PORTS=('io27','io14','io93')
N=450;P=128

def signal():
    rng=np.random.default_rng(1834)
    n=N+2
    z=rng.normal(size=(n,2))*.02
    line=np.column_stack([z,-z.sum(axis=1)])
    dc=rng.uniform(.8,1.2,n); vf=.001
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

def estimate(z,names,trust=True):
    return correct_absolute_gain(z,names,G,B,prefix=P,trusted_reference=trust)

class TestAnchor(unittest.TestCase):
    def test_common_and_different_multiplier(self):
        x,names=signal()
        for g in ((1.02,)*3,(.99,1.004,1.003)):
            y=perturb(x,names,g);copy=y.copy()
            a,m=estimate(y,names)
            self.assertEqual(m['corrected_rows'],N-P)
            for k,t in zip(PORTS,g):
                self.assertAlmostEqual(m['factors'][k],1/t,places=12)
            np.testing.assert_array_equal(y,copy)
            np.testing.assert_array_equal(a[:P],y[:P])
            np.testing.assert_allclose(a[P:],x[P:],rtol=1e-12,atol=1e-14)
            y[:,names.index('s9_prev')]=0
            y[:,names.index('G1')]=0
            self.assertEqual(estimate(y,names)[1],m)

    def test_fallback_on_common_change_and_voltage_mismatch(self):
        x,names=signal()
        y=perturb(x,names,(.99,)*3)
        expected,_=estimate(y,names)
        for kind in ('voltage','phase','common'):
            z=y.copy()
            if kind=='voltage':z[300,names.index('vce2_prev3')]+=.0001
            elif kind=='phase':z[300,names.index('ice2_prev2')]+=.01
            else:z[300:]=perturb(x[300:],names,(1.002,)*3)
            a,m=estimate(z,names)
            self.assertEqual(m['corrected_rows'],300-P)
            np.testing.assert_array_equal(a[:300],expected[:300])
            np.testing.assert_array_equal(a[300:],z[300:])

    def test_no_trust_and_degeneracy(self):
        x,names=signal();y=perturb(x,names,(.998,)*3)
        a,m=estimate(y,names,False)
        self.assertFalse(m['applied'])
        np.testing.assert_array_equal(a,y)
        for kind in ('missing_rank','quantized','invalid_kvl','missing_signal'):
            z=y.copy()
            if kind=='missing_rank':z[:,[names.index(k+'_prev') for k in PORTS]]=0.
            elif kind=='quantized':z=z.astype(np.float16).astype(float)
            elif kind=='invalid_kvl':z[0,names.index('udc_prev')]+=1.
            else:
                with self.assertRaises(ValueError):estimate(z[:,1:],names)
                continue
            a,m=estimate(z,names)
            self.assertFalse(m['applied'])
            np.testing.assert_array_equal(a,z)

    def test_invalid_parameters_and_missing_fields(self):
        x,names=signal()
        result,meta=correct_absolute_gain(x,names,G,B)
        np.testing.assert_array_equal(result,x)
        self.assertFalse(meta['applied'])
        for par in (dict(trusted_reference=1),dict(prefix=1),dict(prefix=128.0)):
            with self.assertRaises(ValueError):
                correct_absolute_gain(x,names,G,B,**par)
        for invalid in ([1.,1.,2.],[0.,1.,2.],[1.,2.],[1.,2.,float('nan')]):
            with self.assertRaises(ValueError):
                correct_absolute_gain(x,names,invalid,B,trusted_reference=True)
        for key in ('vfvd','ice2_prev','vce7_prev3','io14_prev2','udc_prev2'):
            changed=list(names)
            changed[changed.index(key)]='unknown'
            with self.assertRaises(ValueError):
                estimate(x,changed)

    def test_nonidentifiability_without_anchor(self):
        # Scaling all measured voltage and drop fields mimics an inverse
        # current gain. A separate reference is mathematically necessary.
        x,names=signal();z=x.copy()
        v=[j for j,k in enumerate(names) if k.startswith(('udc','vce','vfvd'))]
        z[:,v]*=.995
        _,m=estimate(z,names)
        self.assertTrue(m['applied'])
        self.assertAlmostEqual(m['common'],.995,places=12)

if __name__=='__main__':unittest.main()
