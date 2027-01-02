"""Actual dependency-free host witness for hc_gate_oracle."""
import math
import random
import unittest
from hc_gate_oracle import mix, combine


class HcTest(unittest.TestCase):
    def test_grouped_rms_and_folded_gamma(self):
        # eps=1; each stream RMS differs; zero gates mean sigmoid=.5.
        x=((3.,4.),(0.,0.),(6.,8.),(-1.,2.))
        g=((1.,2.),(3.,4.),(1.,-1.),(2.,1.))
        d=((0.,)*8,)
        up=((0.,),)*8
        mixed, logits=mix(x,g,up,down=d,eps=1.)
        norm=[tuple(a*b/math.sqrt(sum(t*t for t in s)/2+1) for a,b in zip(s,gs))
              for s,gs in zip(x,g)]
        for j,y in enumerate(mixed):
            self.assertAlmostEqual(y,sum(s[j] for s in norm)/8,places=14)
        self.assertIsNone(logits)
        # Negative witness: accidental single RMS across widened residual.
        global_d=math.sqrt(sum(t*t for s in x for t in s)/8+1)
        wrong=sum(x[i][0]*g[i][0] for i in range(4))/8/global_d
        self.assertGreater(abs(mixed[0]-wrong),0.01)

    def test_projection_and_injection(self):
        # Two streams, one coordinate, folded gamma => normalized exact
        # ±1/sqrt(2); down row and inject rows must use 1/hc.
        x=((1.,),(-1.,))
        g=((1.,),(1.,))
        d=((2.,0.),)
        i=((2.,0.),(0.,2.))
        up=((2.,),(-2.,))
        mixed, inj=mix(x,g,up,down=d,inject=i,eps=1.)
        a=1/math.sqrt(2)
        hidden=a/(1+math.exp(-a))
        expected=(a/(1+math.exp(-2*hidden))-a/(1+math.exp(2*hidden)))/2
        self.assertAlmostEqual(mixed[0],expected,places=14)
        self.assertAlmostEqual(inj[0],a,places=14)
        self.assertAlmostEqual(inj[1],-a,places=14)
        self.assertEqual((mixed,inj),mix(x,g,up,merged=d+i,eps=1.))
        out=combine(x,(3.,),inj)
        self.assertAlmostEqual(out[0][0],1+6/(1+math.exp(-a)),places=14)
        self.assertAlmostEqual(out[1][0],-1+6/(1+math.exp(a)),places=14)
        self.assertEqual(combine(x,(3.,),(0.,0.)),((4.,),(2.,)))

    def test_merged_split_matrix(self):
        rng=random.Random(901)
        for hc in (2,4):
            for h in (1,2,5):
                for rank in (1,2,3):
                    for _ in range(10):
                        def mat(r,c):
                            return tuple(tuple(rng.uniform(-2,2) for _ in range(c)) for _ in range(r))
                        x=mat(hc,h); g=mat(hc,h); d=mat(rank,hc*h)
                        i=mat(hc,hc*h); up=mat(hc*h,rank)
                        a=mix(x,g,up,down=d,inject=i)
                        b=mix(x,g,up,merged=d+i)
                        self.assertEqual(a,b)
                        update=mat(1,h)[0]
                        self.assertEqual(combine(x,update,a[1]),combine(x,update,b[1]))
                        self.assertEqual(a[0],mix(x,g,up,down=d)[0])

    def test_stream_identity_and_boundary(self):
        # Zero injection is identity residual ADD, not weighted average.
        x=((1.,2.),(3.,4.),(-1.,6.),(0.,10.))
        out=combine(x,(2.,-3.),(0.,)*4)
        self.assertEqual(out,((3.,-1.),(5.,1.),(1.,3.),(2.,7.)))
        # Mean-only transfer cannot reconstruct distinct streams.
        mean=tuple(sum(s[j] for s in out)/4 for j in range(2))
        self.assertNotEqual(out,(mean,)*4)
        self.assertEqual(combine(x,(0.,0.),(1.,-2.,3.,-4.)),x)

    def test_finite_extremes_and_shape_refusal(self):
        a=((1e308,0.),(-1e-308,0.))
        g=((1.,1.),)*2; d=((0.,)*4,); up=((0.,),)*4
        self.assertTrue(all(math.isfinite(x) for x in mix(a,g,up,down=d)[0]))
        self.assertEqual(combine(((1.,),(1.,)),(1.,),(1000.,-1000.)),((3.,),(1.,)))
        x=((1.,),(2.,)); g=((1.,),(1.,)); d=((1.,2.),); up=((1.,),(1.,))
        invalid=[lambda:mix(x,g,up,down=d,eps=0),
                 lambda:mix(x,g,up,down=d,merged=d+((0.,0.),)*2),
                 lambda:mix(x,g,up,merged=d),
                 lambda:mix(x,g,up,down=((1.,),)),
                 lambda:mix(x,g,((1.,),),down=d),
                 lambda:mix(x,((math.nan,),)*2,up,down=d),
                 lambda:combine(x,(1.,),None),
                 lambda:combine(x,(1.,2.),(0.,0.))]
        for fn in invalid:
            self.assertRaises(ValueError,fn)


if __name__ == "__main__":
    unittest.main(verbosity=2)
