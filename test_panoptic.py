import unittest
import numpy as np
import panoptic as P

class PanopticTests(unittest.TestCase):
    def test_filters_and_areas(self):
        ids=np.array([[1,1,2],[3,3,-1]])
        info=[dict(id=i,label_id=l,score=.9) for i,l in [(1,0),(2,0),(3,80)]]
        rows=P.summarize(ids,info,{0:'person',80:'road'})
        self.assertEqual([r['Piksel'] for r in rows],[2,1,2])
        self.assertAlmostEqual(sum(r['Yüzde'] for r in rows),500/6)
        self.assertEqual(P.selected_ids(rows,True,False),[1,2])
        self.assertEqual(P.selected_ids(rows,False,True),[3])
        self.assertEqual(P.selected_ids(rows,True,True,2),[2])
        rgb=np.zeros((2,3,3),np.uint8)
        out=P.picture(rgb,(ids,rows),1,False,True)
        self.assertTrue(np.array_equal(out.any(axis=2),ids==3))
        self.assertTrue(np.array_equal(P.picture(rgb,(ids,rows),0),rgb))
        self.assertTrue(np.array_equal(P.picture(rgb,(ids,rows),1,False,False),rgb))
    def test_empty(self):
        ids=np.full((2,2),-1)
        rgb=np.zeros((2,2,3),np.uint8)
        self.assertEqual(P.summarize(ids,[],{}),[])
        self.assertTrue(np.array_equal(P.picture(rgb,(ids,[])),rgb))
if __name__=='__main__': unittest.main()
