import unittest
import numpy as np
from src import features, joint, data


class TestPipeline(unittest.TestCase):
    def test_integrity(self):
        data.verify_inputs()

    def test_no_self_penalty(self):
        ids = np.array([[1, 3], [2, 3]])
        penalty = joint.competition(ids, np.zeros(ids.shape))
        np.testing.assert_allclose(penalty[:, 0], 0)
        np.testing.assert_allclose(penalty[:, 1], np.log(6))

    def test_reference_mask(self):
        time, attr = features.metadata_features(
            np.ones((1, 3, 5)), np.ones((1, 2, 5)), np.array([[-1, 0]]))
        self.assertFalse(time[0, 0].any() or attr[0, 0].any())
        self.assertTrue(time[0, 1].any())

    def test_pair_symmetry(self):
        a = np.arange(15).reshape(1, 3, 5)
        b = np.arange(10).reshape(1, 2, 5)
        np.testing.assert_allclose(joint.compare(a, b), joint.compare(b, a))

    def test_ties_preserve_order(self):
        ids = np.arange(39, -1, -1)[None, :]
        np.testing.assert_array_equal(data.select(ids, np.zeros_like(ids)), ids[:, :10])

    def test_disjoint_galleries(self):
        source = data.load("metadata")
        for arm in (0, 1):
            gallery = data.load(f"proxy{arm}")["ref_ids"]
            self.assertFalse(np.isin(gallery, source["val"][source["arm"] != arm]).any())


if __name__ == "__main__":
    unittest.main()
