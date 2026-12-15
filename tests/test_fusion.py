import unittest

import torch

from models.MTS_31 import cal_similarity as student_similarity
from models.MTS_31F import cal_similarity as teacher_similarity


class TestFusion(unittest.TestCase):
    def test_truncated_cosine_per_variable(self):
        # First batch: positive, negative, zero. Second: lagged, tiny, aligned.
        x = torch.tensor([[[3, -2, 0], [4, 0, 0]],
                          [[0, 1e-4, 0], [1, 0, 2]]], dtype=torch.float64)
        y = torch.tensor([[[1, 2, 0], [0, 0, 0]],
                          [[1, 1e-4, 0], [0, 0, 3]]], dtype=torch.float64)
        expected = torch.tensor([[[3 / (5 + 1e-8), 0, 0]],
                                 [[0, 0.5, 6 / (6 + 1e-8)]]], dtype=torch.float64)

        for similarity in (student_similarity, teacher_similarity):
            with self.subTest(model=similarity.__module__):
                weights = similarity(x, y)
                self.assertEqual(weights.shape, (2, 1, 3))
                torch.testing.assert_close(weights, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
