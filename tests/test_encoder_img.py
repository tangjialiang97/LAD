import unittest
from types import SimpleNamespace

import torch

from models.encoder_img import Model
from models.MTS_31 import Model as Student
from models.MTS_31F import Model as Teacher


class TestImageEncoder(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(42)
        self.config = SimpleNamespace(
            enc_in=3, seq_len=48, pred_len=24, task_name="long_term_forecast",
            d_model=8, d_ff=16, n_heads=2, e_layers=2, factor=2, dropout=0.2,
        )
        self.model = Model(self.config)

    def test_encoder_is_optimized_from_first_batch(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        encoder = self.model.encoder
        self.assertTrue(all(id(p) in optimized for p in encoder.parameters()))

        router = encoder.encode_blocks[0].encode_layers[0].router
        before = router.detach().clone()
        self.model(torch.randn(2, 48, 3)).square().mean().backward()
        self.assertIsNotNone(router.grad)
        self.assertTrue(torch.isfinite(router.grad).all())
        self.assertGreater(router.grad[:4].abs().sum().item(), 0)
        self.assertEqual(torch.count_nonzero(router.grad[4:]).item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, router))

    @torch.no_grad()
    def test_eval_reuses_parameters_for_different_lengths(self):
        model = self.model.eval()
        self.assertFalse(model.encoder.training)
        params = [id(p) for p in model.encoder.parameters()]
        x = torch.randn(2, 48, 3)
        expected = model(x)
        for length, patches in ((48, 4), (72, 6), (53, 5)):
            with self.subTest(length=length):
                y, features = model(torch.randn(2, length, 3), return_intermediates=True)
                self.assertEqual(y.shape, (2, 24, 3))
                self.assertEqual(features["encoder_features"][1].shape[2], patches)
                self.assertEqual([id(p) for p in model.encoder.parameters()], params)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_checkpoint_and_parent_conversions(self):
        model = self.model.double().eval()
        self.assertTrue(all(p.dtype == torch.float64 for p in model.encoder.parameters()))
        state = model.state_dict()
        self.assertTrue(any(name.startswith("encoder.") for name in state))
        restored = Model(self.config).double().eval()
        restored.load_state_dict(state, strict=True)
        x = torch.randn(2, 72, 3, dtype=torch.float64)
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
        restored.to("meta")
        self.assertTrue(all(p.device.type == "meta" for p in restored.encoder.parameters()))

    @torch.no_grad()
    def test_teacher_and_student_eval_keep_both_auxiliary_branches(self):
        target = SimpleNamespace(**vars(self.config), is_training=1,
                                 modality_dropout_rate=1.0, tors="student", c_out=3)
        image = SimpleNamespace(**vars(self.config))
        image.enc_in = image.c_out = 4
        image.H = image.W = 8
        image.r_h = image.r_w = 2
        weather = SimpleNamespace(**vars(self.config), c_out=3)
        inputs = (torch.randn(2, 48, 3), torch.randn(2, 48, 8, 8),
                  torch.randn(2, 24, 8, 8), torch.randn(2, 48, 3), torch.randn(2, 24, 3))
        for network in (Student, Teacher):
            with self.subTest(network=network.__module__):
                model = network(target, image, weather).eval()
                for branch in (model.branch_img, model.branch_weather):
                    self.assertFalse(branch.encoder.training)
                first = model(*inputs)
                if network is Student:
                    self.assertEqual((first[3].item(), first[4].item()), (1.0, 1.0))
                self.assertEqual(first[0].shape, (2, 24, 3))
                torch.testing.assert_close(first[0], model(*inputs)[0], rtol=0, atol=0)

    def test_invalid_sequence_length(self):
        for length in (0, self.model.max_seg_num * self.model.seg_len + 1):
            with self.assertRaisesRegex(ValueError, "seq_len"):
                self.model(torch.randn(1, length, 3))
        with self.assertRaisesRegex(ValueError, "seq_len"):
            self.model(torch.randn(1, 48, 3), seq_len=72)


if __name__ == "__main__":
    unittest.main()
