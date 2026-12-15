import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from utils.kd import inter_causal_kd


class TestCPCD(unittest.TestCase):
    def _check_objective(self, variables, as_vectors):
        rng = torch.Generator().manual_seed(17)
        student, matched, perturbed = [
            torch.randn(3, 5, variables, dtype=torch.float64, generator=rng)
            for _ in range(3)
        ]
        student.requires_grad_()
        temperature = 0.2
        loss = inter_causal_kd(temperature=temperature)(student, matched, perturbed)
        grad, = torch.autograd.grad(loss, student)

        # Directly evaluate the log-ratio with matched positives on the diagonal.
        anchors = as_vectors(student)
        candidates = torch.cat([as_vectors(matched), as_vectors(perturbed)])
        scores = F.cosine_similarity(anchors[:, None], candidates[None, :], dim=-1)
        logits = scores / temperature
        expected = (logits.logsumexp(dim=1) - logits.diagonal()).mean()
        expected_grad, = torch.autograd.grad(expected, student)

        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(grad, expected_grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 1e-8)

    def test_univariate_uses_one_vector_per_forecast(self):
        self._check_objective(1, lambda x: x.squeeze(-1))

    def test_multivariate_keeps_one_vector_per_step(self):
        self._check_objective(42, lambda x: x.flatten(0, 1))

    def test_student_step_uses_frozen_teacher_and_swaps_only_future(self):
        from exp.exp_long_term_forecasting_student import Exp_Long_Term_Forecast
        from models.MTS_31F import Model as Teacher

        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(17)
        args = SimpleNamespace(
            model='MTS_31', task_name='long_term_forecast', seq_len=24, pred_len=12,
            enc_in=1, c_out=1, d_model=8, d_ff=16, e_layers=1, factor=2, n_heads=2,
            dropout=0.1, is_training=1, tors='student', modality_dropout_rate=0.,
            temperature=0.1, kd_loss_weight=0.1, orth_loss_weight=1., loss_type='MSE',
            use_gpu=False, use_multi_gpu=False, use_amp=False, data='Folsom', features='S',
            train_epochs=1, patience=1, learning_rate=0.001, weight_decay=0.05, lradj='type1',
        )
        image = SimpleNamespace(**vars(args))
        image.H = image.W = 8
        image.r_h = image.r_w = 2
        image.enc_in = image.c_out = 4
        x, y, ih, future, wh, weather = [torch.randn(2, *shape) for shape in
            [(24, 1), (12, 1), (24, 8, 8), (12, 8, 8), (24, 1), (12, 1)]]
        batch = (x, y, None, None, ih, future, wh, weather)
        with tempfile.TemporaryDirectory() as tmp:
            args.checkpoints = tmp
            args.teacher_checkpoint = Path(tmp) / 'teacher.pth'
            torch.save(Teacher(args, image, args).state_dict(), args.teacher_checkpoint)
            exp = Exp_Long_Term_Forecast(args, image, args)
            teacher = exp._load_teacher()
            self.assertFalse(teacher.training)
            self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
            calls = []
            def record_cpcd(_, inputs, loss):
                inputs[0].retain_grad()
                calls.append(inputs)

            exp.cpcd.register_forward_hook(record_cpcd)
            with patch.object(exp, '_get_data', return_value=(None, [batch])), \
                    patch.object(exp, '_load_teacher', return_value=teacher):
                exp.train('student')
            self.assertEqual(len(calls), 1)
            anchor, positive, negative = calls[0]
            self.assertGreater(anchor.grad.abs().max().item(), 0.)
            torch.testing.assert_close(positive, teacher(x, ih, future, wh, weather)[-1])
            torch.testing.assert_close(negative, teacher(x, ih, future.flip(0), wh, weather.flip(0))[-1])


if __name__ == "__main__":
    unittest.main()
