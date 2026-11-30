from __future__ import annotations

import unittest

import torch

from Models.RiboUnmixLightningModule import replica_nb_scores


def _ordinary_nb2_nll(
    y: torch.Tensor,
    mu: torch.Tensor,
    log_alpha: torch.Tensor,
) -> torch.Tensor:
    r = torch.exp(-log_alpha)
    return (
        torch.lgamma(r)
        - torch.lgamma(y + r)
        + torch.lgamma(y + 1.0)
        - r * torch.log(r)
        - y * torch.log(mu)
        + (r + y) * torch.log(r + mu)
    )


class NBMeanGradientReweightingTests(unittest.TestCase):
    def test_beta_zero_reproduces_original_values_and_gradients(self) -> None:
        y = torch.tensor([[[0.0, 3.0, 7.0]]], dtype=torch.float32)
        mask = torch.tensor([[True, True, True]])
        rm = torch.tensor([[True]])

        log_mu_new = torch.tensor(
            [[-0.2, 0.4, 1.0]], dtype=torch.float32, requires_grad=True
        )
        log_alpha_new = torch.tensor(
            [[-1.5, -0.7, 0.2]], dtype=torch.float32, requires_grad=True
        )
        actual = replica_nb_scores(
            y, log_mu_new, log_alpha_new, mask, rm, nb_mean_gradient_beta=0.0
        ).sum()
        actual.backward()

        log_mu_reference = log_mu_new.detach().clone().requires_grad_(True)
        log_alpha_reference = log_alpha_new.detach().clone().requires_grad_(True)
        expected = _ordinary_nb2_nll(
            y[:, 0],
            log_mu_reference.exp(),
            log_alpha_reference,
        ).mean()
        expected.backward()

        torch.testing.assert_close(actual.detach(), expected.detach())
        torch.testing.assert_close(log_mu_new.grad, log_mu_reference.grad)
        torch.testing.assert_close(log_alpha_new.grad, log_alpha_reference.grad)

    def test_weight_is_detached_but_alpha_still_has_gradient(self) -> None:
        log_mu = torch.tensor([[1.2, 2.0]], requires_grad=True)
        log_alpha = torch.tensor([[-0.5, 0.3]], requires_grad=True)
        loss = replica_nb_scores(
            torch.tensor([[[0.0, 25.0]]]),
            log_mu,
            log_alpha,
            torch.tensor([[True, True]]),
            torch.tensor([[True]]),
            nb_mean_gradient_beta=0.5,
            experiment_mode="mean_gradient_reweighted_nb",
        )
        loss.sum().backward()
        self.assertIsNotNone(log_alpha.grad)
        self.assertTrue(bool(torch.isfinite(log_alpha.grad).all()))
        self.assertGreater(float(log_alpha.grad.abs().sum()), 0.0)

    def test_higher_beta_increases_high_alpha_mu_mean_gradient(self) -> None:
        gradients = []
        for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
            log_mu = torch.tensor([[3.0]], requires_grad=True)
            loss = replica_nb_scores(
                torch.tensor([[[1.0]]]),
                log_mu,
                torch.tensor([[0.5]]),
                torch.tensor([[True]]),
                torch.tensor([[True]]),
                nb_mean_gradient_beta=beta,
                experiment_mode="mean_gradient_reweighted_nb",
            )
            loss.backward()
            gradients.append(float(log_mu.grad.abs().item()))

        self.assertTrue(
            all(right > left for left, right in zip(gradients, gradients[1:]))
        )

    def test_beta_one_cancels_log_mu_attenuation(self) -> None:
        log_mu = torch.tensor([[1.7]], dtype=torch.float32, requires_grad=True)
        y = torch.tensor([[[13.0]]], dtype=torch.float32)
        loss = replica_nb_scores(
            y,
            log_mu,
            torch.tensor([[0.4]], dtype=torch.float32),
            torch.tensor([[True]]),
            torch.tensor([[True]]),
            nb_mean_gradient_beta=1.0,
            experiment_mode="mean_gradient_reweighted_nb",
        )
        loss.backward()
        expected = float(log_mu.detach().exp().item() - 13.0)
        self.assertAlmostEqual(float(log_mu.grad.item()), expected, places=4)

    def test_mask_and_dnso_shape_only_reweighting(self) -> None:
        y = torch.tensor([[[2.0, 1_000.0, 5.0]]])
        log_shape = torch.tensor([[1.5, 1.0e6, 4.0]]).log().requires_grad_(True)
        log_amp = torch.tensor([[0.5]], requires_grad=True)
        log_mu = log_amp + log_shape
        log_alpha = torch.tensor([[-1.0, 1.0, -0.5]], requires_grad=True)
        mask = torch.tensor([[True, False, True]])
        rm = torch.tensor([[True]])
        out = replica_nb_scores(
            y,
            log_mu,
            log_alpha,
            mask,
            rm,
            log_shape=log_shape,
            nb_mean_gradient_beta=0.4,
            experiment_mode="domain_normalized_shape_only_nb",
        )
        out.sum().backward()
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(float(log_shape.grad[0, 1]), 0.0)
        self.assertTrue(bool(torch.isfinite(log_amp.grad).all()))
        self.assertTrue(bool(torch.isfinite(log_alpha.grad).all()))


if __name__ == "__main__":
    unittest.main()
