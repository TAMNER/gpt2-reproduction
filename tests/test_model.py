import unittest

import torch

from model import GPT, GPTConfig


class ModelContractTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = GPT(GPTConfig(block_size=16, vocab_size=32, n_layer=2, n_head=2, n_embd=16))
        self.model.eval()

    def test_forward_returns_one_next_token_score_for_each_input_position(self):
        tokens = torch.tensor([[1, 4, 2, 8]])

        logits = self.model(tokens)

        self.assertEqual(tuple(logits.shape), (1, 4, 32))

    def test_changing_a_future_token_does_not_change_earlier_scores(self):
        first = torch.tensor([[1, 4, 2, 8]])
        changed_future = torch.tensor([[1, 4, 2, 19]])

        first_logits = self.model(first)
        changed_logits = self.model(changed_future)

        torch.testing.assert_close(first_logits[:, :3], changed_logits[:, :3], rtol=0, atol=0)

    def test_targets_return_a_finite_scalar_loss(self):
        tokens = torch.tensor([[1, 4, 2, 8]])
        targets = torch.tensor([[4, 2, 8, 3]])

        logits, loss = self.model(tokens, targets)

        self.assertEqual(tuple(logits.shape), (1, 4, 32))
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()
