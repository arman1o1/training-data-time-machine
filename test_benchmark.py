import json
import unittest

import torch

from benchmark import (
    CASES, DOCUMENTS, PRETRAIN_EXAMPLES, ROOT, corpus_digest, corpus_manifest, family_members,
    report, summarize, training_rows, validate_corpus,
)
from model import Tokenizer, example_gradients, fit_adapter, make_base, predict


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tokenizer = Tokenizer(
            [*PRETRAIN_EXAMPLES, *training_rows(), *training_rows(doc.id for doc in DOCUMENTS)]
        )

    def test_removals_keep_matching_row_positions_and_token_lengths(self):
        validate_corpus(self.tokenizer)
        for excluded in [*family_members().values(), *([doc.id] for doc in DOCUMENTS)]:
            expected = [
                replacement if doc.id in excluded else original
                for doc in DOCUMENTS
                for original, replacement in zip(doc.examples, doc.replacements, strict=True)
            ]
            self.assertEqual(training_rows(excluded), expected)

    def test_matched_adapter_initialization_and_frozen_backbone(self):
        base = make_base(self.tokenizer, PRETRAIN_EXAMPLES, seed=1, steps=1)
        rows = training_rows()[:8]
        first, snapshots = fit_adapter(base, self.tokenizer, rows, seed=3, steps=2, checkpoints=[0, 1])
        other, other_snapshots = fit_adapter(base, self.tokenizer, rows, seed=3, steps=2, checkpoints=[0])
        for left, right in [(first, other), (snapshots[0], other_snapshots[0])]:
            for name, value in left.state_dict().items():
                torch.testing.assert_close(value, right.state_dict()[name], rtol=0, atol=0)
        for name, value in base.state_dict().items():
            torch.testing.assert_close(value, first.state_dict()[name], rtol=0, atol=0)
        expected_width = sum(param.numel() for param in first.parameters() if param.requires_grad)
        grams = example_gradients(first, self.tokenizer, rows[:2])
        self.assertEqual(grams.shape, (2, expected_width))
        self.assertTrue(torch.isfinite(grams).all().item())
        self.assertTrue(grams.abs().sum().item() > 0)

    def test_predictions_encode_pairwise_log_odds(self):
        base = make_base(self.tokenizer, PRETRAIN_EXAMPLES, seed=1, steps=1)
        probe = CASES[0].primary
        result = predict(base, self.tokenizer, probe.prompt, probe.original, probe.alternative)
        expected = torch.tensor(result["margin"]).sigmoid().item()
        self.assertAlmostEqual(result["original_probability"], expected, places=6)
        self.assertAlmostEqual(result["original_probability"] + result["alternative_probability"], 1.0, places=6)

    def test_bundled_replay_matches_corpus_and_report(self):
        results = ROOT / "results"
        data = json.loads((results / "run.json").read_text(encoding="utf-8"))
        manifest = corpus_manifest()
        self.assertEqual({key: data[key] for key in manifest}, json.loads(json.dumps(manifest)))
        self.assertEqual(data["benchmark"]["corpus_sha256"], corpus_digest(manifest))
        seeds = data["benchmark"]["seeds"]
        self.assertEqual(data["summary"], summarize(data["runs"], data["attribution"], seeds))
        self.assertEqual((results / "report.md").read_text(encoding="utf-8"), report(data))

        replay = (results / "data.js").read_text(encoding="utf-8").strip()
        assignment = "window.TIME_MACHINE_DATA = "
        self.assertTrue(replay.startswith(assignment) and replay.endswith(";"))
        self.assertEqual(json.loads(replay[len(assignment):-1]), data)


if __name__ == "__main__":
    unittest.main()
