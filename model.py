"""A small causal language model with reproducible LoRA finetuning."""

from collections.abc import Iterable, Sequence
from copy import deepcopy
import math

import torch
from torch import nn
from torch.func import functional_call, grad, vmap
from torch.nn import functional as F


class Tokenizer:
    """Word tokenizer for the controlled cloze corpus."""

    pad_id = 0
    bos_id = 1
    unk_id = 2

    def __init__(self, texts: Iterable[str]) -> None:
        words = {word for text in texts for word in text.lower().split()}
        self.words = ("<pad>", "<bos>", "<unk>", *sorted(words - {"<pad>", "<bos>", "<unk>"}))
        self.ids = {word: index for index, word in enumerate(self.words)}

    def __len__(self) -> int:
        return len(self.words)

    def token_id(self, word: str) -> int:
        return self.ids.get(word.lower(), self.unk_id)

    def encode(self, text: str) -> list[int]:
        return [self.bos_id, *(self.token_id(word) for word in text.split())]

    def decode(self, ids: Iterable[int]) -> str:
        return " ".join(
            self.words[index] for index in map(int, ids) if index not in (self.pad_id, self.bos_id)
        )


class _LoRALinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.register_parameter("lora_a", None)
        self.register_parameter("lora_b", None)

    def add_adapter(self, rank: int) -> None:
        self.lora_a = nn.Parameter(self.weight.new_empty(rank, self.in_features))
        self.lora_b = nn.Parameter(self.weight.new_zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = super().forward(x)
        if self.lora_a is not None:
            # The adapter uses alpha equal to rank for unit scale.
            output = output + F.linear(F.linear(x, self.lora_a), self.lora_b)
        return output


class TinyLM(nn.Module):
    """One attention block evaluated at the final position of each causal prefix."""

    def __init__(self, vocab_size: int, width: int = 32, max_context: int = 64) -> None:
        super().__init__()
        self.max_context = max_context
        self.width = width
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=Tokenizer.pad_id)
        self.position = nn.Embedding(max_context, width)
        self.attention_norm = nn.LayerNorm(width)
        self.query = _LoRALinear(width, width)
        self.key = nn.Linear(width, width, bias=False)
        self.value = _LoRALinear(width, width)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.hidden_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.output_norm = nn.LayerNorm(width)
        self.lm_head = _LoRALinear(width, vocab_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(inputs.shape[1], device=inputs.device)
        if inputs.shape[1] > self.max_context:
            raise ValueError(f"Prompt exceeds {self.max_context - 1} words")
        valid = inputs.ne(Tokenizer.pad_id)
        prefix = self.embedding(inputs) + self.position(positions)

        # A one-block causal decoder needs only the final query row to predict
        # the next word. Its keys and values still include the full prefix.
        last = (valid.sum(dim=1) - 1).reshape(-1, 1, 1).expand(-1, 1, self.width)
        terminal = prefix.gather(1, last)
        context = self.attention_norm(prefix)
        queries = self.query(context.gather(1, last))
        keys = self.key(context)
        values = self.value(context)
        scores = (queries @ keys.transpose(1, 2)) / math.sqrt(self.width)
        weights = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(dim=-1)
        hidden = (terminal + self.attention_out(weights @ values)).squeeze(1)
        hidden = hidden + self.feed_forward(self.hidden_norm(hidden))
        return self.lm_head(self.output_norm(hidden))


def _batch(tokenizer: Tokenizer, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
    sequences = [tokenizer.encode(text) for text in texts]
    if not sequences or any(len(sequence) < 3 for sequence in sequences):
        raise ValueError("Provide cloze examples with at least one prompt word and a target word")
    if any(Tokenizer.unk_id in sequence for sequence in sequences):
        raise ValueError("Initialize the tokenizer with every word in the training corpus")
    width = max(map(len, sequences)) - 1
    inputs = [sequence[:-1] + [Tokenizer.pad_id] * (width + 1 - len(sequence)) for sequence in sequences]
    targets = [sequence[-1] for sequence in sequences]
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def _train(
    model: TinyLM,
    tokenizer: Tokenizer,
    texts: Sequence[str],
    *,
    steps: int,
    learning_rate: float,
    checkpoints: Iterable[int] = (),
) -> dict[int, TinyLM]:
    requested = set(checkpoints)
    if steps < 0 or any(step < 0 or step > steps for step in requested):
        raise ValueError("Checkpoints must be between step zero and the final step")
    snapshots = {}
    if 0 in requested:
        snapshots[0] = deepcopy(model)
    if steps == 0:
        return snapshots

    inputs, targets = _batch(tokenizer, texts)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs), targets)
        loss.backward()
        optimizer.step()
        if step in requested:
            snapshots[step] = deepcopy(model)
    optimizer.zero_grad(set_to_none=True)
    return snapshots


def make_base(
    tokenizer: Tokenizer,
    pretrain_texts: Sequence[str],
    *,
    seed: int,
    steps: int,
) -> TinyLM:
    """Pretrain next-word prediction on the generic cloze corpus."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = TinyLM(len(tokenizer)).eval()
    _train(model, tokenizer, pretrain_texts, steps=steps, learning_rate=0.012)
    model.requires_grad_(False)
    return model


def fit_adapter(
    base: TinyLM,
    tokenizer: Tokenizer,
    texts: Sequence[str],
    *,
    seed: int,
    steps: int,
    checkpoints: Iterable[int] = (),
    initial: TinyLM | None = None,
) -> tuple[TinyLM, dict[int, TinyLM]]:
    """Fit rank-four LoRA with full-batch steps in the supplied corpus order."""
    if initial is None:
        model = deepcopy(base).requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for layer in (model.query, model.value, model.lm_head):
                layer.add_adapter(rank=4)
    else:
        # Warm starts deliberately start a new optimizer.
        model = deepcopy(initial)
    snapshots = _train(model, tokenizer, texts, steps=steps, learning_rate=0.025, checkpoints=checkpoints)
    return model, snapshots


@torch.no_grad()
def predict(
    model: TinyLM,
    tokenizer: Tokenizer,
    prompt: str,
    original: str,
    alternative: str,
) -> dict[str, str | float]:
    """Return the original-vs-alternative log odds and pairwise probabilities."""
    candidates = [tokenizer.token_id(original), tokenizer.token_id(alternative)]
    if tokenizer.unk_id in candidates or candidates[0] == candidates[1]:
        raise ValueError("Pass two distinct answer words from the tokenizer vocabulary")
    inputs = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    scores = model(inputs)[0, candidates]
    probabilities = scores.softmax(dim=0).tolist()
    return {
        "answer": original if scores[0] >= scores[1] else alternative,
        "margin": (scores[0] - scores[1]).item(),
        "original_probability": probabilities[0],
        "alternative_probability": probabilities[1],
    }


def example_gradients(model: TinyLM, tokenizer: Tokenizer, texts: Sequence[str]) -> torch.Tensor:
    """Return one final-token cross-entropy gradient row per cloze example."""
    parameters = {name: value.detach() for name, value in model.named_parameters() if value.requires_grad}
    if not parameters:
        raise ValueError("Initialize a trainable adapter before calculating example gradients")
    if not texts:
        return torch.empty((0, sum(parameter.numel() for parameter in parameters.values())))
    inputs, targets = _batch(tokenizer, texts)

    def loss(adapters: dict[str, torch.Tensor], tokens: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = functional_call(model, adapters, (tokens.unsqueeze(0),))
        return F.cross_entropy(logits, target.unsqueeze(0))

    gradients = vmap(grad(loss), in_dims=(None, 0, 0))(parameters, inputs, targets)
    return torch.cat([gradients[name].flatten(start_dim=1) for name in parameters], dim=1).detach()
