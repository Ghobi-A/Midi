"""Neural-only validation. Skipped without PyTorch."""

import math

import pytest

torch = pytest.importorskip("torch")

from creative_audio_lab.benchmark import synthetic_splits  # noqa: E402
from creative_audio_lab.models.neural_events import EOS, PAD, NoteEventCodec  # noqa: E402
from creative_audio_lab.models.transformer_melody import (  # noqa: E402
    TransformerConfig,
    TransformerMelodyModel,
)
from creative_audio_lab.models.transformer_training import (  # noqa: E402
    MelodyWindowDataset,
    TrainingConfig,
    evaluate_transformer,
    train_transformer,
)

CODEC = NoteEventCodec()


def _config(context_length=16):
    return TransformerConfig(*CODEC.vocab_sizes, d_model=16, layers=2, heads=2, feedforward=32,
                             dropout=0.1, context_length=context_length)


def _encoded(pieces=(6, 2, 2), notes=40):
    splits, _ = synthetic_splits(pieces=pieces, notes=notes)
    return {name: [CODEC.encode_stream(piece) for piece in value]
            for name, value in splits.items()}


def test_no_position_can_see_a_later_note():
    """Gradients from output t must reach inputs 0..t only, through every layer."""
    model = TransformerMelodyModel(_config()).eval()
    embedded = []
    model.pitch_embedding.register_forward_hook(
        lambda module, args, output: embedded.append(output.requires_grad_()) or output)
    tokens = torch.randint(3, 20, (1, 12))
    for position in (0, 5, 11):
        embedded.clear()
        pitch, duration, velocity = model(tokens, tokens, tokens)
        total = pitch[0, position].sum() + duration[0, position].sum() + velocity[0, position].sum()
        gradient = torch.autograd.grad(total, embedded[0])[0][0].abs().sum(-1)
        assert torch.all(gradient[: position + 1] > 0)
        assert torch.all(gradient[position + 1 :] == 0)


@pytest.mark.parametrize("length", [2, 3, 16, 17, 18, 40, 63])
@pytest.mark.parametrize("context_length", [1, 2, 7, 16])
def test_scoring_windows_cover_every_target_once(length, context_length):
    sequence = _encoded(pieces=(1, 1, 1), notes=length - 2 or 1)["test"][0][:length]
    scored = []
    for inputs, targets in MelodyWindowDataset([sequence], context_length, scoring=True).samples:
        assert len(inputs) == len(targets) <= context_length
        scored += [target for target in targets if target.pitch != PAD]
    assert scored == sequence[1:]


def test_score_ignores_batching_and_never_counts_boundaries():
    model = TransformerMelodyModel(_config())
    pieces = _encoded()["test"] + [_encoded(notes=9)["test"][0]]  # mixed lengths force padding
    one = evaluate_transformer(model, pieces, batch_size=1)
    many = evaluate_transformer(model, pieces, batch_size=8)
    assert one["notes"] == many["notes"] == 40 + 40 + 9
    assert one["bits_per_note"] == pytest.approx(many["bits_per_note"], abs=1e-4)
    assert sum(event.pitch == EOS for piece in pieces for event in piece) == 3


def test_a_uniform_model_scores_the_log_of_the_vocabulary():
    model = TransformerMelodyModel(_config())
    for head in (model.pitch_head, model.duration_head, model.velocity_head):
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
    expected = sum(math.log2(size) for size in CODEC.vocab_sizes)
    assert evaluate_transformer(model, _encoded()["test"])["bits_per_note"] == pytest.approx(expected)


def test_training_repeats_exactly_and_leaves_global_state_alone():
    data = _encoded()
    training = TrainingConfig(epochs=2, batch_size=4, seed=11, device="cpu")
    before = torch.random.get_rng_state()
    first, history, _ = train_transformer(data["train"], data["val"], _config(), training)
    assert torch.equal(before, torch.random.get_rng_state())
    assert not torch.are_deterministic_algorithms_enabled()
    torch.rand(5)  # an unrelated draw must not change the next run
    second, again, _ = train_transformer(data["train"], data["val"], _config(), training)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    assert [row["validation_loss"] for row in history] == [row["validation_loss"] for row in again]


def test_returned_model_is_the_best_validation_epoch():
    data = _encoded()
    model, history, best = train_transformer(
        data["train"], data["val"], _config(),
        TrainingConfig(epochs=6, batch_size=4, learning_rate=0.05, patience=6, device="cpu"))
    scores = [row["validation_bits_per_note"] for row in history]
    assert best == scores.index(min(scores)) + 1
    assert evaluate_transformer(model, data["val"], batch_size=4)["bits_per_note"] == pytest.approx(
        min(scores), abs=1e-5)
