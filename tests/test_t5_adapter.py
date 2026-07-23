from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

import exact_kan.t5_adapter as adapter


class _DenseReluDense(nn.Module):
    def __init__(self, model_width: int = 4, hidden_width: int = 7) -> None:
        super().__init__()
        self.wi = nn.Linear(model_width, hidden_width, bias=False)
        self.dropout = nn.Dropout(0.4)
        self.wo = nn.Linear(hidden_width, model_width, bias=False)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.wo(self.dropout(F.relu(self.wi(inputs))))


class _FakeBlock(nn.Module):
    def __init__(self, dense: _DenseReluDense) -> None:
        super().__init__()
        ff_layer = nn.Module()
        ff_layer.DenseReluDense = dense
        self.layer = nn.ModuleList([nn.Identity(), ff_layer])


class _FakeEncoder(nn.Module):
    def __init__(self, dense: _DenseReluDense) -> None:
        super().__init__()
        self.block = nn.ModuleList([_FakeBlock(dense)])

    def forward(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        return_dict: bool,
    ) -> Any:
        del attention_mask, return_dict
        inputs = F.one_hot(input_ids, num_classes=4).to(
            dtype=self.block[0].layer[-1].DenseReluDense.wi.weight.dtype
        )
        outputs = self.block[0].layer[-1].DenseReluDense(inputs)
        return SimpleNamespace(last_hidden_state=outputs)


class _FakeT5(nn.Module):
    def __init__(self, projection: str = "relu") -> None:
        super().__init__()
        self.config = SimpleNamespace(feed_forward_proj=projection)
        self.shared = nn.Embedding(16, 4)
        self.encoder = _FakeEncoder(_DenseReluDense())
        self.decoder = _FakeEncoder(_DenseReluDense())

    def get_input_embeddings(self) -> nn.Embedding:
        return self.shared


class _FakeTokenizer:
    def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, Tensor]:
        assert kwargs["return_tensors"] == "pt"
        assert kwargs["padding"] is True
        lengths = [min(len(text.split()) + 1, kwargs["max_length"]) for text in texts]
        width = max(lengths)
        input_ids = torch.zeros(len(texts), width, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for row, length in enumerate(lengths):
            input_ids[row, :length] = torch.arange(length) % 4
            attention_mask[row, :length] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


def test_pinned_revision_needs_no_hub_client() -> None:
    assert (
        adapter.resolve_immutable_revision(
            revision=adapter.PINNED_REVISION.upper()
        )
        == adapter.PINNED_REVISION
    )


def test_mutable_revision_is_resolved_through_model_info() -> None:
    calls: list[tuple[str, str, str]] = []

    class FakeApi:
        def model_info(
            self, repo_id: str, *, revision: str, token: str
        ) -> Any:
            calls.append((repo_id, revision, token))
            return SimpleNamespace(sha=adapter.PINNED_REVISION)

    resolved = adapter.resolve_immutable_revision(
        revision="main", token="public-token", api=FakeApi()
    )

    assert resolved == adapter.PINNED_REVISION
    assert calls == [
        (adapter.MODEL_ID, "main", "public-token")
    ]


def test_extract_relu_block_matches_source_and_kan() -> None:
    torch.manual_seed(7)
    model = _FakeT5().double().eval()
    extraction = adapter.extract_dense_relu_dense(
        model, block_index=0
    )
    inputs = torch.randn(3, 5, 4, dtype=torch.float64)

    source_outputs = extraction.source_module(inputs)
    torch.testing.assert_close(extraction.mlp(inputs), source_outputs)
    torch.testing.assert_close(extraction.kan(inputs), source_outputs)
    assert extraction.mlp[0].weight.data_ptr() != (
        extraction.source_module.wi.weight.data_ptr()
    )
    assert extraction.kan.widths == (4, 7, 4)


def test_extract_rejects_training_dropout_and_non_relu_projection() -> None:
    with pytest.raises(ValueError, match="evaluation mode"):
        adapter.extract_dense_relu_dense(_FakeT5())
    with pytest.raises(ValueError, match="feed_forward_proj"):
        adapter.extract_dense_relu_dense(
            _FakeT5(projection="gated-gelu").eval()
        )


def test_capture_encoder_activations_and_padding_mask() -> None:
    torch.manual_seed(11)
    model = _FakeT5().double().eval()
    tokenizer = _FakeTokenizer()

    captured = adapter.capture_encoder_dense_activations(
        model,
        tokenizer,
        ["one two three", "short"],
        max_length=8,
    )
    extraction = adapter.extract_dense_relu_dense(model)

    assert captured.dense_inputs.shape == (2, 4, 4)
    assert captured.valid_token_inputs().shape == (6, 4)
    torch.testing.assert_close(
        captured.dense_outputs,
        extraction.source_module(captured.dense_inputs),
    )
    torch.testing.assert_close(
        captured.dense_outputs,
        extraction.kan(captured.dense_inputs),
    )


def test_load_uses_resolved_sha_and_disables_remote_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, dict[str, Any]]] = []

    class FakeTokenizerLoader:
        @classmethod
        def from_pretrained(
            cls, repo_id: str, **kwargs: Any
        ) -> _FakeTokenizer:
            calls.append(("tokenizer", repo_id, kwargs))
            return _FakeTokenizer()

    class FakeModelLoader:
        @classmethod
        def from_pretrained(
            cls, repo_id: str, **kwargs: Any
        ) -> _FakeT5:
            calls.append(("model", repo_id, kwargs))
            return _FakeT5()

    monkeypatch.setattr(
        adapter,
        "_load_transformer_classes",
        lambda: (FakeModelLoader, FakeTokenizerLoader),
    )
    checkpoint = adapter.load_t5_efficient_tiny(
        revision=adapter.PINNED_REVISION,
        local_files_only=True,
        dtype=torch.float64,
    )

    assert checkpoint.resolved_revision == adapter.PINNED_REVISION
    assert checkpoint.model.training is False
    assert len(calls) == 2
    for _, repo_id, kwargs in calls:
        assert repo_id == adapter.MODEL_ID
        assert kwargs["revision"] == adapter.PINNED_REVISION
        assert kwargs["trust_remote_code"] is False
        assert kwargs["local_files_only"] is True
    assert "torch_dtype" not in calls[0][2]
    assert calls[1][2]["torch_dtype"] is torch.float64
