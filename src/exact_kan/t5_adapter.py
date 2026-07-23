"""Optional adapter for the public ``google/t5-efficient-tiny`` checkpoint.

The Hugging Face dependencies are imported lazily so the core ``exact_kan``
package and its tests do not require network/model tooling.  The model card
declares the checkpoint as Apache-2.0 licensed; model weights are downloaded
to the Hugging Face cache and are not redistributed by this package.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import torch
from torch import Tensor, nn

from .conversion import mlp_to_kan
from .layers import PiecewiseLinearKAN


MODEL_ID = "google/t5-efficient-tiny"
PINNED_REVISION = "3441d7e8bf3f89841f366d39452b95200416e4a9"
MODEL_LICENSE = "apache-2.0"

_FULL_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")


@dataclass(frozen=True)
class T5Checkpoint:
    """A model/tokenizer pair loaded from one immutable Hub revision."""

    model: nn.Module
    tokenizer: Any
    repo_id: str
    requested_revision: str
    resolved_revision: str


@dataclass(frozen=True)
class DenseReluDenseExtraction:
    """The selected T5 feed-forward submodule and its exact KAN form."""

    source_module: nn.Module
    mlp: nn.Sequential
    kan: PiecewiseLinearKAN
    stack: str
    block_index: int


@dataclass(frozen=True)
class DenseActivationBatch:
    """Inputs and outputs observed at one ``DenseReluDense`` invocation."""

    texts: tuple[str, ...]
    input_ids: Tensor
    attention_mask: Tensor
    dense_inputs: Tensor
    dense_outputs: Tensor
    block_index: int

    def valid_token_inputs(self) -> Tensor:
        """Return ``DenseReluDense`` inputs for non-padding tokens."""

        return self.dense_inputs[self.attention_mask.to(dtype=torch.bool)]

    def valid_token_outputs(self) -> Tensor:
        """Return ``DenseReluDense`` outputs for non-padding tokens."""

        return self.dense_outputs[self.attention_mask.to(dtype=torch.bool)]


def resolve_immutable_revision(
    repo_id: str = MODEL_ID,
    revision: str = PINNED_REVISION,
    *,
    token: Optional[Union[str, bool]] = None,
    api: Optional[Any] = None,
) -> str:
    """Resolve a branch/tag to a full commit hash.

    A supplied full SHA is already immutable and is returned without a network
    request.  Mutable revisions are resolved through ``HfApi.model_info``.
    """

    if not isinstance(revision, str) or not revision:
        raise ValueError("revision must be a non-empty string")
    if _FULL_COMMIT_RE.fullmatch(revision):
        return revision.lower()

    if api is None:
        api = _load_hub_api_class()()
    info = api.model_info(repo_id, revision=revision, token=token)
    resolved = getattr(info, "sha", None)
    if not isinstance(resolved, str) or not _FULL_COMMIT_RE.fullmatch(
        resolved
    ):
        raise RuntimeError(
            "the Hub did not return a full immutable commit hash"
        )
    return resolved.lower()


def load_t5_efficient_tiny(
    *,
    repo_id: str = MODEL_ID,
    revision: str = PINNED_REVISION,
    token: Optional[Union[str, bool]] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    hub_api: Optional[Any] = None,
) -> T5Checkpoint:
    """Load the public T5 checkpoint and tokenizer at an immutable revision.

    The pinned repository contains ``pytorch_model.bin`` rather than
    ``safetensors``.  Loading is delegated to Transformers with remote model
    code explicitly disabled.
    """

    if local_files_only and not _FULL_COMMIT_RE.fullmatch(revision):
        raise ValueError(
            "offline loading requires a full immutable revision"
        )
    resolved = resolve_immutable_revision(
        repo_id, revision, token=token, api=hub_api
    )
    auto_model, auto_tokenizer = _load_transformer_classes()

    common_kwargs: dict[str, Any] = {
        "revision": resolved,
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
        "trust_remote_code": False,
    }
    if token is not None:
        common_kwargs["token"] = token

    tokenizer = auto_tokenizer.from_pretrained(
        repo_id, **common_kwargs
    )
    model_kwargs = dict(common_kwargs)
    if dtype is not None:
        # ``torch_dtype`` remains accepted across a wider range of
        # Transformers releases than the newer ``dtype`` spelling.
        model_kwargs["torch_dtype"] = dtype
    model = auto_model.from_pretrained(repo_id, **model_kwargs)
    if device is not None:
        model.to(device)
    model.eval()
    return T5Checkpoint(
        model=model,
        tokenizer=tokenizer,
        repo_id=repo_id,
        requested_revision=revision,
        resolved_revision=resolved,
    )


def locate_dense_relu_dense(
    model: nn.Module,
    *,
    stack: str = "encoder",
    block_index: int = 0,
) -> nn.Module:
    """Locate a ReLU T5 feed-forward submodule without importing internals."""

    if stack not in {"encoder", "decoder"}:
        raise ValueError("stack must be 'encoder' or 'decoder'")
    projection = getattr(
        getattr(model, "config", None), "feed_forward_proj", None
    )
    if projection != "relu":
        raise ValueError(
            "exact extraction requires config.feed_forward_proj == 'relu'"
        )

    stack_module = getattr(model, stack, None)
    blocks = getattr(stack_module, "block", None)
    if blocks is None:
        raise TypeError(f"model has no T5 {stack}.block collection")
    if not isinstance(block_index, int) or not 0 <= block_index < len(blocks):
        raise IndexError(
            f"{stack} block index {block_index!r} is out of range"
        )

    block = blocks[block_index]
    block_layers = getattr(block, "layer", None)
    if block_layers is None or len(block_layers) == 0:
        raise TypeError("selected T5 block has no feed-forward layer")
    dense = getattr(block_layers[-1], "DenseReluDense", None)
    if not isinstance(dense, nn.Module):
        raise TypeError(
            "selected T5 feed-forward layer has no DenseReluDense module"
        )
    return dense


def extract_dense_relu_dense(
    model: nn.Module,
    *,
    stack: str = "encoder",
    block_index: int = 0,
) -> DenseReluDenseExtraction:
    """Extract ``wi -> ReLU -> wo`` and convert it exactly with ``mlp_to_kan``.

    T5 dropout is the identity only in evaluation mode.  Layer normalization,
    the residual connection, and the outer block dropout are deliberately not
    part of this extraction.
    """

    dense = locate_dense_relu_dense(
        model, stack=stack, block_index=block_index
    )
    if dense.training:
        raise ValueError(
            "DenseReluDense must be in evaluation mode so dropout is disabled"
        )

    wi = getattr(dense, "wi", None)
    wo = getattr(dense, "wo", None)
    if type(wi) is not nn.Linear or type(wo) is not nn.Linear:
        raise TypeError(
            "expected DenseReluDense.wi and .wo to be exact nn.Linear modules"
        )
    if wi.out_features != wo.in_features:
        raise ValueError("DenseReluDense wi/wo dimensions are incompatible")

    mlp = nn.Sequential(
        _clone_linear(wi),
        nn.ReLU(),
        _clone_linear(wo),
    )
    mlp.eval()
    kan = mlp_to_kan(mlp)
    kan.eval()
    return DenseReluDenseExtraction(
        source_module=dense,
        mlp=mlp,
        kan=kan,
        stack=stack,
        block_index=block_index,
    )


def capture_encoder_dense_activations(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    block_index: int = 0,
    max_length: Optional[int] = 128,
) -> DenseActivationBatch:
    """Run text through the encoder and capture one feed-forward invocation."""

    if isinstance(texts, str):
        raise TypeError("texts must be a sequence of strings, not one string")
    materialized_texts = tuple(texts)
    if not materialized_texts:
        raise ValueError("texts must not be empty")
    if not all(isinstance(text, str) for text in materialized_texts):
        raise TypeError("every text must be a string")
    if model.training:
        raise ValueError("model must be in evaluation mode")

    dense = locate_dense_relu_dense(
        model, stack="encoder", block_index=block_index
    )
    tokenization_kwargs: dict[str, Any] = {
        "return_tensors": "pt",
        "padding": True,
        "truncation": True,
    }
    if max_length is not None:
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        tokenization_kwargs["max_length"] = max_length
    encoded = tokenizer(
        list(materialized_texts), **tokenization_kwargs
    )
    try:
        input_ids = encoded["input_ids"]
    except (KeyError, TypeError) as error:
        raise TypeError("tokenizer did not return tensor input_ids") from error
    if not isinstance(input_ids, Tensor):
        raise TypeError("tokenizer input_ids must be a Tensor")

    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if not isinstance(attention_mask, Tensor):
        raise TypeError("tokenizer attention_mask must be a Tensor")
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask and input_ids shapes differ")

    device = _model_input_device(model)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    captures: list[tuple[Tensor, Tensor]] = []

    def capture_hook(
        _module: nn.Module, args: tuple[Any, ...], output: Any
    ) -> None:
        if not args or not isinstance(args[0], Tensor):
            raise RuntimeError("DenseReluDense input was not a Tensor")
        if not isinstance(output, Tensor):
            raise RuntimeError("DenseReluDense output was not a Tensor")
        captures.append(
            (args[0].detach().clone(), output.detach().clone())
        )

    handle = dense.register_forward_hook(capture_hook)
    try:
        encoder = getattr(model, "encoder", None)
        if not isinstance(encoder, nn.Module):
            raise TypeError("model has no encoder module")
        with torch.inference_mode():
            encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
    finally:
        handle.remove()

    if len(captures) != 1:
        raise RuntimeError(
            "expected exactly one DenseReluDense invocation, "
            f"captured {len(captures)}"
        )
    # Cloning outside ``inference_mode`` turns the hook snapshots back into
    # ordinary tensors that callers can subsequently use with autograd.
    dense_inputs = captures[0][0].clone()
    dense_outputs = captures[0][1].clone()
    if dense_inputs.shape[:-1] != input_ids.shape:
        raise RuntimeError(
            "captured activations do not align with token positions"
        )
    return DenseActivationBatch(
        texts=materialized_texts,
        input_ids=input_ids.detach().clone(),
        attention_mask=attention_mask.detach().clone(),
        dense_inputs=dense_inputs,
        dense_outputs=dense_outputs,
        block_index=block_index,
    )


def _clone_linear(source: nn.Linear) -> nn.Linear:
    cloned = nn.Linear(
        source.in_features,
        source.out_features,
        bias=source.bias is not None,
        device=source.weight.device,
        dtype=source.weight.dtype,
    )
    with torch.no_grad():
        cloned.weight.copy_(source.weight)
        if source.bias is not None and cloned.bias is not None:
            cloned.bias.copy_(source.bias)
    cloned.weight.requires_grad_(source.weight.requires_grad)
    if source.bias is not None and cloned.bias is not None:
        cloned.bias.requires_grad_(source.bias.requires_grad)
    return cloned


def _model_input_device(model: nn.Module) -> torch.device:
    get_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_embeddings):
        embeddings = get_embeddings()
        weight = getattr(embeddings, "weight", None)
        if isinstance(weight, Tensor):
            return weight.device
    try:
        return next(model.parameters()).device
    except StopIteration as error:
        raise ValueError("model has no parameters") from error


def _load_hub_api_class() -> Any:
    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise ImportError(
            "resolving mutable Hub revisions requires huggingface_hub"
        ) from error
    return HfApi


def _load_transformer_classes() -> tuple[Any, Any]:
    try:
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )
    except ImportError as error:
        raise ImportError(
            "loading google/t5-efficient-tiny requires transformers "
            "(and its tokenizer dependencies)"
        ) from error
    return AutoModelForSeq2SeqLM, AutoTokenizer


__all__ = [
    "MODEL_ID",
    "MODEL_LICENSE",
    "PINNED_REVISION",
    "DenseActivationBatch",
    "DenseReluDenseExtraction",
    "T5Checkpoint",
    "capture_encoder_dense_activations",
    "extract_dense_relu_dense",
    "load_t5_efficient_tiny",
    "locate_dense_relu_dense",
    "resolve_immutable_revision",
]
