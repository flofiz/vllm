# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 Parallel Box Decoding (PBD) + RSWA + MTP model definitions."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.rswa_attention import RSWAAttention
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MTP
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.sequence import IntermediateTensors

BOX_TOKEN_ID: int = 248049
PBD_SLOT_TOKEN_IDS: tuple[int, ...] = (248080, 248081, 248082, 248083, 248084)
PBD_SLOT_START: int = PBD_SLOT_TOKEN_IDS[0]
PBD_SLOT_END: int = PBD_SLOT_TOKEN_IDS[-1]
PBD_NUM_SLOTS: int = len(PBD_SLOT_TOKEN_IDS)


class ParallelBoxDecodingHead(nn.Module):
    """Parallel discrete coordinate head over 5 VLM slot hidden states."""

    def __init__(
        self,
        hidden_size: int,
        num_coord_bins: int = 1001,
        num_angle_bins: int = 181,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_coord_bins = num_coord_bins
        self.num_angle_bins = num_angle_bins
        self.norm = nn.LayerNorm(hidden_size)
        self.coord_heads = nn.ModuleList(
            [nn.Linear(hidden_size, num_coord_bins) for _ in range(4)]
        )
        self.angle_head = nn.Linear(hidden_size, num_angle_bins)

    def forward(
        self, slot_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_dtype = self.norm.weight.dtype
        h = self.norm(slot_hidden.to(dtype=target_dtype))
        coord_logits = torch.stack(
            [self.coord_heads[i](h[:, i, :]).float() for i in range(4)],
            dim=1,
        )
        angle_logits = self.angle_head(h[:, 4, :]).float()
        return coord_logits, angle_logits

    @torch.no_grad()
    def decode_boxes(
        self, slot_hidden: torch.Tensor, *, local_radius: int = 2
    ) -> torch.Tensor:
        """Decode (M, 5, H) slot states -> (M, 5) int32 [x1, y1, x2, y2, angle]."""
        if slot_hidden.ndim == 2:
            slot_hidden = slot_hidden.unsqueeze(0)
        if slot_hidden.shape[0] == 0:
            return torch.empty((0, 5), dtype=torch.int32, device=slot_hidden.device)
        if slot_hidden.shape[1] != PBD_NUM_SLOTS:
            raise ValueError(
                f"Expected {PBD_NUM_SLOTS} PBD slots, got shape {tuple(slot_hidden.shape)}"
            )

        coord_logits, angle_logits = self.forward(slot_hidden)
        probs = F.softmax(coord_logits, dim=-1)  # (M, 4, 1001)
        peak = probs.argmax(dim=-1)  # (M, 4)
        offs = torch.arange(
            -local_radius, local_radius + 1, device=probs.device, dtype=torch.long
        )
        win_idx = (peak.unsqueeze(-1) + offs.view(1, 1, -1)).clamp(
            0, self.num_coord_bins - 1
        )
        win_p = torch.gather(probs, -1, win_idx)
        win_p = win_p / win_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        coords = (win_p * win_idx.float()).sum(dim=-1)  # (M, 4)

        ang_probs = F.softmax(angle_logits, dim=-1)  # (M, 181)
        ang_peak = ang_probs.argmax(dim=-1)  # (M,)
        a_offs = torch.arange(-1, 2, device=probs.device, dtype=torch.long)
        a_idx = (ang_peak.unsqueeze(-1) + a_offs.view(1, -1)).clamp(
            0, self.num_angle_bins - 1
        )
        a_p = torch.gather(ang_probs, -1, a_idx)
        a_p = a_p / a_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        angles = (a_p * (a_idx.float() - 90.0)).sum(dim=-1)  # (M,)

        # Match predict_boxes_1000 + format_five_ints clamping/rounding exactly.
        x1 = coords[:, 0].clamp(0.0, 999.0)
        y1 = coords[:, 1].clamp(0.0, 999.0)
        x2 = torch.maximum(x1 + 1.0, coords[:, 2]).clamp(max=1000.0)
        y2 = torch.maximum(y1 + 1.0, coords[:, 3]).clamp(max=1000.0)
        ang = angles.clamp(-90.0, 90.0)

        ix1 = torch.round(x1).to(torch.int32).clamp(0, 999)
        iy1 = torch.round(y1).to(torch.int32).clamp(0, 999)
        ix2 = torch.maximum(ix1 + 1, torch.round(x2).to(torch.int32)).clamp(max=1000)
        iy2 = torch.maximum(iy1 + 1, torch.round(y2).to(torch.int32)).clamp(max=1000)
        iang = torch.round(ang).to(torch.int32).clamp(-90, 90)
        return torch.stack([ix1, iy1, ix2, iy2, iang], dim=-1)


def promote_rswa_attention(
    model: nn.Module, vllm_config: VllmConfig, expected: int
) -> None:
    """Promote native Qwen3NextAttention layers to RSWAAttention when RSWA is active."""
    window = vllm_config.model_config.rswa_window
    if window is None:
        return
    if type(window) is not int or window < 1:
        raise RuntimeError(f"Invalid RSWA window: {window!r}")
    count = 0
    for module in model.modules():
        if not isinstance(module, Qwen3NextAttention):
            continue
        attention = module.attn
        if type(attention) is not Attention:
            raise RuntimeError(
                f"Expected stock Attention before RSWA promotion, got {type(attention).__name__}"
            )
        if attention.attn_backend.get_name() != "TRITON_ATTN":
            raise RuntimeError(
                f"RSWA + PBD requires TRITON_ATTN backend, got {attention.attn_backend.get_name()}"
            )
        if (
            vllm_config.compilation_config.static_forward_context.get(
                attention.layer_name
            )
            is not attention
        ):
            raise RuntimeError(
                f"Attention identity mismatch for registered layer {attention.layer_name}"
            )
        attention.__class__ = RSWAAttention
        attention._rswa_window = window
        count += 1
    if count != expected:
        raise RuntimeError(f"RSWA layer inventory mismatch: {count} != {expected}")


def _apply_pbd_embeds(
    inputs_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    box_embed_delta: torch.Tensor,
    pbd_slot_embeds: torch.Tensor,
    is_multimodal: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply box_embed_delta on <|box_start|> and substitute PBD slot embeddings."""
    valid = (
        ~is_multimodal.to(device=input_ids.device, dtype=torch.bool, non_blocking=True)
        if is_multimodal is not None
        else None
    )

    box_mask = input_ids == BOX_TOKEN_ID
    if valid is not None:
        box_mask = box_mask & valid
    inputs_embeds = torch.where(
        box_mask.unsqueeze(-1),
        inputs_embeds
        + box_embed_delta.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype),
        inputs_embeds,
    )

    slot_mask = (input_ids >= PBD_SLOT_START) & (input_ids <= PBD_SLOT_END)
    if valid is not None:
        slot_mask = slot_mask & valid
    slot_idx = (input_ids - PBD_SLOT_START).clamp(0, PBD_NUM_SLOTS - 1)
    slot_vecs = pbd_slot_embeds.to(
        device=inputs_embeds.device, dtype=inputs_embeds.dtype
    )[slot_idx]
    return torch.where(slot_mask.unsqueeze(-1), slot_vecs, inputs_embeds)


def _apply_box_logit_delta(
    logits: torch.Tensor | None,
    hidden_states: torch.Tensor,
    box_logit_delta: torch.Tensor,
) -> torch.Tensor | None:
    """Add learned box_logit_delta contribution to <|box_start|> logit column."""
    if logits is None:
        return None
    delta = (
        hidden_states.float()
        * box_logit_delta.to(device=hidden_states.device, dtype=torch.float32)
    ).sum(dim=-1)
    logits[..., BOX_TOKEN_ID] = logits[..., BOX_TOKEN_ID] + delta.to(dtype=logits.dtype)
    return logits


def _load_box_head_payload(
    model_path: str | Path, expected_hidden_size: int
) -> dict[str, Any]:
    model_dir = Path(model_path)
    state_path = model_dir / "box_head_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(
            f"PBD checkpoint requires box_head_state.pt in {model_dir}"
        )
    payload = torch.load(state_path, map_location="cpu", weights_only=True)
    head_type = payload.get("head_type")
    if head_type != "parallel_pbd":
        raise ValueError(f"Expected head_type='parallel_pbd', got {head_type!r}")
    payload_hs = int(payload.get("hidden_size", expected_hidden_size))
    if payload_hs != expected_hidden_size:
        raise ValueError(
            f"PBD hidden_size mismatch: checkpoint={payload_hs}, model={expected_hidden_size}"
        )
    for req_key in ("box_head", "pbd_slot_embeds", "box_embed_delta", "box_logit_delta"):
        if req_key not in payload or payload[req_key] is None:
            raise KeyError(f"box_head_state.pt missing required key {req_key!r}")
    return payload


def _copy_tensor_param(param: nn.Parameter, tensor: torch.Tensor, name: str) -> None:
    if tuple(param.shape) != tuple(tensor.shape):
        raise ValueError(
            f"Shape mismatch for {name}: expected {tuple(param.shape)}, got {tuple(tensor.shape)}"
        )
    with torch.no_grad():
        param.copy_(tensor.to(device=param.device, dtype=param.dtype))


class PBDQwen35ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Qwen3.5 VLM extended with Parallel Box Decoding (PBD) and optional RSWA."""

    pbd_enabled: bool = True
    box_token_id: int = BOX_TOKEN_ID
    pbd_slot_token_ids: tuple[int, ...] = PBD_SLOT_TOKEN_IDS
    pbd_num_slots: int = PBD_NUM_SLOTS

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.vllm_config = vllm_config
        # Native MTP proposer inspects target_model.config.image_token_index for
        # unknown VLM class names unless exposed explicitly.
        if (
            getattr(self.config, "image_token_index", None) is None
            and hasattr(self.config, "image_token_id")
        ):
            self.config.image_token_index = self.config.image_token_id

        text_cfg = vllm_config.model_config.hf_text_config
        if int(text_cfg.vocab_size) <= PBD_SLOT_END:
            raise ValueError(
                f"vocab_size={text_cfg.vocab_size} too small for PBD slot IDs up to {PBD_SLOT_END}"
            )

        promote_rswa_attention(
            self,
            vllm_config,
            text_cfg.layer_types.count("full_attention"),
        )

        hidden_size = int(text_cfg.hidden_size)
        self.pbd_head = ParallelBoxDecodingHead(hidden_size)
        self.pbd_slot_embeds = nn.Parameter(
            torch.zeros(PBD_NUM_SLOTS, hidden_size), requires_grad=False
        )
        self.box_embed_delta = nn.Parameter(
            torch.zeros(hidden_size), requires_grad=False
        )
        self.box_logit_delta = nn.Parameter(
            torch.zeros(hidden_size), requires_grad=False
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        return _apply_pbd_embeds(
            inputs_embeds,
            input_ids,
            self.box_embed_delta,
            self.pbd_slot_embeds,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if (
            inputs_embeds is None
            and intermediate_tensors is None
            and input_ids is not None
        ):
            inputs_embeds = self.embed_input_ids(input_ids)
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = super().compute_logits(hidden_states)
        return _apply_box_logit_delta(logits, hidden_states, self.box_logit_delta)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = super().compute_logits_local(hidden_states)
        lm_head = self.language_model.lm_head
        shard = lm_head.shard_indices
        if shard.org_vocab_start_index <= BOX_TOKEN_ID < shard.org_vocab_end_index:
            local_idx = BOX_TOKEN_ID - shard.org_vocab_start_index
            delta = (
                hidden_states.float()
                * self.box_logit_delta.to(
                    device=hidden_states.device, dtype=torch.float32
                )
            ).sum(dim=-1)
            logits[..., local_idx] = logits[..., local_idx] + delta.to(dtype=logits.dtype)
        return logits

    @torch.no_grad()
    def decode_pbd_boxes(self, slot_hidden: torch.Tensor) -> torch.Tensor:
        return self.pbd_head.decode_boxes(slot_hidden)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        hidden_size = int(self.vllm_config.model_config.hf_text_config.hidden_size)
        payload = _load_box_head_payload(
            self.vllm_config.model_config.model, hidden_size
        )

        head_sd = {
            k: v.to(
                device=self.pbd_head.norm.weight.device,
                dtype=self.pbd_head.norm.weight.dtype,
            )
            for k, v in payload["box_head"].items()
        }
        self.pbd_head.load_state_dict(head_sd, strict=True)
        for pname, _ in self.pbd_head.named_parameters():
            loaded.add(f"pbd_head.{pname}")

        _copy_tensor_param(
            self.pbd_slot_embeds, payload["pbd_slot_embeds"], "pbd_slot_embeds"
        )
        _copy_tensor_param(
            self.box_embed_delta, payload["box_embed_delta"], "box_embed_delta"
        )
        _copy_tensor_param(
            self.box_logit_delta, payload["box_logit_delta"], "box_logit_delta"
        )
        loaded.update({"pbd_slot_embeds", "box_embed_delta", "box_logit_delta"})
        return loaded


class PBDQwen35MTP(Qwen3_5MTP):
    """Qwen3.5 1-layer MTP draft model extended with PBD deltas/slots and RSWA."""

    pbd_enabled: bool = True
    box_token_id: int = BOX_TOKEN_ID
    pbd_slot_token_ids: tuple[int, ...] = PBD_SLOT_TOKEN_IDS
    pbd_num_slots: int = PBD_NUM_SLOTS

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        text_cfg = vllm_config.model_config.hf_text_config
        promote_rswa_attention(
            self,
            vllm_config,
            int(getattr(text_cfg, "mtp_num_hidden_layers", 1)),
        )
        hidden_size = int(text_cfg.hidden_size)
        self.pbd_slot_embeds = nn.Parameter(
            torch.zeros(PBD_NUM_SLOTS, hidden_size), requires_grad=False
        )
        self.box_embed_delta = nn.Parameter(
            torch.zeros(hidden_size), requires_grad=False
        )
        self.box_logit_delta = nn.Parameter(
            torch.zeros(hidden_size), requires_grad=False
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        return _apply_pbd_embeds(
            inputs_embeds,
            input_ids,
            self.box_embed_delta,
            self.pbd_slot_embeds,
            is_multimodal=is_multimodal,
        )

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if (
            inputs_embeds is None
            and intermediate_tensors is None
            and input_ids is not None
        ):
            inputs_embeds = self.embed_input_ids(input_ids)
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            hidden_states=hidden_states,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        logits = super().compute_logits(hidden_states, spec_step_idx=spec_step_idx)
        return _apply_box_logit_delta(logits, hidden_states, self.box_logit_delta)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        """TP-safe local argmax including box_logit_delta on the owning shard."""
        lm_head = self.lm_head
        lp = self.logits_processor
        if lp.scale <= 0.0 and lp.scale != 1.0:
            raise ValueError(
                "The local argmax reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )
        tp_size = lm_head.tp_size

        logits = lp._apply_head(lm_head, hidden_states, None)
        if lp.soft_cap is not None:
            logits = torch.tanh(logits / lp.soft_cap) * lp.soft_cap
        if lp.scale != 1.0:
            logits = logits * lp.scale

        shard = lm_head.shard_indices
        if shard.org_vocab_start_index <= BOX_TOKEN_ID < shard.org_vocab_end_index:
            local_idx = BOX_TOKEN_ID - shard.org_vocab_start_index
            delta = (
                hidden_states.float()
                * self.box_logit_delta.to(
                    device=hidden_states.device, dtype=torch.float32
                )
            ).sum(dim=-1)
            logits[..., local_idx] = logits[..., local_idx] + delta.to(
                dtype=logits.dtype
            )

        num_pad = shard.num_org_vocab_padding
        if num_pad > 0:
            logits[..., -num_pad:] = -float("inf")

        local_max_vals, local_max_indices = logits.max(dim=-1)
        global_indices = local_max_indices + shard.org_vocab_start_index
        if tp_size == 1:
            return global_indices

        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        gathered = gathered.view(hidden_states.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        return top_tokens.squeeze(-1).to(torch.int64)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        hidden_size = int(self.vllm_config.model_config.hf_text_config.hidden_size)
        payload = _load_box_head_payload(
            self.vllm_config.model_config.model, hidden_size
        )
        _copy_tensor_param(
            self.pbd_slot_embeds, payload["pbd_slot_embeds"], "pbd_slot_embeds"
        )
        _copy_tensor_param(
            self.box_embed_delta, payload["box_embed_delta"], "box_embed_delta"
        )
        _copy_tensor_param(
            self.box_logit_delta, payload["box_logit_delta"], "box_logit_delta"
        )
        loaded.update({"pbd_slot_embeds", "box_embed_delta", "box_logit_delta"})
        return loaded
