"""Runtime-lightweight ONNX inference & PyTorch StructDeBERTa training architecture."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BACKBONE = "microsoft/deberta-v3-xsmall"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "model" / "artifacts"


def ensure_hf_cache() -> Path:
    """Ensure HF_HOME points to a writable local directory BEFORE importing huggingface_hub/transformers."""
    env_hf = os.environ.get("HF_HOME")
    if env_hf:
        p = Path(env_hf)
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except OSError:
            pass

    default_cache = Path.home() / ".cache" / "huggingface"
    try:
        default_cache.mkdir(parents=True, exist_ok=True)
        probe = default_cache / ".write_probe"
        probe.touch()
        probe.unlink()
        return default_cache
    except OSError:
        fallback = REPO_ROOT / ".hf_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(fallback)
        return fallback


ensure_hf_cache()

import numpy as np

import cpp_scanner
from model import BIO_LABELS, ID2LABEL
from model.dataset import (
    MAX_PATH_SLOTS,
    PATH_VOCAB_SIZE,
    EncodedPayload,
    encode_json_payload,
)

if TYPE_CHECKING:
    import torch


class _RustTokenizerShim:
    """Zero-overhead wrapper around HuggingFace Rust `tokenizers.Tokenizer` for sub-200MB runtime RAM."""

    def __init__(self, tok_json_path: Path) -> None:
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tok_json_path))
        self._tok.no_padding()
        self._tok.no_truncation()
        self.cls_token_id = self._tok.token_to_id("[CLS]") or 1
        self.sep_token_id = self._tok.token_to_id("[SEP]") or 2
        self.pad_token_id = self._tok.token_to_id("[PAD]") or 0

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
        truncation: bool = True,
        max_length: int = 256,
    ) -> Dict[str, Any]:
        enc = self._tok.encode(text, add_special_tokens=add_special_tokens)
        ids = enc.ids[:max_length] if truncation else enc.ids
        offsets = enc.offsets[:max_length] if truncation else enc.offsets
        out: Dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def load_struct_tokenizer(
    model_name_or_path: str | Path = DEFAULT_BACKBONE,
    local_files_only: bool = False,
) -> Any:
    """Load DeBERTa-v3 fast tokenizer cleanly in online or 100% offline mode without importing PyTorch."""
    p = Path(model_name_or_path)
    if p.is_dir() and (p / "tokenizer.json").exists():
        return _RustTokenizerShim(p / "tokenizer.json")

    ensure_hf_cache()
    from transformers import AutoTokenizer

    kwargs: Dict[str, Any] = {"local_files_only": local_files_only}
    try:
        return AutoTokenizer.from_pretrained(
            str(model_name_or_path), fix_mistral_regex=True, **kwargs
        )
    except TypeError:
        return AutoTokenizer.from_pretrained(str(model_name_or_path), **kwargs)


@dataclass(frozen=True)
class DetectedEntity:
    """Structured PII/secret span detected inside a JSON payload."""

    entity_type: str
    text: str
    json_path: str
    exact_path: str
    field_idx: int
    rel_start: int
    rel_end: int
    raw_start: int
    raw_end: int
    is_string: bool
    entropy: float
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "text": self.text,
            "json_path": self.json_path,
            "exact_path": self.exact_path,
            "field_idx": self.field_idx,
            "rel_start": self.rel_start,
            "rel_end": self.rel_end,
            "raw_start": self.raw_start,
            "raw_end": self.raw_end,
            "is_string": self.is_string,
            "entropy": round(float(self.entropy), 4),
            "score": round(float(self.score), 4),
        }


def _build_pytorch_classes() -> Tuple[Any, Any]:
    """Lazily construct PyTorch `nn.Module` classes so pure ONNX CPU runtime stays ultra-low-RAM."""
    import torch
    import torch.nn as nn
    from torchcrf import CRF
    from transformers import AutoConfig, AutoModel

    class _StructDeBERTa(nn.Module):
        """
        Stage 2 Architecture:
          1. Backbone: microsoft/deberta-v3-xsmall (hidden_size = 384, stride-pruned layers [0, 3, 7, 11])
          2. Input Fusion: Token Embeddings (384) + Learned JSON Path Embeddings (384)
          3. Head Fusion: Concat [DeBERTa Hidden (384) + LayerNorm(C++ 4D Features) (4)] = 388 dims
          4. Output Layer: Linear(388 -> 13 BIO tags) + Conditional Random Field (CRF)
        """

        def __init__(
            self,
            backbone_name_or_path: str | Path = DEFAULT_BACKBONE,
            path_vocab_size: int = PATH_VOCAB_SIZE,
            cpp_feat_dim: int = 4,
            num_labels: int = len(BIO_LABELS),
            dropout: float = 0.1,
            encoder_layer_indices: Optional[Sequence[int]] = (0, 3, 7, 11),
            local_files_only: bool = False,
            from_scratch_config: bool = False,
        ) -> None:
            super().__init__()
            ensure_hf_cache()

            if from_scratch_config:
                cfg = AutoConfig.from_pretrained(
                    str(backbone_name_or_path), local_files_only=local_files_only
                )
                self.backbone = AutoModel.from_config(cfg).float()
            else:
                self.backbone = AutoModel.from_pretrained(
                    str(backbone_name_or_path),
                    dtype=torch.float32,
                    local_files_only=local_files_only,
                ).float()

            if encoder_layer_indices is not None:
                selected = [self.backbone.encoder.layer[i] for i in encoder_layer_indices]
                self.backbone.encoder.layer = nn.ModuleList(selected)
                self.backbone.config.num_hidden_layers = len(selected)

            self.hidden_size: int = int(self.backbone.config.hidden_size)
            self.cpp_feat_dim: int = cpp_feat_dim
            self.num_labels: int = num_labels

            self.path_embedding = nn.Embedding(
                num_embeddings=path_vocab_size,
                embedding_dim=self.hidden_size,
                padding_idx=0,
            )
            nn.init.normal_(self.path_embedding.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.path_embedding.weight[0].zero_()

            self.path_norm = nn.LayerNorm(self.hidden_size)
            self.path_gate = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

            self.cpp_feat_norm = nn.LayerNorm(cpp_feat_dim)
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(self.hidden_size + cpp_feat_dim, num_labels)
            nn.init.xavier_uniform_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)

            self.crf = CRF(num_tags=num_labels, batch_first=True)
            self._init_bio_crf_constraints()

        def _init_bio_crf_constraints(self) -> None:
            with torch.no_grad():
                self.crf.start_transitions.zero_()
                self.crf.end_transitions.zero_()
                self.crf.transitions.zero_()

                for idx, tag in ID2LABEL.items():
                    if tag.startswith("I-"):
                        self.crf.start_transitions[idx] = -6.0

                for prev_id, prev_tag in ID2LABEL.items():
                    for next_id, next_tag in ID2LABEL.items():
                        if next_tag.startswith("I-"):
                            ent = next_tag[2:]
                            if prev_tag not in (f"B-{ent}", f"I-{ent}"):
                                self.crf.transitions[prev_id, next_id] = -6.0

        def compute_emissions(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            path_ids: torch.Tensor,
            cpp_feats: torch.Tensor,
        ) -> torch.Tensor:
            word_embeds = self.backbone.embeddings.word_embeddings(input_ids)
            path_sum = self.path_embedding(path_ids).sum(dim=-2)
            fused_inputs = word_embeds + self.path_gate * self.path_norm(path_sum)

            encoder_out = self.backbone(
                inputs_embeds=fused_inputs,
                attention_mask=attention_mask,
            )
            hidden = encoder_out.last_hidden_state
            norm_feats = self.cpp_feat_norm(cpp_feats)
            fused_head = torch.cat([hidden, norm_feats], dim=-1)
            emissions = self.classifier(self.dropout(fused_head))
            return emissions

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            path_ids: torch.Tensor,
            cpp_feats: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
        ) -> Dict[str, Any]:
            emissions = self.compute_emissions(input_ids, attention_mask, path_ids, cpp_feats)
            mask = attention_mask.bool()
            if labels is not None:
                log_likelihood = self.crf(emissions.float(), labels, mask=mask, reduction="mean")
                return {"loss": -log_likelihood, "emissions": emissions}
            decoded = self.crf.decode(emissions.float(), mask=mask)
            return {"emissions": emissions, "tags": decoded}

    class _StructDeBERTaONNXWrapper(nn.Module):
        def __init__(self, model: Any) -> None:
            super().__init__()
            self.model = model

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            path_ids: torch.Tensor,
            cpp_feats: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            emissions = self.model.compute_emissions(input_ids, attention_mask, path_ids, cpp_feats)
            return (
                emissions,
                self.model.crf.start_transitions,
                self.model.crf.end_transitions,
                self.model.crf.transitions,
            )

    return _StructDeBERTa, _StructDeBERTaONNXWrapper


_PT_CLASSES: Optional[Tuple[Any, Any]] = None


def StructDeBERTa(*args: Any, **kwargs: Any) -> Any:
    """Instantiate PyTorch `StructDeBERTa` model (imports `torch` lazily on demand)."""
    global _PT_CLASSES
    if _PT_CLASSES is None:
        _PT_CLASSES = _build_pytorch_classes()
    return _PT_CLASSES[0](*args, **kwargs)


def StructDeBERTaONNXWrapper(*args: Any, **kwargs: Any) -> Any:
    """Instantiate PyTorch `StructDeBERTaONNXWrapper` for ONNX export."""
    global _PT_CLASSES
    if _PT_CLASSES is None:
        _PT_CLASSES = _build_pytorch_classes()
    return _PT_CLASSES[1](*args, **kwargs)


def viterbi_decode_numpy(
    emissions: np.ndarray,
    attention_mask: np.ndarray,
    start_transitions: np.ndarray,
    end_transitions: np.ndarray,
    transitions: np.ndarray,
) -> Tuple[List[List[int]], List[np.ndarray]]:
    """
    Exact batch Viterbi decoding in NumPy matching `torchcrf.CRF.decode` 100%,
    plus calibrated per-token emission probabilities.
    """
    batch_size, _, _ = emissions.shape
    all_tags: List[List[int]] = []
    all_probs: List[np.ndarray] = []

    for b in range(batch_size):
        seq_len = int(attention_mask[b].sum())
        if seq_len <= 0:
            all_tags.append([])
            all_probs.append(np.empty((0,), dtype=np.float32))
            continue

        em = emissions[b, :seq_len]
        shifted = em - em.max(axis=-1, keepdims=True)
        exp_em = np.exp(shifted)
        probs = exp_em / exp_em.sum(axis=-1, keepdims=True)

        score = start_transitions + em[0]
        history: List[np.ndarray] = []

        for t in range(1, seq_len):
            next_score = score[:, None] + transitions
            best_prev = next_score.argmax(axis=0)
            score = next_score[best_prev, np.arange(em.shape[1])] + em[t]
            history.append(best_prev)

        score = score + end_transitions
        best_last = int(score.argmax())
        best_path = [best_last]
        for best_prev in reversed(history):
            best_last = int(best_prev[best_last])
            best_path.append(best_last)
        best_path.reverse()

        chosen_probs = probs[np.arange(seq_len), np.array(best_path, dtype=np.int64)]
        all_tags.append(best_path)
        all_probs.append(chosen_probs)

    return all_tags, all_probs


_TRIM_WRAP_CHARS = set(" \t\r\n,.;:!?\"'`[]{}<>")


def _clean_entity_bounds(field_val: str, rel_s: int, rel_e: int) -> Tuple[int, int]:
    """Trim accidental wrapper punctuation around extracted free-text spans while preserving phone parens."""
    while rel_s < rel_e and field_val[rel_s] in _TRIM_WRAP_CHARS:
        rel_s += 1
    while rel_e > rel_s and field_val[rel_e - 1] in _TRIM_WRAP_CHARS:
        rel_e -= 1

    if rel_s < rel_e and field_val[rel_s] == "(" and field_val[rel_e - 1] == ")":
        rel_s += 1
        rel_e -= 1
    elif rel_s < rel_e and field_val[rel_s] == "(" and ")" not in field_val[rel_s:rel_e]:
        rel_s += 1
    elif rel_s < rel_e and field_val[rel_e - 1] == ")" and "(" not in field_val[rel_s:rel_e]:
        rel_e -= 1

    while rel_s < rel_e and field_val[rel_s] in _TRIM_WRAP_CHARS:
        rel_s += 1
    while rel_e > rel_s and field_val[rel_e - 1] in _TRIM_WRAP_CHARS:
        rel_e -= 1
    return rel_s, rel_e


def decode_bio_entities(
    encoded: EncodedPayload,
    tag_ids: Sequence[int],
    token_probs: Sequence[float],
) -> List[DetectedEntity]:
    """Merge contiguous BIO subword predictions within each JSON field into character-accurate spans."""
    entities: List[DetectedEntity] = []

    cur_type: Optional[str] = None
    cur_field: int = -1
    cur_rel_s: int = 0
    cur_rel_e: int = 0
    cur_scores: List[float] = []

    def flush() -> None:
        nonlocal cur_type, cur_field, cur_rel_s, cur_rel_e, cur_scores
        if cur_type is None or cur_field < 0:
            cur_type = None
            cur_scores = []
            return

        f = encoded.fields[cur_field]
        rs, re_ = _clean_entity_bounds(f.value, cur_rel_s, cur_rel_e)
        if re_ > rs:
            span_text = f.value[rs:re_]
            if (f.char_end - f.char_start) == len(f.value):
                raw_s = f.char_start + rs
                raw_e = f.char_start + re_
            else:
                raw_s, raw_e = f.char_start, f.char_end
                for tok in f.tokens:
                    if tok.rel_start <= rs and re_ <= tok.rel_end:
                        if (tok.raw_end - tok.raw_start) == (tok.rel_end - tok.rel_start):
                            raw_s = tok.raw_start + (rs - tok.rel_start)
                            raw_e = tok.raw_start + (re_ - tok.rel_start)
                        else:
                            raw_s, raw_e = tok.raw_start, tok.raw_end
                        break

            ent_entropy = float(cpp_scanner.compute_math_features(span_text)[0])
            mean_score = float(sum(cur_scores) / max(1, len(cur_scores)))
            entities.append(
                DetectedEntity(
                    entity_type=cur_type,
                    text=span_text,
                    json_path=f.json_path,
                    exact_path=f.exact_path,
                    field_idx=cur_field,
                    rel_start=rs,
                    rel_end=re_,
                    raw_start=raw_s,
                    raw_end=raw_e,
                    is_string=f.is_string,
                    entropy=ent_entropy,
                    score=mean_score,
                )
            )
        cur_type = None
        cur_field = -1
        cur_scores = []

    n = min(len(tag_ids), len(encoded.token_field_idx))
    for i in range(n):
        f_idx = encoded.token_field_idx[i]
        tag_str = ID2LABEL.get(int(tag_ids[i]), "O")
        prob = float(token_probs[i]) if i < len(token_probs) else 1.0

        if f_idx < 0 or tag_str == "O":
            flush()
            continue

        prefix, ent_type = tag_str.split("-", 1)
        rel_s, rel_e = encoded.token_char_spans[i]

        if prefix == "B" or cur_type != ent_type or cur_field != f_idx:
            flush()
            cur_type = ent_type
            cur_field = f_idx
            cur_rel_s = rel_s
            cur_rel_e = rel_e
            cur_scores = [prob]
        else:
            cur_rel_e = max(cur_rel_e, rel_e)
            cur_scores.append(prob)

    flush()
    return entities


class StructDeBERTaONNXEngine:
    """100% Offline INT8 ONNX Runtime Security Engine (Zero PyTorch runtime dependency!)."""

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_ARTIFACTS_DIR / "struct_deberta_int8.onnx",
        tokenizer_path: str | Path = DEFAULT_ARTIFACTS_DIR / "tokenizer",
        intra_op_threads: int = 6,
        max_seq_len: int = 256,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at {self.onnx_path}. Run `python -m model.train` and `python -m model.export_onnx`."
            )

        tok_dir = Path(tokenizer_path)
        if tok_dir.exists():
            self.tokenizer = load_struct_tokenizer(tok_dir, local_files_only=True)
        else:
            self.tokenizer = load_struct_tokenizer(DEFAULT_BACKBONE, local_files_only=True)

        self.max_seq_len = max_seq_len

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, min(intra_op_threads, os.cpu_count() or 4))
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "1")

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

    def scan_payload(self, raw_json: str) -> List[DetectedEntity]:
        """Scan raw JSON string and return detected PII/secret spans with exact char offsets."""
        encoded = encode_json_payload(
            raw_json=raw_json,
            tokenizer=self.tokenizer,
            ground_truth=None,
            max_seq_len=self.max_seq_len,
        )
        if len(encoded.input_ids) <= 2:
            return []

        inp = {
            "input_ids": np.asarray([encoded.input_ids], dtype=np.int64),
            "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
            "path_ids": np.asarray([encoded.path_ids], dtype=np.int64),
            "cpp_feats": np.asarray([encoded.cpp_feats], dtype=np.float32),
        }
        emissions, start_trans, end_trans, trans = self.session.run(None, inp)
        tags_batch, probs_batch = viterbi_decode_numpy(
            emissions=emissions,
            attention_mask=inp["attention_mask"],
            start_transitions=start_trans,
            end_transitions=end_trans,
            transitions=trans,
        )
        return decode_bio_entities(encoded, tags_batch[0], probs_batch[0])


__all__ = [
    "DEFAULT_BACKBONE",
    "DEFAULT_ARTIFACTS_DIR",
    "DetectedEntity",
    "StructDeBERTa",
    "StructDeBERTaONNXWrapper",
    "StructDeBERTaONNXEngine",
    "ensure_hf_cache",
    "load_struct_tokenizer",
    "viterbi_decode_numpy",
    "decode_bio_entities",
]
