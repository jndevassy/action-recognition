"""
Transformer-based video captioning: pre-extracted video features -> text captions.
Seq-to-seq: video frames (seq_len x feature_dim) in, text out.
"""

import argparse
import logging
import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Special token indices
PAD_IDX = 0
BOS_IDX = 1
UNK_IDX = 2
EOS_IDX = 3
VOCAB_OFFSET = 4  # regular words start at 4


@dataclass
class CaptionerConfig:
    """Configuration for the video captioning model and training."""

    feature_dim: int = 4096
    d_model: int = 4096
    num_heads: int = 8
    num_layers: int = 2
    max_caption_len: int = 28
    min_word_count: int = 1
    seq_len: int = 49
    batch_size: int = 100
    epochs: int = 25
    learning_rate: float = 0.0001
    save_every: int = 5
    caption_csv: str = "./data/video_corpus.csv"
    train_features_dir: str = "./features/training"
    test_features_dir: str = "./features/testing"
    checkpoint_dir: str = "./checkpoints"


# ---------------------------------------------------------------------------
# Data processing
# ---------------------------------------------------------------------------


def preprocess_corpus(csv_path: str) -> pd.DataFrame:
    """Read CSV, filter English rows, clean text (remove punctuation, lowercase)."""
    df = pd.read_csv(csv_path)
    if "Language" in df.columns:
        df = df[df["Language"].str.lower() == "english"].copy()
    if "Description" not in df.columns:
        raise ValueError("CSV must contain a 'Description' column")
    # Clean: lowercase, remove punctuation (keep alphanumeric and spaces)
    df["Description"] = (
        df["Description"]
        .astype(str)
        .str.lower()
        .apply(lambda s: re.sub(r"[^\w\s]", "", s))
        .str.strip()
    )
    df = df[df["Description"].str.len() > 0]
    return df.reset_index(drop=True)


def build_vocab(corpus: pd.DataFrame, min_count: int) -> tuple[dict[int, str], dict[str, int]]:
    """
    Build idx_to_word and word_to_idx. Special tokens: pad=0, bos=1, unk=2, eos=3.
    Regular words start at index 4.
    """
    from collections import Counter

    word_counts: Counter = Counter()
    for desc in corpus["Description"]:
        word_counts.update(desc.split())

    idx_to_word: dict[int, str] = {
        0: "<pad>",
        1: "<bos>",
        2: "<unk>",
        3: "<eos>",
    }
    word_to_idx: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<unk>": 2, "<eos>": 3}
    next_idx = VOCAB_OFFSET
    for word, count in word_counts.most_common():
        if count >= min_count:
            idx_to_word[next_idx] = word
            word_to_idx[word] = next_idx
            next_idx += 1
    return idx_to_word, word_to_idx


def build_caption_dict(data: pd.DataFrame) -> OrderedDict[str, list[str]]:
    """Group captions by video ID. Expects VideoID and Description columns."""
    if "VideoID" not in data.columns or "Description" not in data.columns:
        raise ValueError("DataFrame must have 'VideoID' and 'Description' columns")
    grouped = data.groupby("VideoID", sort=False)["Description"].apply(list).to_dict(OrderedDict)
    return OrderedDict(grouped)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class VideoCaptionDataset(Dataset):
    """
    Loads .npy feature files and captions; converts captions to token indices
    with padding/truncation; randomly selects one caption per video per epoch.
    """

    def __init__(
        self,
        features_dir: str,
        caption_dict: OrderedDict[str, list[str]],
        word_to_idx: dict[str, int],
        max_caption_len: int,
        seq_len: int,
        feature_dim: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.features_dir = Path(features_dir)
        self.caption_dict = caption_dict
        self.word_to_idx = word_to_idx
        self.max_caption_len = max_caption_len
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.rng = rng if rng is not None else np.random.default_rng()
        self.video_ids = list(caption_dict.keys())

    def __len__(self) -> int:
        return len(self.video_ids)

    def _caption_to_indices(self, caption: str) -> list[int]:
        tokens = caption.split()
        indices = [BOS_IDX]
        for t in tokens[: self.max_caption_len - 2]:
            indices.append(self.word_to_idx.get(t, UNK_IDX))
        indices.append(EOS_IDX)
        return indices

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        vid = self.video_ids[idx]
        feats_path = self.features_dir / f"{vid}.npy"
        if not feats_path.exists():
            raise FileNotFoundError(f"Feature file not found: {feats_path}")
        video_feats = np.load(str(feats_path)).astype(np.float32)
        if video_feats.shape[0] != self.seq_len or video_feats.shape[1] != self.feature_dim:
            video_feats = self._resize_feats(video_feats)
        captions_list = self.caption_dict[vid]
        caption = captions_list[self.rng.integers(0, len(captions_list))]
        indices = self._caption_to_indices(caption)
        # Pad/truncate to max_caption_len
        if len(indices) < self.max_caption_len:
            indices = indices + [PAD_IDX] * (self.max_caption_len - len(indices))
        else:
            indices = indices[: self.max_caption_len]
        caption_mask = (torch.tensor(indices, dtype=torch.long) != PAD_IDX).long()
        return {
            "video_feats": torch.from_numpy(video_feats),
            "captions": torch.tensor(indices, dtype=torch.long),
            "id": vid,
            "mask": caption_mask,
        }

    def _resize_feats(self, feats: np.ndarray) -> np.ndarray:
        if feats.size == 0:
            return np.zeros((self.seq_len, self.feature_dim), dtype=np.float32)
        if feats.ndim == 1:
            feats = feats.reshape(1, -1)
        seq, dim = feats.shape
        if seq != self.seq_len:
            indices = np.linspace(0, seq - 1, self.seq_len, dtype=int)
            feats = feats[indices]
        if feats.shape[1] != self.feature_dim:
            # Linear interpolation along feature dim or pad/truncate
            out = np.zeros((feats.shape[0], self.feature_dim), dtype=np.float32)
            min_d = min(feats.shape[1], self.feature_dim)
            out[:, :min_d] = feats[:, :min_d]
            if feats.shape[1] < self.feature_dim:
                out[:, feats.shape[1] :] = 0
            feats = out
        return feats.astype(np.float32)


# ---------------------------------------------------------------------------
# Transformer components (from scratch)
# ---------------------------------------------------------------------------


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """Multi-head attention with separate Q, K, V linear projections."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _scaled_dot_product_attention(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        return torch.matmul(attn, V)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = query.size(0)
        Q = self.W_q(query).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        out = self._scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.W_o(out)


class FeedForward(nn.Module):
    """Two-layer FFN with ReLU and dropout."""

    def __init__(self, d_model: int, d_ff: int | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    """Self-attention + FFN with residual connections and layer norm."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, src_mask)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class DecoderLayer(nn.Module):
    """Masked self-attention + cross-attention + FFN with residual connections and layer norm."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tgt = self.norm1(tgt + self.dropout(self.self_attn(tgt, tgt, tgt, tgt_mask)))
        tgt = self.norm2(tgt + self.dropout(self.cross_attn(tgt, memory, memory, memory_mask)))
        tgt = self.norm3(tgt + self.dropout(self.ffn(tgt)))
        return tgt


class TransformerEncoder(nn.Module):
    """Stack of encoder layers with positional encoding."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class TransformerDecoder(nn.Module):
    """Stack of decoder layers with word embedding and positional encoding."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tgt = self.pos_enc(self.embed(tgt) * math.sqrt(self.embed.embedding_dim))
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask, memory_mask)
        return tgt


class VideoCaptionTransformer(nn.Module):
    """Full model: encoder (video) + decoder (caption) + output projection."""

    def __init__(self, config: CaptionerConfig, vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.encoder = TransformerEncoder(
            config.d_model,
            config.num_heads,
            config.num_layers,
            dropout=0.1,
            max_len=config.seq_len + 10,
        )
        self.decoder = TransformerDecoder(
            vocab_size,
            config.d_model,
            config.num_heads,
            config.num_layers,
            dropout=0.1,
            max_len=config.max_caption_len + 10,
        )
        self.out_proj = nn.Linear(config.d_model, vocab_size)

    def forward(
        self,
        video_feats: torch.Tensor,
        captions: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        memory = self.encoder(video_feats, src_mask)
        decoder_out = self.decoder(captions, memory, tgt_mask, memory_mask)
        return self.out_proj(decoder_out)


# ---------------------------------------------------------------------------
# Masks and training / inference
# ---------------------------------------------------------------------------


def create_masks(
    video_feats: torch.Tensor,
    captions: torch.Tensor,
    caption_mask: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """
    Create source mask (all ones for video) and target mask (causal + padding).
    Returns (src_mask, tgt_mask). src_mask can be None (no masking for encoder).
    """
    B, T_cap = captions.size()
    # Causal mask: (T_cap, T_cap), lower triangular
    causal = torch.tril(torch.ones(T_cap, T_cap, device=device)).unsqueeze(0).expand(B, -1, -1)
    # Padding mask: (B, 1, T_cap); 1 where valid, 0 where pad
    pad_mask = caption_mask.unsqueeze(1)
    tgt_mask = causal * pad_mask
    return None, tgt_mask


def train_model(config: CaptionerConfig) -> None:
    """Full training loop with periodic checkpointing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    corpus = preprocess_corpus(config.caption_csv)
    idx_to_word, word_to_idx = build_vocab(corpus, config.min_word_count)
    vocab_size = len(idx_to_word)
    caption_dict = build_caption_dict(corpus)

    train_ids = [k for k in caption_dict if (Path(config.train_features_dir) / f"{k}.npy").exists()]
    train_caption_dict = OrderedDict((k, caption_dict[k]) for k in train_ids)
    if not train_caption_dict:
        logger.warning("No training feature files found in %s", config.train_features_dir)

    dataset = VideoCaptionDataset(
        config.train_features_dir,
        train_caption_dict,
        word_to_idx,
        config.max_caption_len,
        config.seq_len,
        config.feature_dim,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = VideoCaptionTransformer(config, vocab_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in loader:
            video_feats = batch["video_feats"].to(device)
            captions = batch["captions"].to(device)
            caption_mask = batch["mask"].to(device)
            _, tgt_mask = create_masks(video_feats, captions, caption_mask, device)
            # Input to decoder: captions shifted right (drop last token for input)
            tgt_in = captions[:, :-1]
            tgt_out = captions[:, 1:]
            logits = model(video_feats, tgt_in, None, tgt_mask[:, :-1, :-1], None)
            loss = criterion(logits.reshape(-1, vocab_size), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            n_batches += 1
        avg_loss = total_loss / max(n_batches, 1)
        logger.info("Epoch %d/%d train loss: %.4f", epoch, config.epochs, avg_loss)
        if config.save_every > 0 and epoch % config.save_every == 0:
            ckpt_path = Path(config.checkpoint_dir) / f"captioner_epoch_{epoch}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "word_to_idx": word_to_idx,
                    "idx_to_word": idx_to_word,
                    "config": config,
                },
                ckpt_path,
            )
            logger.info("Saved checkpoint: %s", ckpt_path)


def generate_caption(
    model: VideoCaptionTransformer,
    video_features: np.ndarray | torch.Tensor,
    word_to_idx: dict[str, int],
    idx_to_word: dict[int, str],
    config: CaptionerConfig,
    device: torch.device,
) -> str:
    """Greedy autoregressive decoding starting from BOS token."""
    model.eval()
    if isinstance(video_features, np.ndarray):
        video_features = torch.from_numpy(video_features.astype(np.float32))
    video_features = video_features.unsqueeze(0).to(device)
    if video_features.size(1) != config.seq_len or video_features.size(2) != config.feature_dim:
        video_features = _resize_feats_tensor(video_features, config.seq_len, config.feature_dim)

    with torch.no_grad():
        memory = model.encoder(video_features, None)
        seq_len = config.max_caption_len
        tgt = torch.full(
            (1, 1),
            BOS_IDX,
            dtype=torch.long,
            device=device,
        )
        for _ in range(seq_len - 1):
            tgt_emb = model.decoder.embed(tgt) * math.sqrt(model.decoder.embed.embedding_dim)
            tgt_emb = model.decoder.pos_enc(tgt_emb)
            for layer in model.decoder.layers:
                tgt_emb = layer(tgt_emb, memory, None, None)
            logits = model.out_proj(tgt_emb[:, -1])
            next_tok = logits.argmax(dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_tok], dim=1)
            if next_tok.item() == EOS_IDX:
                break
        indices = tgt[0].tolist()
    tokens = []
    for i in indices[1:]:
        if i == EOS_IDX:
            break
        tokens.append(idx_to_word.get(i, "<unk>"))
    return " ".join(tokens)


def _resize_feats_tensor(
    feats: torch.Tensor,
    seq_len: int,
    feature_dim: int,
) -> torch.Tensor:
    B, S, D = feats.size()
    if S != seq_len:
        indices = torch.linspace(0, S - 1, seq_len, device=feats.device).long()
        feats = feats[:, indices]
    if feats.size(2) != feature_dim:
        out = torch.zeros(B, feats.size(1), feature_dim, device=feats.device, dtype=feats.dtype)
        min_d = min(feats.size(2), feature_dim)
        out[:, :, :min_d] = feats[:, :, :min_d]
        feats = out
    return feats


def evaluate_model(config: CaptionerConfig) -> None:
    """Run on test set, print actual vs predicted captions, and compute BLEU/METEOR."""
    from caption_metrics import CaptionScorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(config.checkpoint_dir)
    ckpts = sorted(ckpt_dir.glob("captioner_epoch_*.pt"))
    if not ckpts:
        logger.warning("No checkpoints found in %s; run train first", config.checkpoint_dir)
        return
    ckpt_path = ckpts[-1]
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_loaded = ckpt.get("config", config)
    word_to_idx = ckpt["word_to_idx"]
    idx_to_word = ckpt["idx_to_word"]
    model = VideoCaptionTransformer(cfg_loaded, len(idx_to_word)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    corpus = preprocess_corpus(config.caption_csv)
    caption_dict = build_caption_dict(corpus)
    test_dir = Path(config.test_features_dir)
    test_ids = [k for k in caption_dict if (test_dir / f"{k}.npy").exists()]
    if not test_ids:
        logger.warning("No test feature files in %s", config.test_features_dir)
        return
    test_caption_dict = OrderedDict((k, caption_dict[k]) for k in test_ids)
    dataset = VideoCaptionDataset(
        config.test_features_dir,
        test_caption_dict,
        word_to_idx,
        config.max_caption_len,
        config.seq_len,
        config.feature_dim,
        rng=np.random.default_rng(42),
    )

    scorer = CaptionScorer()
    logger.info("Evaluating on %d test samples", len(dataset))
    for i in range(len(dataset)):
        sample = dataset[i]
        vid = sample["id"]
        feats = sample["video_feats"].numpy()
        pred = generate_caption(model, feats, word_to_idx, idx_to_word, config, device)
        references = test_caption_dict[vid]
        scorer.add(video_id=vid, prediction=pred, references=references)
        if i < 10:
            logger.info("[%s] actual: %s", vid, references[0])
            logger.info("[%s] pred:   %s", vid, pred)

    scores = scorer.compute()
    logger.info("--- Corpus-level scores ---")
    for metric, value in scores.items():
        logger.info("  %s: %.4f", metric, value)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Video captioning: train or evaluate")
    parser.add_argument("mode", choices=["train", "eval"], help="train or eval")
    parser.add_argument("--config-csv", default=None, help="Override caption CSV path")
    parser.add_argument("--train-dir", default=None, help="Override train features dir")
    parser.add_argument("--test-dir", default=None, help="Override test features dir")
    parser.add_argument("--checkpoint-dir", default=None, help="Override checkpoint dir")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    args = parser.parse_args()

    config = CaptionerConfig()
    if args.config_csv:
        config.caption_csv = args.config_csv
    if args.train_dir:
        config.train_features_dir = args.train_dir
    if args.test_dir:
        config.test_features_dir = args.test_dir
    if args.checkpoint_dir:
        config.checkpoint_dir = args.checkpoint_dir
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size

    if args.mode == "train":
        train_model(config)
    else:
        evaluate_model(config)


if __name__ == "__main__":
    main()
