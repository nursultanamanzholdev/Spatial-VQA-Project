from typing import Mapping
import torch
from torch import nn

GRID_SIZE = 24
PATCH_COUNT = 576

def masked_mean(x, valid):
    weights = valid.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(1) / weights.sum(1).clamp_min(1)


class CrossBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_norm = nn.LayerNorm(256)
        self.v_norm = nn.LayerNorm(256)
        self.attn = nn.MultiheadAttention(
            256, 8, dropout=0.1, batch_first=True)
        self.ff_norm = nn.LayerNorm(256)
        self.ff = nn.Sequential(
            nn.Linear(256, 1024), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(1024, 256), nn.Dropout(0.1))

    def forward(self, q, v, valid):
        kv = self.v_norm(v)
        update, _ = self.attn(self.q_norm(q), kv, kv,
                              need_weights=False)
        q = q + update
        q = q + self.ff(self.ff_norm(q))
        return q * valid.unsqueeze(-1).to(q.dtype)


class AnswerHead(nn.Module):
    def __init__(self, num_answers=1833):
        super().__init__()
        self.q_proj = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 256))
        self.v_proj = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 256))
        self.blocks = nn.ModuleList([CrossBlock(), CrossBlock()])
        self.classifier = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(512, num_answers))

    def forward(self, question_tokens, valid, patches, pooled=False):
        q = self.q_proj(question_tokens)
        if pooled:
            patches = patches.mean(dim=1, keepdim=True)
        v = self.v_proj(patches)
        for block in self.blocks:
            q = block(q, v, valid)
        return self.classifier(masked_mean(q, valid))

def patch_target_distribution(boxes: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(GRID_SIZE, dtype=torch.float32, device=boxes.device)
    y, x = torch.meshgrid(positions, positions, indexing='ij')
    lower = torch.stack((x, y), dim=-1).reshape(PATCH_COUNT, 2) / GRID_SIZE
    upper = torch.stack((x + 1, y + 1), dim=-1).reshape(PATCH_COUNT, 2) / GRID_SIZE
    dimensions = (torch.minimum(boxes[:, None, 2:], upper[None])
                  - torch.maximum(boxes[:, None, :2], lower[None])).clamp_min(0)
    overlap = dimensions[..., 0] * dimensions[..., 1]
    return overlap / overlap.sum(dim=1, keepdim=True)


def _cpu_tensor(value, dtype, name):
    if not isinstance(value, torch.Tensor) or value.dtype != dtype:
        raise TypeError(f'{name} must be a {dtype} tensor')

    return value.detach().to('cpu')


def grounding_per_question(attention: torch.Tensor, targets: Mapping[str, torch.Tensor]):
    if attention.ndim != 3 or attention.shape[-1] != PATCH_COUNT or attention.dtype != torch.float32:
        raise ValueError('Expected first-block FP32 attention[B,L,576]')
    batch, length, _ = attention.shape
    qoff = _cpu_tensor(targets['question_offsets'], torch.int64, 'question_offsets')
    toff = _cpu_tensor(targets['token_offsets'], torch.int64, 'token_offsets')
    token = _cpu_tensor(targets['token_indices'], torch.int64, 'token_indices')
    boxes = _cpu_tensor(targets['boxes'], torch.float32, 'boxes')
    if qoff.shape != (batch + 1,) or token.ndim != 1 or boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError('Malformed sparse grounding shapes')
    mentions = boxes.shape[0]
    if (toff.shape != (mentions + 1,) or qoff[0] != 0 or qoff[-1] != mentions
            or toff[0] != 0 or toff[-1] != len(token)):
        raise ValueError('Sparse grounding offsets do not cover the supplied mentions/tokens')
    mention_counts = qoff[1:] - qoff[:-1]
    token_counts = toff[1:] - toff[:-1]
    if torch.any(mention_counts < 0) or torch.any(token_counts <= 0):
        raise ValueError('Offsets must be ordered and every mention must contain a token')
    if mentions == 0:
        return attention.new_zeros(batch)
    if (torch.any(token < 0) or torch.any(token >= length) or not torch.isfinite(boxes).all()
            or torch.any(boxes < 0) or torch.any(boxes > 1)
            or torch.any(boxes[:, 2:] <= boxes[:, :2])):
        raise ValueError('Out-of-range mention token or invalid normalized box')

    question_for_mention = torch.repeat_interleave(torch.arange(batch), mention_counts)
    mention_for_token = torch.repeat_interleave(torch.arange(mentions), token_counts)
    question_for_token = question_for_mention[mention_for_token]
    device = attention.device
    mention_index = mention_for_token.to(device)
    question_index = question_for_mention.to(device)
    selected = attention[question_for_token.to(device), token.to(device)]
    probabilities = attention.new_zeros((mentions, PATCH_COUNT)).index_add(0, mention_index, selected)
    probabilities = probabilities / token_counts.to(device).unsqueeze(1)
    distribution = patch_target_distribution(boxes.to(device))
    mention_loss = -(distribution * probabilities.clamp_min(1e-8).log()).sum(dim=1)
    per_question = attention.new_zeros(batch).index_add(0, question_index, mention_loss)
    return per_question / mention_counts.to(device).clamp_min(1)

class QuestionOnlyHead(nn.Module):
    def __init__(self, answer_classes=1833):
        super().__init__()
        self.q_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256))
        self.classifier = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(512, answer_classes),
        )

    def forward(self, tokens, valid):
        projected = self.q_proj(tokens)
        weights = valid.unsqueeze(-1).to(projected.dtype)
        pooled = (projected * weights).sum(dim=1)
        pooled = pooled / weights.sum(dim=1).clamp_min(1)
        return self.classifier(pooled)
