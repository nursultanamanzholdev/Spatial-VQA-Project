import numpy as np
import torch
from torch import nn


WIDTH, HEADS, GRID, ANSWERS = 384, 8, 24, 1833


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def patch_centers():
    axis = 2 * (torch.arange(GRID, dtype=torch.float32) + 0.5) / GRID - 1
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    return torch.stack((x, y), dim=-1).reshape(GRID * GRID, 2)


def feedforward():
    return nn.Sequential(nn.Linear(WIDTH, 1536), nn.GELU(), nn.Dropout(0.1), nn.Linear(1536, WIDTH))


class DinoGroundedBlock(nn.Module):

    def __init__(self, return_attention=False):
        super().__init__()
        self.return_attention = return_attention
        self.q_self_norm = nn.LayerNorm(WIDTH)
        self.v_cross_q_norm = nn.LayerNorm(WIDTH)
        self.v_cross_kv_norm = nn.LayerNorm(WIDTH)
        self.v_ff_norm = nn.LayerNorm(WIDTH)
        self.q_cross_q_norm = nn.LayerNorm(WIDTH)
        self.q_cross_kv_norm = nn.LayerNorm(WIDTH)
        self.q_ff_norm = nn.LayerNorm(WIDTH)
        self.q_self_attn = nn.MultiheadAttention(WIDTH, HEADS, dropout=0.0, batch_first=True)
        self.v_to_q_attn = nn.MultiheadAttention(WIDTH, HEADS, dropout=0.0, batch_first=True)
        self.q_to_v_attn = nn.MultiheadAttention(WIDTH, HEADS, dropout=0.0, batch_first=True)
        self.v_ff = feedforward()
        self.q_ff = feedforward()
        self.residual_dropout = nn.Dropout(0.1)

    def forward(self, question, visual, valid):
        mask = valid.unsqueeze(-1).to(question.dtype)
        normalized = self.q_self_norm(question)
        update, _ = self.q_self_attn(normalized, normalized, normalized,
                                     key_padding_mask=~valid, need_weights=False)
        question = (question + self.residual_dropout(update)) * mask
        source = self.v_cross_kv_norm(question)
        update, _ = self.v_to_q_attn(self.v_cross_q_norm(visual), source, source,
                                            key_padding_mask=~valid, need_weights=False)
        visual = visual + self.residual_dropout(update)
        visual = visual + self.residual_dropout(self.v_ff(self.v_ff_norm(visual)))
        source = self.q_cross_kv_norm(visual)
        update, attention = self.q_to_v_attn(
            self.q_cross_q_norm(question), source, source,
            need_weights=self.return_attention, average_attn_weights=True)
        question = (question + self.residual_dropout(update)) * mask
        question = (question + self.residual_dropout(self.q_ff(self.q_ff_norm(question)))) * mask
        return question, visual, attention


class DinoGroundedHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, WIDTH))
        self.v_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, WIDTH))
        self.coord_proj = nn.Linear(2, WIDTH, bias=True)
        self.register_buffer('patch_coordinates', patch_centers(), persistent=True)
        self.blocks = nn.ModuleList([DinoGroundedBlock(return_attention=True), DinoGroundedBlock()])
        self.classifier = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 512), nn.GELU(),
                                        nn.Dropout(0.1), nn.Linear(512, ANSWERS))

    def forward(self, tokens, valid, patches):
        require(tokens.ndim == 3 and tokens.shape[2] == 768 and 0 < tokens.shape[1] <= 64,
                'Question states must have shape [B,L<=64,768]')
        require(valid.dtype == torch.bool and tuple(valid.shape) == tuple(tokens.shape[:2]),
                'Valid-token mask must be bool [B,L]')
        require(tuple(patches.shape) == (len(tokens), GRID * GRID, 768),
                'Grounded head requires all 576 original patch rows')
        question = self.q_proj(tokens) * valid.unsqueeze(-1).to(tokens.dtype)
        visual = self.v_proj(patches) + self.coord_proj(self.patch_coordinates).unsqueeze(0)
        attention = None
        for index, block in enumerate(self.blocks):
            question, visual, weights = block(question, visual, valid)
            if index == 0:
                attention = weights
        weights = valid.unsqueeze(-1).to(question.dtype)
        pooled = (question * weights).sum(1) / weights.sum(1).clamp_min(1)
        return self.classifier(pooled), attention


def overlap_targets(boxes, *, validate=True):
    require(boxes.ndim == 2 and boxes.shape[1] == 4 and boxes.dtype == torch.float32,
            'Boxes must be float32 [M,4] in normalized xyxy coordinates')
    if validate:
        require(bool(torch.isfinite(boxes).all()) and bool(((boxes >= 0) & (boxes <= 1)).all())
                and bool((boxes[:, 2:] > boxes[:, :2]).all()), 'Invalid or zero-area normalized box')
    axis = torch.arange(GRID, dtype=boxes.dtype, device=boxes.device) / GRID
    y0, x0 = torch.meshgrid(axis, axis, indexing='ij')
    starts = torch.stack((x0.flatten(), y0.flatten()), dim=-1)
    ends = starts + 1 / GRID
    lower = torch.maximum(boxes[:, None, :2], starts[None])
    upper = torch.minimum(boxes[:, None, 2:], ends[None])
    overlap = (upper - lower).clamp_min(0).prod(dim=-1)
    return overlap / overlap.sum(-1, keepdim=True).clamp_min(torch.finfo(boxes.dtype).tiny)


def grounding_per_question(attention, mentions):
    require(attention.ndim == 3 and attention.shape[2] == GRID * GRID
            and len(mentions) == len(attention), 'Grounding attention must be [B,L,576]')
    question_indices, token_indices, mention_indices, owners, counts, boxes = [], [], [], [], [], []
    for question_index, question_mentions in enumerate(mentions):
        for mention in question_mentions:
            positions = np.asarray(mention['token_positions'])
            box = np.asarray(mention['box'], dtype=np.float32)
            require(positions.ndim == 1 and positions.size > 0 and positions.dtype.kind in 'iu'
                    and bool(np.all(positions >= 0) and np.all(positions < attention.shape[1]))
                    and len(np.unique(positions)) == len(positions), 'Invalid mention token positions')
            require(box.shape == (4,) and bool(np.isfinite(box).all())
                    and bool(np.all(box >= 0) and np.all(box <= 1)) and bool(np.all(box[2:] > box[:2])),
                    'Invalid mention box')
            number = len(boxes)
            boxes.append(box)
            owners.append(question_index)
            counts.append(len(positions))
            question_indices.extend([question_index] * len(positions))
            token_indices.extend(positions.tolist())
            mention_indices.extend([number] * len(positions))
    per_question = attention[:, 0, 0] * 0.0
    if not boxes:
        return per_question
    device = attention.device
    q = torch.tensor(question_indices, device=device, dtype=torch.long)
    t = torch.tensor(token_indices, device=device, dtype=torch.long)
    m = torch.tensor(mention_indices, device=device, dtype=torch.long)
    owner = torch.tensor(owners, device=device, dtype=torch.long)
    count = attention.new_tensor(counts).unsqueeze(1)
    averaged = attention.new_zeros((len(boxes), GRID * GRID)).index_add(0, m, attention[q, t]) / count
    targets = overlap_targets(torch.as_tensor(np.stack(boxes), dtype=torch.float32, device=device), validate=False)
    per_mention = -(targets * averaged.clamp_min(1e-8).log()).sum(-1)
    totals = per_question.index_add(0, owner, per_mention)
    number_of_mentions = attention.new_zeros(len(attention)).index_add(0, owner, attention.new_ones(len(boxes)))
    return totals / number_of_mentions.clamp_min(1)
