import torch
from torch import nn


GRID_SIZE = 24
PATCH_COUNT = GRID_SIZE ** 2
WIDTH = 384
HEAD_PARAMETERS = 10_018_217


def patch_coordinates() -> torch.Tensor:
    centers = 2 * (torch.arange(GRID_SIZE, dtype=torch.float32) + 0.5) / GRID_SIZE - 1
    y, x = torch.meshgrid(centers, centers, indexing='ij')
    return torch.stack((x, y), dim=-1).reshape(PATCH_COUNT, 2)


def masked_mean(states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    weights = valid.unsqueeze(-1).to(states.dtype)
    return (states * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


class GroundedBlock(nn.Module):

    def __init__(self):
        super().__init__()
        self.q_self_norm = nn.LayerNorm(WIDTH)
        self.q_self_attn = nn.MultiheadAttention(WIDTH, 8, dropout=0.0, batch_first=True)
        self.v_cross_q_norm = nn.LayerNorm(WIDTH)
        self.v_cross_kv_norm = nn.LayerNorm(WIDTH)
        self.v_to_q_attn = nn.MultiheadAttention(WIDTH, 8, dropout=0.0, batch_first=True)
        self.v_ff_norm = nn.LayerNorm(WIDTH)
        self.v_ff = self._ffn()
        self.q_cross_q_norm = nn.LayerNorm(WIDTH)
        self.q_cross_kv_norm = nn.LayerNorm(WIDTH)
        self.q_to_v_attn = nn.MultiheadAttention(WIDTH, 8, dropout=0.0, batch_first=True)
        self.q_ff_norm = nn.LayerNorm(WIDTH)
        self.q_ff = self._ffn()
        self.residual_dropout = nn.Dropout(0.1)

    @staticmethod
    def _ffn():
        return nn.Sequential(nn.Linear(WIDTH, 1536), nn.GELU(), nn.Dropout(0.1),
                             nn.Linear(1536, WIDTH))

    def forward(self, question, visual, valid, *, return_attention=False):
        invalid = ~valid
        normalized = self.q_self_norm(question)
        delta, _ = self.q_self_attn(normalized, normalized, normalized,
                                    key_padding_mask=invalid, need_weights=False)
        question = (question + self.residual_dropout(delta)).masked_fill(invalid.unsqueeze(-1), 0)

        query = self.v_cross_q_norm(visual)
        source = self.v_cross_kv_norm(question)
        delta, _ = self.v_to_q_attn(query, source, source,
                                    key_padding_mask=invalid, need_weights=False)
        visual = visual + self.residual_dropout(delta)
        visual = visual + self.residual_dropout(self.v_ff(self.v_ff_norm(visual)))

        query = self.q_cross_q_norm(question)
        source = self.q_cross_kv_norm(visual)
        delta, attention = self.q_to_v_attn(query, source, source,
                                          need_weights=return_attention,
                                          average_attn_weights=True)
        question = (question + self.residual_dropout(delta)).masked_fill(invalid.unsqueeze(-1), 0)
        question = (question + self.residual_dropout(self.q_ff(self.q_ff_norm(question))))
        question = question.masked_fill(invalid.unsqueeze(-1), 0)
        return question, visual, attention


class GroundedHead(nn.Module):

    def __init__(self, num_answers=1833):
        super().__init__()
        if num_answers != 1833:
            raise ValueError('This head uses the 1,833-class GQA vocabulary')
        self.q_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, WIDTH))
        self.v_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, WIDTH))
        self.coord_proj = nn.Linear(2, WIDTH, bias=True)
        self.register_buffer('patch_coordinates', patch_coordinates(), persistent=True)
        self.blocks = nn.ModuleList([GroundedBlock(), GroundedBlock()])
        self.classifier = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 512),
                                        nn.GELU(), nn.Dropout(0.1), nn.Linear(512, num_answers))
        if sum(p.numel() for p in self.parameters()) != HEAD_PARAMETERS:
            raise RuntimeError('Grounded head parameter count disagrees with the fixed architecture')

    def forward(self, question_states, valid, patches):
        if (question_states.ndim != 3 or question_states.shape[-1] != 768
                or valid.shape != question_states.shape[:2] or valid.dtype != torch.bool
                or patches.shape != (question_states.shape[0], PATCH_COUNT, 768)):
            raise ValueError('Expected question[B,L,768], bool valid[B,L], original patches[B,576,768]')
        if question_states.dtype != torch.float32 or patches.dtype != torch.float32:
            raise TypeError('Grounded training and inference require FP32 inputs')
        question = self.q_proj(question_states)
        visual = self.v_proj(patches) + self.coord_proj(self.patch_coordinates).unsqueeze(0)
        question, visual, attention = self.blocks[0](question, visual, valid, return_attention=True)
        question, _, _ = self.blocks[1](question, visual, valid, return_attention=False)
        return self.classifier(masked_mean(question, valid)), attention
