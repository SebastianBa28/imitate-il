"""AINA's policy network, copied from the official repo (github.com/facebookresearch/AINA, commit 8ed2604).

Copied word for word, only glued into one file:
  aina/learning/networks/gpt.py               GPT (nanoGPT), lines 1-261
  aina/learning/vector_neurons/vn_layers.py   EPS, VNLinear, VNLeakyReLU
  aina/learning/vector_neurons/vn_mlp.py      VNMLP
  aina/learning/networks/policy_head.py       DeterministicHead
  aina/learning/vector_neurons/vn_pp_learner.py  _init_models + forward  -> AinaPolicy at the bottom

Only changes (marked CHANGED): a position code option "hand<N>" for our N hand points (AINA: 5 fingertips;
we use 3: wrist, index knuckle, pinky knuckle), a grasp head on the hand tokens (30 grasp-flag logits, one per
future step), an optional done head of the same shape (is the task over at that step), an optional grasp-state
input (a learned vector for hand open / closed / unknown now, added to the hand tokens before the transformer),
an optional object label (a learned vector per object, e.g. cube / box, added to each object
point's token before the transformer; AINA's object tokens carry no label), and `utils` below, which only the unused predict_distribution=True branches of DeterministicHead need.
AINA is CC-BY-NC licensed (Meta Platforms, Inc. and affiliates); nanoGPT part MIT (Andrej Karpathy).
"""
# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
An adaptation of Andrej Karpathy's nanoGPT implementation in PyTorch.
Original source: https://github.com/karpathy/nanoGPT

Original License:
MIT License

Copyright (c) 2022 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Original comments:
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


# @torch.jit.script # good to enable when not using torch.compile, disable when using (our default)
def new_gelu(x):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    return (
        0.5
        * x
        * (
            1.0
            + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0)))
        )
    )


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer(
            "bias",
            # torch.ones(1, 1, config.block_size, config.block_size),
            (
                torch.tril(torch.ones(config.block_size, config.block_size)).view(
                    1, 1, config.block_size, config.block_size
                )
                if config.causal
                else torch.ones(1, 1, config.block_size, config.block_size)
            ),
        )
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        (
            B,
            T,
            C,
        ) = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = (
            y.transpose(1, 2).contiguous().view(B, T, C)
        )  # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = new_gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    input_dim: int = 256
    output_dim: int = 256
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.1
    causal: bool = False
    use_position_encoding: bool = False
    position_encoding_type: str = (
        "fingertips"  # 5 for fingertips 6 for grasp + fingertips
    )


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.input_dim is not None
        assert config.output_dim is not None
        assert config.block_size is not None
        self.config = config

        # Set the position encoding size based on the position encoding type
        if config.position_encoding_type == "fingertips":
            self.position_encoding_size = 5
        elif config.position_encoding_type == "grasp_and_fingertips":
            self.position_encoding_size = 6
        elif config.position_encoding_type.startswith("hand"):  # CHANGED (imitate_aria): "hand<N>", our N hand points
            self.position_encoding_size = int(config.position_encoding_type[4:])
        else:
            self.position_encoding_size = config.block_size

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Linear(config.input_dim, config.n_embd),
                wpe=(
                    nn.Embedding(self.position_encoding_size, config.n_embd)
                    if config.use_position_encoding
                    else None
                ),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.output_dim, bias=False)
        # init all weights, and apply a special scaled init to the residual projections, per GPT-2 paper
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

        # report number of parameters
        n_params = sum(p.numel() for p in self.parameters())
        print("number of parameters in GPT: %.2fM" % (n_params / 1e6,))

    def forward(self, input, targets=None):
        device = input.device
        b, t, d = input.size()
        assert (
            t <= self.config.block_size
        ), f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        # shape (1, t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(
            input
        )  # token embeddings of shape (b, t, n_embd)
        if self.config.use_position_encoding:
            if (
                self.config.position_encoding_type == "fingertips"
                or self.config.position_encoding_type == "grasp_and_fingertips"
                or self.config.position_encoding_type.startswith("hand")  # CHANGED (imitate_aria)
            ):  # either fingertips or grasp_and_fingertips
                pos = torch.arange(
                    0, self.position_encoding_size, dtype=torch.long, device=device
                ).unsqueeze(0)
                pos_emb = torch.zeros(
                    1, tok_emb.shape[1], tok_emb.shape[2], device=device
                )
                # breakpoint()
                pos_emb[:, -self.position_encoding_size :, :] = self.transformer.wpe(
                    pos
                )
            else:
                pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)
                pos_emb = self.transformer.wpe(
                    pos
                )  # position embeddings of shape (1, t, n_embd)
        else:
            pos_emb = torch.zeros(1, tok_emb.shape[1], tok_emb.shape[2], device=device)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)



from typing import Callable, List, Optional  # from vn_mlp.py's imports

# ===================== aina/learning/vector_neurons/vn_layers.py =====================
# Copyright (c) Meta Platforms, Inc. and affiliates.

EPS = 1e-6


class VNLinear(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(VNLinear, self).__init__()
        self.map_to_feat = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x):
        """
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        """
        x_out = self.map_to_feat(x.transpose(1, -1)).transpose(1, -1)
        return x_out


class VNLeakyReLU(nn.Module):
    def __init__(self, in_channels, share_nonlinearity=False, negative_slope=0.2):
        super(VNLeakyReLU, self).__init__()
        if share_nonlinearity == True:
            self.map_to_dir = nn.Linear(in_channels, 1, bias=False)
        else:
            self.map_to_dir = nn.Linear(in_channels, in_channels, bias=False)
        self.negative_slope = negative_slope

    def forward(self, x):
        """
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        """
        d = self.map_to_dir(x.transpose(1, -1)).transpose(1, -1)
        dotprod = (x * d).sum(2, keepdim=True)
        mask = (dotprod >= 0).float()
        d_norm_sq = (d * d).sum(2, keepdim=True)
        x_out = self.negative_slope * x + (1 - self.negative_slope) * (
            mask * x + (1 - mask) * (x - (dotprod / (d_norm_sq + EPS)) * d)
        )
        return x_out


class VNMLP(torch.nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: List[int],
        dropout: float = 0.0,
        negative_slope: float = 0.2,
    ):
        layers = []
        in_dim = in_channels
        for hidden_dim in hidden_channels[:-1]:
            layers.append(VNLinear(in_dim, hidden_dim))
            layers.append(
                VNLeakyReLU(in_channels=hidden_dim, negative_slope=negative_slope)
            )
            layers.append(torch.nn.Dropout(dropout))
            in_dim = hidden_dim

        layers.append(VNLinear(in_dim, hidden_channels[-1]))
        layers.append(torch.nn.Dropout(dropout))

        super().__init__(*layers)


# ===================== aina/learning/networks/policy_head.py =====================
# Copyright (c) Meta Platforms, Inc. and affiliates.


class utils:  # CHANGED (imitate_aria): stands in for aina.utils.model_utils, only used when predict_distribution=True
    Normal = None
    TruncatedNormal = None


######################################### Deterministic Head #########################################
class DeterministicHead(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        hidden_size=1024,
        num_layers=2,
        action_squash=False,
        loss_coef=1.0,
        loss_reduction="sum",
        predict_distribution=True,
    ):
        super().__init__()
        self.loss_coef = loss_coef

        sizes = [input_size] + [hidden_size] * num_layers + [output_size]
        layers = []
        for i in range(num_layers):
            layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.ReLU()]
        layers += [nn.Linear(sizes[-2], sizes[-1])]

        if action_squash:
            layers += [nn.Tanh()]

        self.net = nn.Sequential(*layers)
        self.mse_loss = torch.nn.MSELoss(reduction=loss_reduction)
        self.predict_distribution = predict_distribution

    def forward(self, x, stddev=None, ret_action_value=False, **kwargs):
        if self.predict_distribution:
            mu = self.net(x)
            std = stddev if stddev is not None else 0.1
            std = torch.ones_like(mu) * std
            dist = utils.Normal(mu, std)
            if ret_action_value:
                return dist.mean
            else:
                return dist
        else:
            return self.net(x)

    def loss_fn(self, pred, target, mask=None, reduction="mean", **kwargs):
        if self.predict_distribution:
            log_probs = pred.log_prob(target)
            if mask is not None:
                log_probs = log_probs * mask / mask.mean()
            loss = -log_probs

            if reduction == "mean":
                loss = loss.mean() * self.loss_coef
            elif reduction == "none":
                loss = loss * self.loss_coef
            elif reduction == "sum":
                loss = loss.sum() * self.loss_coef
            else:
                raise NotImplementedError

            return loss

        if mask is not None:
            pred = pred * mask
            target = target * mask

        return self.mse_loss(pred, target) * self.loss_coef

    def pred_loss_fn(self, pred, target, mask=None, reduction="mean", **kwargs):
        if self.predict_distribution:
            dist = utils.TruncatedNormal(pred, 0.1)
            log_probs = dist.log_prob(target)
            loss = -log_probs

            if reduction == "mean":
                loss = loss.mean() * self.loss_coef
            elif reduction == "none":
                loss = loss * self.loss_coef
            elif reduction == "sum":
                loss = loss.sum() * self.loss_coef
            else:
                raise NotImplementedError

            return loss

        if mask is not None:
            dist = dist * mask
            target = target * mask
        return self.mse_loss(pred, target) * self.loss_coef


# ===================== aina/learning/vector_neurons/vn_pp_learner.py =====================
# Copyright (c) Meta Platforms, Inc. and affiliates.
# VNPPLearner._init_models and .forward as one nn.Module, with the numbers from AINA's cfgs/train.yaml
# and cfgs/dataset/sequential_points.yaml filled in (their cfg.* names in the comments).

OBS_HORIZON = 10        # dataset.obs_horizon
PRED_HORIZON = 30       # dataset.pred_horizon
NUM_OBJECT_POINTS = 500  # dataset.num_object_points
GRASP_OPEN, GRASP_CLOSED, GRASP_UNKNOWN = 0, 1, 2   # CHANGED: forward's grasp_state values
N_HAND = 3              # task.action_dim / 3 (AINA: 15 / 3 = 5 fingertips). CHANGED: wrist, index / pinky knuckle


class AinaPolicy(nn.Module):
    def __init__(self, object_ids=None, grasp_input=False, done_head=False):
        """object_ids (CHANGED, optional): (NUM_OBJECT_POINTS,) ints, which object each object token belongs to
        (load_dataset.OBJECT_ID: 0 cube, 1 box). None: no object labels, as in AINA.
        grasp_input (CHANGED): the model is also told whether the hand is closed now (forward's grasp_state).
        done_head (CHANGED): a second flag head, the probability that the task is over at each future step."""
        super().__init__()
        self.encoder = VNMLP(
            in_channels=OBS_HORIZON,
            hidden_channels=[64, 64],           # learner.encoder.repr_dim
            dropout=0.0,                        # learner.encoder.dropout
        )

        self.policy = GPT(
            GPTConfig(
                block_size=NUM_OBJECT_POINTS + 21,
                input_dim=64 * 3,  # With VNMLP, we'll flatten the 3 embeddings per point into a single embedding
                output_dim=512,                 # learner.policy.output_dim
                n_layer=4,                      # learner.policy.n_layer
                n_head=2,                       # learner.policy.n_head
                n_embd=512,                     # learner.policy.output_dim
                dropout=0.1,                    # learner.policy.dropout
                use_position_encoding=True,     # learner.policy.use_position_encoding
                position_encoding_type=f"hand{N_HAND}",  # CHANGED (imitate_aria): AINA "fingertips" (5 tokens)
            )
        )

        self.head = DeterministicHead(
            input_size=512,
            output_size=3 * PRED_HORIZON,  # This will predict next states of all the points
            hidden_size=256,                    # learner.head.hidden_dim
            num_layers=2,                       # learner.head.num_layers
            action_squash=False,                # learner.head.action_squash
            loss_coef=1.0,                      # learner.head.loss_coef
            loss_reduction="sum",
            predict_distribution=False,         # learner.predict_distribution
        )

        # CHANGED (imitate_aria): grasp flag head, not in AINA. Mean of the hand tokens' features ->
        # one logit per future step (sigmoid -> probability that the hand is closed then).
        self.grasp_head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, PRED_HORIZON))

        # CHANGED (imitate_aria): object labels, not in AINA. One learned vector per object, the size of a token
        # (64 * 3), added to that object's tokens; small init like GPT's position code (std 0.02).
        # CHANGED (imitate_aria): the hand's grasp state now, not in AINA. One learned vector per state
        # (GRASP_OPEN, GRASP_CLOSED, GRASP_UNKNOWN), the size of a token, added to the hand tokens.
        self.grasp_emb = None
        if grasp_input:
            self.grasp_emb = nn.Embedding(3, 64 * 3)
            torch.nn.init.normal_(self.grasp_emb.weight, mean=0.0, std=0.02)

        # CHANGED (imitate_aria): done flag head, not in AINA; same shape and input as the grasp head.
        self.done_head = None
        if done_head:
            self.done_head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, PRED_HORIZON))

        self.object_emb = None
        if object_ids is not None:
            ids = torch.as_tensor(object_ids, dtype=torch.long)
            assert ids.shape == (NUM_OBJECT_POINTS,), ids.shape
            self.register_buffer("object_ids", ids)
            self.object_emb = nn.Embedding(int(ids.max()) + 1, 64 * 3)
            torch.nn.init.normal_(self.object_emb.weight, mean=0.0, std=0.02)

    def forward(self, input_data, stddev=None, target=None, grasp_state=None):
        # CHANGED (imitate_aria): grasp_state (B,) ints, GRASP_OPEN / GRASP_CLOSED / GRASP_UNKNOWN (None: unknown
        # for all); only used with grasp_input. Returns (tokens, grasp logits, done logits or None).

        # Project each point to a "token"
        # input_data: B, obs_horizon, num_total_points, 3
        batch_size, obs_horizon, num_total_points, _ = input_data.shape

        # Use of the VN Encoder will be different from how it was used in the point policy
        # VNMLP expects the input to be (B, obs_horizon, 3, N) # obs_horizon will be considered to be the feature dimension
        # because we're "flattening" the history
        input_rearranged = input_data.permute(0, 1, 3, 2)  # (B, obs_horizon, 3, N)

        # Input it to the VNMLP
        vn_repr_tokens = self.encoder(input_rearranged)
        # Now the output will be (B, repr_dim, 3, N)
        repr_dim = vn_repr_tokens.shape[1]
        vn_repr_tokens = vn_repr_tokens.reshape(
            batch_size, repr_dim * 3, num_total_points
        )  # (B, repr_dim * 3, N)
        vn_repr_tokens = vn_repr_tokens.permute(0, 2, 1)  # (B, N, repr_dim * 3)

        if self.object_emb is not None:  # CHANGED (imitate_aria): label the object tokens (the first NUM_OBJECT_POINTS)
            label = torch.zeros_like(vn_repr_tokens[:1])
            label[:, :NUM_OBJECT_POINTS] = self.object_emb(self.object_ids)
            vn_repr_tokens = vn_repr_tokens + label

        if self.grasp_emb is not None:  # CHANGED (imitate_aria): tell the hand tokens (the last N_HAND) the grasp state
            if grasp_state is None:
                grasp_state = torch.full((batch_size,), GRASP_UNKNOWN, device=input_data.device)
            state = torch.zeros_like(vn_repr_tokens)
            state[:, -N_HAND:] = self.grasp_emb(grasp_state.long())[:, None]
            vn_repr_tokens = vn_repr_tokens + state

        # Input it to the policy
        features = self.policy(vn_repr_tokens)  # (B, N, out_features)

        # Input to the head
        pred_action = self.head(
            features,
            stddev,
            **{
                "action_seq": target if target is not None else None,
            },  # NOTE: This action_seq is only used for the diffusion head
        )

        # CHANGED (imitate_aria): also the grasp logits (B, PRED_HORIZON), from the hand tokens (the last N_HAND)
        hand_features = features[:, -N_HAND:].mean(dim=1)
        grasp_logits = self.grasp_head(hand_features)
        done_logits = None if self.done_head is None else self.done_head(hand_features)
        return pred_action, grasp_logits, done_logits

    def predict_action(self, input_data, grasp_state=None):
        """From PointPolicy.predict_action: (B, 10, 500 + N_HAND, 3) -> future hand points (B, 30, N_HAND, 3)
        and (CHANGED) the grasp and done probabilities of each future step, (B, 30) each (done: None without
        the head)."""
        pred_action, grasp_logits, done_logits = self.forward(input_data, stddev=None, grasp_state=grasp_state)
        future_hand_points = pred_action[:, -N_HAND:, :].view(-1, N_HAND, PRED_HORIZON, 3)
        return (future_hand_points.permute(0, 2, 1, 3), torch.sigmoid(grasp_logits),
                None if done_logits is None else torch.sigmoid(done_logits))
