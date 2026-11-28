"""Core model implementation of TF-AICM.

This file contains the forecasting model architecture, including the temporal-query
interaction backbone, the Time-Frequency Interaction Utility Estimator (TF-IUE),
and the Time-Frequency-Guided Dual-Level Interaction Calibration module (TF-DIC).

The ADFT training objective and the full experimental pipeline are not implemented
in this model file.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """TF-AICM forecasting model.

    Args:
        configs: Configuration object containing the required model settings.

    Input to ``forward``:
        x: Tensor with shape [batch_size, input_length, num_variables].
        cycle_index: Integer tensor with one cycle position per sample.

    Output:
        Forecast tensor with shape [batch_size, pred_length, num_variables].
    """

    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.model_type = getattr(configs, "model_type", None)
        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.use_revin = configs.use_revin

        self.use_tq = True
        self.channel_aggre = True

        # =====================================================
        # TF-AICM hyperparameters
        # Values are read from the configuration object. Optional
        # parameters and their defaults are documented in README.md.
        # =====================================================
        self.max_utility_scale = getattr(configs, "max_utility_scale", 0.2)
        init_utility_scale = getattr(configs, "init_utility_scale", 0.06)

        init_utility_scale = max(
            1e-4,
            min(init_utility_scale, self.max_utility_scale - 1e-4)
        )

        scale_alpha_init = math.log(
            init_utility_scale / (self.max_utility_scale - init_utility_scale)
        )

        self.utility_scale_alpha = nn.Parameter(
            torch.tensor(scale_alpha_init, dtype=torch.float32)
        )

        self.utility_hidden = getattr(configs, "utility_hidden", 24)
        self.utility_dropout = getattr(configs, "utility_dropout", 0.05)
        self.freq_top_k = getattr(configs, "freq_top_k", 5)
        self.aicm_heads = getattr(configs, "aicm_heads", 4)

        if self.seq_len % self.aicm_heads != 0:
            self.aicm_heads = 1

        self.attn_dropout = getattr(configs, "tq_attn_dropout", 0.5)

        # =====================================================
        # Module 1: Temporal Query
        # =====================================================
        if self.use_tq:
            self.temporalQuery = nn.Parameter(
                torch.zeros(self.cycle_len, self.enc_in),
                requires_grad=True
            )

        # =====================================================
        # Module 2: TQ-MHA
        # =====================================================
        if self.channel_aggre:
            self.channelAggregator = nn.MultiheadAttention(
                embed_dim=self.seq_len,
                num_heads=self.aicm_heads,
                batch_first=True,
                dropout=self.attn_dropout
            )

        # =====================================================
        # Module 3: Temporal MLP Backbone
        # =====================================================
        self.input_proj = nn.Linear(self.seq_len, self.d_model)

        self.model = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )

        self.output_proj = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.pred_len)
        )

        # =====================================================
        # Module 4: TF-IUE
        # Time-Frequency Interaction Utility Estimator
        # =====================================================
        self.x_time_proj = nn.Linear(self.seq_len, self.utility_hidden)
        self.cd_time_proj = nn.Linear(self.seq_len, self.utility_hidden)

        self.time_stat_dim = 7
        self.time_feature_dim = self.utility_hidden * 2 + self.time_stat_dim
        self.time_norm = nn.LayerNorm(self.time_feature_dim)

        self.freq_cue_dim = 7

        self.freq_proj = nn.Sequential(
            nn.Linear(self.freq_cue_dim, self.utility_hidden),
            nn.GELU(),
            nn.Linear(self.utility_hidden, self.utility_hidden),
            nn.GELU(),
        )

        self.freq_norm = nn.LayerNorm(self.utility_hidden)

        self.utility_feature_dim = self.time_feature_dim + self.utility_hidden
        self.utility_norm = nn.LayerNorm(self.utility_feature_dim)

        # =====================================================
        # Module 5: TF-DIC
        # Time-Frequency-Guided Dual-Level Interaction Calibration
        # =====================================================
        self.channel_utility_gate = nn.Sequential(
            nn.Linear(self.utility_feature_dim, self.utility_hidden),
            nn.GELU(),
            nn.Dropout(self.utility_dropout),
            nn.Linear(self.utility_hidden, 1)
        )

        self.sample_utility_gate = nn.Sequential(
            nn.Linear(self.utility_feature_dim, self.utility_hidden),
            nn.GELU(),
            nn.Dropout(self.utility_dropout),
            nn.Linear(self.utility_hidden, 1)
        )

        self._init_tf_aicm_parameters()

    def _init_tf_aicm_parameters(self):
        nn.init.normal_(self.channel_utility_gate[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.channel_utility_gate[-1].bias)

        nn.init.normal_(self.sample_utility_gate[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.sample_utility_gate[-1].bias)

    def _get_time_utility_feature(self, x_stat, cd_stat):
        x_feat = F.gelu(self.x_time_proj(x_stat))
        cd_feat = F.gelu(self.cd_time_proj(cd_stat))

        x_mean = x_stat.mean(dim=-1, keepdim=True)

        x_std = torch.sqrt(
            torch.var(
                x_stat,
                dim=-1,
                keepdim=True,
                unbiased=False
            ) + 1e-5
        )

        cd_mean = cd_stat.mean(dim=-1, keepdim=True)

        cd_std = torch.sqrt(
            torch.var(
                cd_stat,
                dim=-1,
                keepdim=True,
                unbiased=False
            ) + 1e-5
        )

        abs_gap = torch.abs(x_stat - cd_stat).mean(
            dim=-1,
            keepdim=True
        )

        cos_score = F.cosine_similarity(
            x_stat,
            cd_stat,
            dim=-1,
            eps=1e-8
        ).unsqueeze(-1)

        x_energy = x_stat.pow(2).mean(dim=-1, keepdim=True)
        cd_energy = cd_stat.pow(2).mean(dim=-1, keepdim=True)

        energy_ratio = torch.log1p(cd_energy) / (
            torch.log1p(x_energy) + 1e-5
        )

        time_stat = torch.cat(
            [
                x_mean,
                x_std,
                cd_mean,
                cd_std,
                abs_gap,
                cos_score,
                energy_ratio,
            ],
            dim=-1
        )

        time_feature = torch.cat(
            [
                x_feat,
                cd_feat,
                time_stat,
            ],
            dim=-1
        )

        time_feature = self.time_norm(time_feature)

        return time_feature

    def _get_frequency_utility_cues(self, x_stat, cd_stat):
        x_fft = torch.fft.rfft(x_stat.float(), dim=-1, norm="ortho")
        cd_fft = torch.fft.rfft(cd_stat.float(), dim=-1, norm="ortho")

        x_amp = torch.abs(x_fft)
        cd_amp = torch.abs(cd_fft)

        if x_amp.size(-1) > 1:
            x_amp = x_amp[..., 1:]
            cd_amp = cd_amp[..., 1:]

        B, C, Freq = x_amp.shape

        if Freq == 0:
            return torch.zeros(
                B,
                C,
                self.freq_cue_dim,
                device=x_stat.device,
                dtype=x_stat.dtype
            )

        x_energy = x_amp.pow(2)
        cd_energy = cd_amp.pow(2)

        x_total = x_energy.sum(dim=-1, keepdim=True) + 1e-8
        cd_total = cd_energy.sum(dim=-1, keepdim=True) + 1e-8

        x_prob = x_energy / x_total
        cd_prob = cd_energy / cd_total

        k = min(self.freq_top_k, Freq)

        x_topk_energy = torch.topk(
            x_energy,
            k=k,
            dim=-1
        ).values.sum(dim=-1, keepdim=True)

        cd_topk_energy = torch.topk(
            cd_energy,
            k=k,
            dim=-1
        ).values.sum(dim=-1, keepdim=True)

        x_freq_concentration = x_topk_energy / x_total
        cd_freq_concentration = cd_topk_energy / cd_total

        entropy_den = math.log(max(Freq, 2))

        x_freq_entropy = -torch.sum(
            x_prob * torch.log(x_prob + 1e-8),
            dim=-1,
            keepdim=True
        ) / entropy_den

        cd_freq_entropy = -torch.sum(
            cd_prob * torch.log(cd_prob + 1e-8),
            dim=-1,
            keepdim=True
        ) / entropy_den

        spectral_cos = F.cosine_similarity(
            x_prob,
            cd_prob,
            dim=-1,
            eps=1e-8
        ).unsqueeze(-1)

        freq_gap = torch.mean(
            torch.abs(x_prob - cd_prob),
            dim=-1,
            keepdim=True
        )

        x_dom = torch.argmax(x_energy, dim=-1, keepdim=True).float()
        cd_dom = torch.argmax(cd_energy, dim=-1, keepdim=True).float()

        dom_freq_gap = torch.abs(x_dom - cd_dom) / max(1, Freq - 1)

        freq_cues = torch.cat(
            [
                x_freq_concentration,
                cd_freq_concentration,
                x_freq_entropy,
                cd_freq_entropy,
                spectral_cos,
                freq_gap,
                dom_freq_gap,
            ],
            dim=-1
        )

        return freq_cues.to(x_stat.dtype)

    def _get_frequency_utility_feature(self, x_stat, cd_stat):
        freq_cues = self._get_frequency_utility_cues(
            x_stat,
            cd_stat
        )

        freq_feature = self.freq_proj(freq_cues)
        freq_feature = self.freq_norm(freq_feature)

        return freq_feature

    def _get_tf_utility_feature(self, x_input, cd):
        x_stat = x_input.detach()
        cd_stat = cd.detach()

        time_feature = self._get_time_utility_feature(
            x_stat,
            cd_stat
        )

        freq_feature = self._get_frequency_utility_feature(
            x_stat,
            cd_stat
        )

        utility_feature = torch.cat(
            [
                time_feature,
                freq_feature,
            ],
            dim=-1
        )

        utility_feature = self.utility_norm(utility_feature)

        return utility_feature

    def forward(self, x, cycle_index):
        # x: [B, L, C]

        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(
                x,
                dim=1,
                keepdim=True,
                unbiased=False
            ) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        x_input = x.permute(0, 2, 1)

        # =====================================================
        # TQ-MHA: Generate CD
        # =====================================================
        if self.use_tq:
            gather_index = (
                cycle_index.view(-1, 1).long()
                + torch.arange(
                    self.seq_len,
                    device=cycle_index.device
                ).view(1, -1)
            ) % self.cycle_len

            query_input = self.temporalQuery[gather_index].permute(0, 2, 1)

            if self.channel_aggre:
                cd = self.channelAggregator(
                    query=query_input,
                    key=x_input,
                    value=x_input,
                    need_weights=False
                )[0]
            else:
                cd = query_input
        else:
            if self.channel_aggre:
                cd = self.channelAggregator(
                    query=x_input,
                    key=x_input,
                    value=x_input,
                    need_weights=False
                )[0]
            else:
                cd = torch.zeros_like(x_input)

        # =====================================================
        # TF-IUE
        # =====================================================
        utility_feature = self._get_tf_utility_feature(
            x_input,
            cd
        )

        # =====================================================
        # TF-DIC
        # =====================================================
        channel_gate = torch.tanh(
            self.channel_utility_gate(utility_feature)
        )

        sample_feature = utility_feature.mean(dim=1)

        sample_gate = torch.tanh(
            self.sample_utility_gate(sample_feature)
        ).unsqueeze(1)

        utility_gate = 0.5 * (channel_gate + sample_gate)

        # =====================================================
        # Adaptive interaction calibration and forecasting
        # =====================================================
        utility_scale = self.max_utility_scale * torch.sigmoid(
            self.utility_scale_alpha
        )

        fused_input = x_input + (
            1.0 + utility_scale * utility_gate
        ) * cd

        input_hidden = self.input_proj(fused_input)

        hidden = self.model(input_hidden)

        output = self.output_proj(
            hidden + input_hidden
        ).permute(0, 2, 1)

        if self.use_revin:
            output = output * torch.sqrt(seq_var) + seq_mean

        return output