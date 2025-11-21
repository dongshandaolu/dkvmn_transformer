import torch
import torch.nn as nn
from transformer_memory import DKVMN
import numpy as np
import utils as utils


class EncoderLayer(nn.Module):
    """
    Transformer encoder layer with time-aware attention
    """
    def __init__(self, d_model, n_head, dim_fw=2048, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=0.1)
        self.l1 = nn.Linear(d_model, dim_fw)
        self.dropout = nn.Dropout(dropout)
        self.l2 = nn.Linear(dim_fw, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        src2 = self.attn(src, src, src, attn_mask=src_mask,
                         key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        src2 = self.l2(self.dropout(self.activation(self.l1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class TimeAwareTransformer(nn.Module):
    """
    with time interval encoding
    """
    def __init__(self, d_model, n_head, num_layers, dim_fw=2048, dropout=0.1):
        super(TimeAwareTransformer, self).__init__()
        self.d_model = d_model
        self.time_embed = nn.Linear(1, d_model)

        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_head, dim_fw, dropout)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, time_intervals, padding_mask=None):
        time_emb = self.time_embed(time_intervals.unsqueeze(-1))
        x = x + time_emb
        x = x.transpose(0, 1)   # (seq_len, batch_size, d_model)
        # attention mask
        if padding_mask is not None:
            src_key_padding_mask = padding_mask
        else:
            src_key_padding_mask = None

        for layer in self.layers:
            x = layer(x, src_key_padding_mask=src_key_padding_mask)

        return x.transpose(0, 1)    # (batch_size, seq_len, d_model)


class DKVMNTransformer(nn.Module):
    def __init__(self, n_question, batch_size, q_embed_dim, qa_embed_dim,
                 memory_size, memory_key_state_dim, memory_value_state_dim,
                 final_fc_dim, transformer_dim=256, n_head=8, num_layers=3,
                 use_irt_features=False, use_time_intervals=False, student_num=None):
        super(DKVMNTransformer, self).__init__()
        self.n_question = n_question
        self.batch_size = batch_size
        self.q_embed_dim = q_embed_dim
        self.qa_embed_dim = qa_embed_dim
        self.memory_size = memory_size
        self.memory_key_state_dim = transformer_dim
        self.memory_value_state_dim = memory_value_state_dim
        self.final_fc_dim = final_fc_dim
        self.use_irt_features = use_irt_features
        self.use_time_intervals = use_time_intervals
        self.student_num = student_num

        self.q_embed = nn.Embedding(self.n_question + 1, self.q_embed_dim, padding_idx=0)
        self.qa_embed = nn.Embedding(2 * self.n_question + 1, self.qa_embed_dim, padding_idx=0)

        self.write_proj = nn.Linear(transformer_dim, memory_value_state_dim)
        nn.init.kaiming_normal_(self.write_proj.weight)
        nn.init.constant_(self.write_proj.bias, 0)

        self.transformer = TimeAwareTransformer(
            d_model=transformer_dim,
            n_head=n_head,
            num_layers=num_layers
        )

        fusion_input_dim = q_embed_dim + qa_embed_dim
        if use_irt_features:
            fusion_input_dim += 2 * (q_embed_dim // 4)
        self.feature_fusion = nn.Linear(fusion_input_dim, transformer_dim)

        self.init_memory_key = nn.Parameter(torch.randn(self.memory_size, self.memory_key_state_dim))
        nn.init.kaiming_normal_(self.init_memory_key)
        self.init_memory_value = nn.Parameter(torch.randn(self.memory_size, self.memory_value_state_dim))
        nn.init.kaiming_normal_(self.init_memory_value)

        self.mem = DKVMN(
            memory_size=self.memory_size,
            memory_key_state_dim=self.memory_key_state_dim,
            memory_value_state_dim=self.memory_value_state_dim,
            init_memory_key=self.init_memory_key,
            concept_gate_dim=transformer_dim,
            control_dim=transformer_dim
        )

        predictor_input_dim = memory_value_state_dim + transformer_dim
        self.read_embed_linear = nn.Linear(predictor_input_dim, self.final_fc_dim, bias=True)
        self.predict_linear = nn.Linear(self.final_fc_dim, 1, bias=True)

        if use_irt_features:
            self.diff_embed = nn.Linear(1, q_embed_dim // 4)
            self.disc_embed = nn.Linear(1, q_embed_dim // 4)

        self.dropout = nn.Dropout(0.1)

    def init_params(self):
        nn.init.kaiming_normal_(self.predict_linear.weight)
        nn.init.kaiming_normal_(self.read_embed_linear.weight)
        nn.init.kaiming_normal_(self.feature_fusion.weight)
        nn.init.constant_(self.read_embed_linear.bias, 0)
        nn.init.constant_(self.predict_linear.bias, 0)
        nn.init.constant_(self.feature_fusion.bias, 0)

    def init_embeddings(self):
        nn.init.kaiming_normal_(self.q_embed.weight)
        nn.init.kaiming_normal_(self.qa_embed.weight)

    def _create_padding_mask(self, q_data):
        return (q_data == 0)

    def forward(self, q_data, qa_data, target, time_data=None, diff_data=None, disc_data=None, student_id=None):
        batch_size = q_data.shape[0]
        seqlen = q_data.shape[1]

        memory_value = nn.Parameter(
            torch.cat([self.init_memory_value.unsqueeze(0) for _ in range(batch_size)], 0).data
        )
        self.mem.init_value_memory(memory_value)

        q_embed_data = self.q_embed(q_data)
        qa_embed_data = self.qa_embed(qa_data)
        input_features = [q_embed_data, qa_embed_data]

        if self.use_irt_features and diff_data is not None and disc_data is not None:
            diff_embed = self.diff_embed(diff_data.unsqueeze(-1))
            disc_embed = self.disc_embed(disc_data.unsqueeze(-1))
            input_features.extend([diff_embed, disc_embed])

        fused_input = torch.cat(input_features, dim=-1)
        transformer_input = self.feature_fusion(fused_input)

        padding_mask = self._create_padding_mask(q_data)

        if self.use_time_intervals and time_data is not None:
            transformer_output = self.transformer(transformer_input, time_data, padding_mask)
        else:
            time_zeros = torch.zeros_like(q_data, dtype=torch.float32)
            transformer_output = self.transformer(transformer_input, time_zeros, padding_mask)

        slice_q_data = torch.chunk(q_data, seqlen, 1)
        slice_transformer_output = torch.chunk(transformer_output, seqlen, 1)

        value_read_content_l = []
        predict_logs = []

        for i in range(seqlen):
            # get current transformer output as enhanced control input
            current_transformer_out = slice_transformer_output[i].squeeze(1)
            write_control = self.write_proj(current_transformer_out)
            correlation_weight = self.mem.attention(
                control_input=current_transformer_out,
                concept_context=current_transformer_out
            )
            if_memory_write = slice_q_data[i].squeeze(1).ge(1)
            if_memory_write = utils.varible(torch.FloatTensor(if_memory_write.data.tolist()), 1)

            read_content = self.mem.read(correlation_weight)
            value_read_content_l.append(read_content)

            new_memory_value = self.mem.write(correlation_weight, current_transformer_out, if_memory_write)

        all_read_value_content = torch.stack(value_read_content_l, dim=1)

        predict_input = torch.cat([all_read_value_content, transformer_output], dim=2)
        predict_input_flat = predict_input.contiguous().view(batch_size * seqlen, -1)

        read_content_embed = torch.tanh(self.read_embed_linear(predict_input_flat))
        read_content_embed = self.dropout(read_content_embed)
        pred = self.predict_linear(read_content_embed)

        target_1d = target.view(-1, 1)
        mask = target_1d.ge(0)
        pred_1d = pred.view(-1, 1)

        filtered_pred = torch.masked_select(pred_1d, mask)
        filtered_target = torch.masked_select(target_1d, mask)

        loss = torch.nn.functional.binary_cross_entropy_with_logits(filtered_pred, filtered_target)

        return loss, torch.sigmoid(filtered_pred), filtered_target

