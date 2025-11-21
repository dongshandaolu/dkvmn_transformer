import torch
from torch import nn
import numpy as np


class DKVMNHeadGroup(nn.Module):
    def __init__(self, memory_size, memory_state_dim, is_write, control_dim=None):
        super(DKVMNHeadGroup, self).__init__()
        self.memory_size = memory_size
        self.memory_state_dim = memory_state_dim
        self.is_write = is_write
        self.control_dim = control_dim if control_dim is not None else memory_state_dim

        if self.is_write:
            self.erase = nn.Linear(self.control_dim, self.memory_state_dim, bias=True)
            self.add = nn.Linear(self.control_dim, self.memory_state_dim, bias=True)
            self.write_gate = nn.Linear(self.control_dim, 1, bias=True)
            nn.init.kaiming_normal_(self.erase.weight)
            nn.init.kaiming_normal_(self.add.weight)
            nn.init.kaiming_normal_(self.write_gate.weight)
            nn.init.constant_(self.erase.bias, 0)
            nn.init.constant_(self.add.bias, 0)
            nn.init.constant_(self.write_gate.bias, 0)

    def addressing(self, control_input, memory):
        """
        Enhanced addressing with top-k suppor
        :param control_input: 输入控制信号
        :param memory:
        :return:
        """
        similarity_score = torch.matmul(control_input, torch.t(memory))
        correlation_weight = torch.softmax(similarity_score, dim=1)
        return correlation_weight

    def read(self, memory, control_input=None, read_weight=None, top_k=None):
        if read_weight is None:
            read_weight = self.addressing(control_input=control_input, memory=memory)

        if top_k is not None and top_k < self.memory_size:
            top_k_weights, top_k_indices = torch.topk(read_weight, top_k, dim=1)            # [batch, top_k]
            top_k_weights = torch.softmax(top_k_weights, dim=1)                             # [batch, top_k]

            batch_size = memory.size(0)
            expanded_indices = top_k_indices.unsqueeze(-1).expand(-1, -1, self.memory_state_dim)
            selected_memory = torch.gather(memory, dim=1, index=expanded_indices)               # [batch, top_k, dim]
            read_content = torch.bmm(top_k_weights.unsqueeze(1), selected_memory).squeeze(1)    # [batch, dim]
        else:
            read_weight = read_weight.view(-1, 1)
            memory = memory.view(-1, self.memory_state_dim)
            rc = torch.mul(read_weight, memory)
            read_content = rc.view(-1, self.memory_size, self.memory_state_dim).sum(dim=1)

        return read_content  # [batch, memory_state_dim]

    def write(self, control_input, memory, write_weight=None):
        """
        write with gating mechanism
        :param control_input:
        :param memory:
        :param write_weight:
        :return:
        """
        assert self.is_write

        if write_weight is None:
            write_weight = self.addressing(control_input=control_input, memory=memory)

        # write gate control
        write_gate = torch.sigmoid(self.write_gate(control_input))
        write_weight = write_weight * write_gate

        erase_signal = torch.sigmoid(self.erase(control_input))
        add_signal = torch.sigmoid(self.add(control_input))

        erase_reshape = erase_signal.view(-1, 1, self.memory_state_dim)
        add_reshape = add_signal.view(-1, 1, self.memory_state_dim)
        write_weight_reshape = write_weight.view(-1, self.memory_size, 1)

        erase_mult = torch.mul(erase_reshape, write_weight_reshape)
        add_mul = torch.mul(add_reshape, write_weight_reshape)

        new_memory = memory * (1 - erase_mult) + add_mul

        return new_memory


class DKVMN(nn.Module):
    def __init__(self, memory_size, memory_key_state_dim, memory_value_state_dim,
                 init_memory_key, concept_gate_dim=None, control_dim=None):
        """
        :param memory_size:             scalar
        :param memory_key_state_dim:    scalar
        :param memory_value_state_dim:  scalar
        :param init_memory_key:         Shape (memory_size, memory_value_state_dim)
        :param concept_gate_dim:        Shape (concept_gate_dim, memory_size)
        :param init_memory_value:       Shape (batch_size, memory_size, memory_value_state_dim)
        """
        super(DKVMN, self).__init__()
        self.memory_size = memory_size
        self.memory_key_state_dim = memory_key_state_dim
        self.memory_value_state_dim = memory_value_state_dim
        self.control_dim = control_dim

        # concept gating for knowledge component selection
        if concept_gate_dim is not None:
            self.concept_gate = nn.Linear(concept_gate_dim, memory_size)
            nn.init.kaiming_normal_(self.concept_gate.weight)
            nn.init.constant_(self.concept_gate.bias, 0)
        else:
            self.concept_gate = None

        self.key_head = DKVMNHeadGroup(
            memory_size=self.memory_size,
            memory_state_dim=self.memory_key_state_dim,
            is_write=False
        )
        self.value_head = DKVMNHeadGroup(
            memory_size=self.memory_size,
            memory_state_dim=self.memory_value_state_dim,
            is_write=True,
            control_dim=self.control_dim
        )

        self.memory_key = init_memory_key
        self.memory_value = None

    def init_value_memory(self, memory_value):
        self.memory_value = memory_value

    def attention(self, control_input, concept_context=None):
        """
        concept gating plus
        :param control_input:
        :param concept_context:
        :return:
        """
        correlation_weight = self.key_head.addressing(
            control_input=control_input,
            memory=self.memory_key
        )
        # check concept gating is available
        if self.concept_gate is not None and concept_context is not None:
            concept_gate_weights = torch.sigmoid(self.concept_gate(concept_context))
            correlation_weight = correlation_weight * concept_gate_weights
            correlation_weight = correlation_weight / (correlation_weight.sum(dim=1, keepdim=True) + 1e-8)

        return correlation_weight

    def read(self, read_weight, top_k=None):
        read_content = self.value_head.read(
            memory=self.memory_value,
            read_weight=read_weight,
            top_k=top_k
        )
        return read_content

    def write(self, write_weight, control_input, if_write_memory):
        memory_value = self.value_head.write(
            control_input=control_input,
            memory=self.memory_value,
            write_weight=write_weight
        )

        if if_write_memory.any():
            self.memory_value = nn.Parameter(memory_value.data)

        return self.memory_value
