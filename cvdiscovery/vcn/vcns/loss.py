#!/usr/bin/env python3
import torch


@torch.compile
def JAB(q_0, q_t, weights):
    L = torch.sum(weights * torch.square(q_0 - q_t))
    return L / torch.sum(weights)


@torch.compile
def loss_vcns(model, data):
    data_0, data_t, weights, label_0, label_t, value_a_0, value_b_0, value_a_t, value_b_t = data
    output_0 = model(data_0)
    output_t = model(data_t)
    # if x(0) \in A, l(0) = 0, then q(0) = value_a_0, otherwise q(0) = output_0
    q_0 = torch.where(label_0 == 0, input=value_a_0, other=output_0)
    # if x(0) \in B, l(0) = 1, then q(0) = value_b_0, otherwise q(0) = output_0
    q_0 = torch.where(label_0 == 1, input=value_b_0, other=q_0)
    # the same to x(t)
    q_t = torch.where(label_t == 0, input=value_a_t, other=output_t)
    q_t = torch.where(label_t == 1, input=value_b_t, other=q_t)
    loss = JAB(q_0, q_t, weights)
    return loss
