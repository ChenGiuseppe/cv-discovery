#!/usr/bin/env python3
import torch

from cvdiscovery.vcn.common.custom_dataloader import MyDataLoader


@torch.compile
def generalized_eigen(A, B, eigvals_high_to_low=True):
    # see NR section 11.0.5
    # L is a lower triangular matrix from the Cholesky decomposition of B
    L = torch.linalg.cholesky(B)
    # # solve Y * L^T = A by a workaround
    # # if https://github.com/tensorflow/tensorflow/issues/55371 is solved then this can be simplified
    # Y = tf.transpose(tf.linalg.triangular_solve(L, tf.transpose(A)))
    # we don't need the above workaround in pytorch
    Y = torch.linalg.solve_triangular(L.T, A, upper=True, left=False)
    # solve L * C = Y
    C = torch.linalg.solve_triangular(L, Y, upper=False)
    # solve the equivalent eigenvalue problem
    e, v = torch.linalg.eigh(C)
    # reverse the sorting order to non-increasing
    e_rev = torch.flip(e, dims=[-1])
    v_rev = torch.flip(v, dims=[-1])
    if eigvals_high_to_low:
        e = e_rev
        v = v_rev
    # solve L^T * x = v, where x is the eigenvectors of the original problem
    v = torch.linalg.solve_triangular(L.T, v, upper=True)
    # # normalize the eigenvectors
    # v = tf.math.l2_normalize(v, axis=0)
    return e, v


@torch.compile
def mean_free(x, w):
    sum_w = torch.sum(w)
    mean = torch.sum(w * x, dim=0) / sum_w
    xp = x - mean
    return xp, mean, sum_w


@torch.compile
def correlation_matrix(x, y, w, sum_w):
    mat_C = torch.matmul(x.T, w * y) / sum_w
    return mat_C


@torch.compile
def get_correlation_matrix(output_0, output_t, delta_taus):
    X_0, center_0, sum_weight_0 = mean_free(output_0, delta_taus)
    X_t, center_t, sum_weight_t = mean_free(output_t, delta_taus)
    sum_delta_taus = torch.sum(delta_taus)
    C00 = correlation_matrix(X_0, X_0, delta_taus, sum_weight_0)
    C11 = correlation_matrix(X_t, X_t, delta_taus, sum_weight_t)
    C01 = correlation_matrix(X_0, X_t, delta_taus, sum_delta_taus)
    C10 = correlation_matrix(X_t, X_0, delta_taus, sum_delta_taus)
    return C00, C01, C11, C10


@torch.compile
def square_sum_gen_eigenvals_2(A, B):
    B_inv = torch.linalg.pinv(B, hermitian=True)
    mat_C_star = torch.matmul(B_inv, A)
    mat_C_star_2 = torch.matmul(mat_C_star, mat_C_star)
    return torch.trace(mat_C_star_2)


@torch.compile
def srvs_reversible(output_0, output_t, w):
    C00, C01, C11, C10 = get_correlation_matrix(output_0, output_t, w)
    # force symmetric
    mat_C = 0.5 * (C01 + C10)
    mat_Q = 0.5 * (C00 + C11)
    return mat_C, mat_Q


@torch.compile
def srvs_reversible_loss(output_0, output_t, w):
    mat_C, mat_Q = srvs_reversible(output_0, output_t, w)
    return -square_sum_gen_eigenvals_2(A=mat_C, B=mat_Q)


@torch.compile
def srvs_reversible_eig(output_0, output_t, w):
    mat_C, mat_Q = srvs_reversible(output_0, output_t, w)
    return generalized_eigen(A=mat_C, B=mat_Q, eigvals_high_to_low=True)


@torch.compile
def srvs_reversible_loss_explicit_eigenvalues(output_0, output_t, w, num_eigenfunctions):
    e, v = srvs_reversible_eig(output_0, output_t, w)
    return -torch.sum(torch.square(e)[:num_eigenfunctions])


@torch.compile
def loss_srvs(model, data):
    data_0, data_t, weights = data
    output_0 = model(data_0)
    output_t = model(data_t)
    return srvs_reversible_loss(output_0, output_t, weights)


@torch.compile
def loss_srvs_explicit_eigen(model, data, num_eigenfunctions):
    data_0, data_t, weights = data
    output_0 = model(data_0)
    output_t = model(data_t)
    return srvs_reversible_loss_explicit_eigenvalues(output_0, output_t, weights, num_eigenfunctions)


def monitor_eigenvalues_callback(model, train_set, val_set, num_eigenfunctions, dataloader):
    train_loader = dataloader(train_set, batch_size=len(train_set), shuffle=False)
    result_dict = dict()
    for data in train_loader:
        data_0, data_t, weights = data
        output_0 = model(data_0)
        output_t = model(data_t)
        e, v = srvs_reversible_eig(output_0, output_t, weights)
        for i in range(num_eigenfunctions):
            key_name = f'eigenvalue_${i+1}'
            if key_name in result_dict:
                result_dict[key_name] += e[i].item()
            else:
                result_dict[key_name] = e[i].item()
    for key_name in result_dict:
        result_dict[key_name] /= len(train_loader)
    return result_dict
