import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_softplus(x: float, eps: float = 1e-12) -> float:
    x = max(x, eps)
    return x + math.log(-math.expm1(-x))


class KANLinear(nn.Module):
    """
    Gaussian-RBF version of KANLinear

    One layer computes:
        y_j = sum_i [ w_base[j,i] * act(x_i) + sum_k w_rbf[j,i,k] * phi_{i,k}(x_i) ] + bias_j

    where phi_{i,k}(x) is a Gaussian basis centered at center_{i,k}.
    """

    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,                  # 保留原名字，实际表示中心数量-1
        scale_noise=0.1,               # 这里作为 rbf 权重初始化幅度
        scale_base=0.5,
        scale_spline=1.0,              # 保留原名字，实际表示 rbf 分支幅度
        enable_standalone_scale_spline=True,
        base_activation=torch.nn.PReLU,
        grid_eps=0.02,                 # 用于 update_grid 时，均匀中心与分位点中心混合
        grid_range=[-3, 3],
        sigma_scale=1.0,               # 新增：控制初始 sigma
        learnable_sigma=True,          # 新增：sigma 是否可学习
        per_feature_sigma=True,        # 新增：每个输入维度一个 sigma
        normalize_basis=True,          # 新增：是否归一化高斯基函数
        basis_eps=1e-8,
        use_bias=True,
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.grid_eps = grid_eps
        self.learnable_sigma = learnable_sigma
        self.per_feature_sigma = per_feature_sigma
        self.normalize_basis = normalize_basis
        self.basis_eps = basis_eps
        self.use_bias = use_bias

        # ---------- centers ----------
        left, right = float(grid_range[0]), float(grid_range[1])
        h = (right - left) / grid_size
        centers_1d = torch.arange(grid_size + 1, dtype=torch.float32) * h + left
        centers = centers_1d.expand(in_features, -1).contiguous()  # (in_features, grid_size+1)
        self.register_buffer("grid", centers)  # 为了兼容旧命名，仍叫 grid，但现在它是 centers

        # ---------- base branch ----------
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))

        # ---------- Gaussian-RBF branch ----------
        # 仍沿用 spline_weight 这个名字，方便替换旧代码
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + 1)
        )

        if enable_standalone_scale_spline:
            self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))

        # ---------- bias ----------
        if use_bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # ---------- sigma ----------
        init_sigma = max(h * sigma_scale, 1e-4)
        raw_init = inverse_softplus(init_sigma)

        if per_feature_sigma:
            sigma_shape = (in_features,)
        else:
            sigma_shape = (1,)

        if learnable_sigma:
            self.raw_sigma = nn.Parameter(torch.full(sigma_shape, raw_init))
        else:
            self.register_buffer("raw_sigma", torch.full(sigma_shape, raw_init))

        # ---------- base activation ----------
        if base_activation is nn.PReLU:
            # 每个输入维度一个斜率，比全层共享一个更合理
            self.base_activation = base_activation(num_parameters=in_features, init=0.05)
        else:
            self.base_activation = base_activation()

        self.reset_parameters()

    def reset_parameters(self):
        # base branch
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        with torch.no_grad():
            self.base_weight.mul_(self.scale_base)

        # rbf branch
        nn.init.uniform_(self.spline_weight, -0.5, 0.5)
        with torch.no_grad():
            self.spline_weight.mul_(self.scale_noise)
            self.spline_weight.mul_(self.scale_spline)

        if self.enable_standalone_scale_spline:
            nn.init.ones_(self.spline_scaler)

        if self.use_bias and self.bias is not None:
            nn.init.zeros_(self.bias)

    @property
    def sigma(self):
        return F.softplus(self.raw_sigma) + 1e-6

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def gaussian_basis(self, x: torch.Tensor):
        """
        Compute Gaussian-RBF bases.

        Args:
            x: (batch_size, in_features)

        Returns:
            basis: (batch_size, in_features, grid_size + 1)
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        x = x.unsqueeze(-1)                  # (B, in, 1)
        centers = self.grid.unsqueeze(0)     # (1, in, K)

        if self.per_feature_sigma:
            sigma = self.sigma.view(1, self.in_features, 1)
        else:
            sigma = self.sigma.view(1, 1, 1)

        basis = torch.exp(-((x - centers) / sigma) ** 2)

        if self.normalize_basis:
            basis = basis / (basis.sum(dim=-1, keepdim=True) + self.basis_eps)

        return basis.contiguous()

    def forward(self, x: torch.Tensor):
        assert x.size(-1) == self.in_features
        original_shape = x.shape
        x = x.reshape(-1, self.in_features)

        base_output = F.linear(self.base_activation(x), self.base_weight)

        basis = self.gaussian_basis(x)
        rbf_output = F.linear(
            basis.reshape(x.size(0), -1),
            self.scaled_spline_weight.reshape(self.out_features, -1),
        )

        output = base_output + rbf_output
        if self.bias is not None:
            output = output + self.bias

        output = output.reshape(*original_shape[:-1], self.out_features)
        return output

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        """
        Optional: update Gaussian centers according to current batch distribution.

        For stability, do NOT call this every step unless you really want adaptive centers.
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)
        if batch < self.grid_size + 1:
            return

        x_sorted = torch.sort(x, dim=0)[0]  # (B, in)

        # 分位点中心
        idx = torch.linspace(
            0, batch - 1, self.grid_size + 1,
            dtype=torch.int64, device=x.device
        )
        grid_adaptive = x_sorted[idx].T  # (in, K)

        # 均匀中心
        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(self.grid_size + 1, dtype=torch.float32, device=x.device).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        ).T  # (in, K)

        new_grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        self.grid.copy_(new_grid)

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Same spirit as your original KAN regularization, but applied to Gaussian-RBF weights.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        reg_act = l1_fake.sum()
        p = l1_fake / (reg_act + 1e-12)
        p_safe = p.clamp_min(1e-12)
        reg_ent = -torch.sum(p_safe * p_safe.log())
        return regularize_activation * reg_act + regularize_entropy * reg_ent


class KAN(nn.Module):
    def __init__(
        self,
        layers_hidden,
        grid_size=20,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        base_activation=torch.nn.PReLU,
        grid_eps=0.02,
        grid_range=[-3, 3],
        sigma_scale=1.0,
        learnable_sigma=True,
        per_feature_sigma=True,
        normalize_basis=True,
        basis_eps=1e-8,
        enable_standalone_scale_spline=True,
        use_bias=True,
    ):
        super(KAN, self).__init__()
        self.grid_size = grid_size

        self.layers = nn.ModuleList()
        for in_features, out_features in zip(layers_hidden, layers_hidden[1:]):
            self.layers.append(
                KANLinear(
                    in_features=in_features,
                    out_features=out_features,
                    grid_size=grid_size,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    enable_standalone_scale_spline=enable_standalone_scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                    sigma_scale=sigma_scale,
                    learnable_sigma=learnable_sigma,
                    per_feature_sigma=per_feature_sigma,
                    normalize_basis=normalize_basis,
                    basis_eps=basis_eps,
                    use_bias=use_bias,
                )
            )

    def forward(self, x: torch.Tensor, update_grid=False):
        for layer in self.layers:
            if update_grid:
                layer.update_grid(x.reshape(-1, x.size(-1)))
            x = layer(x)
        return x

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in self.layers
        )