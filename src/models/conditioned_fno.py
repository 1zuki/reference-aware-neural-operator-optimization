from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        if min(modes1, modes2) <= 0:
            raise ValueError("Fourier mode counts must be positive")
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        scale = 1.0 / max(1, in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale
            * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale
            * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def _multiply(inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", inputs, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        transformed = torch.fft.rfft2(x)
        output = torch.zeros(
            batch,
            self.weights1.shape[1],
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        modes1 = min(self.modes1, transformed.shape[-2])
        modes2 = min(self.modes2, transformed.shape[-1])
        output[:, :, :modes1, :modes2] = self._multiply(
            transformed[:, :, :modes1, :modes2], self.weights1[:, :, :modes1, :modes2]
        )
        output[:, :, -modes1:, :modes2] = self._multiply(
            transformed[:, :, -modes1:, :modes2], self.weights2[:, :, :modes1, :modes2]
        )
        return torch.fft.irfft2(output, s=(height, width))


class FNOBlock(nn.Module):
    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes1, modes2)
        self.pointwise = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spectral(x) + self.pointwise(x))


class FNOBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int,
        width: int = 32,
        modes1: int = 12,
        modes2: int = 12,
        depth: int = 4,
        padding: int = 6,
        use_grid: bool = True,
    ):
        super().__init__()
        if depth <= 0 or width <= 0:
            raise ValueError("FNO depth and width must be positive")
        self.use_grid = bool(use_grid)
        self.padding = int(padding)
        lifted_channels = int(in_channels) + (2 if self.use_grid else 0)
        self.lift = nn.Conv2d(lifted_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [FNOBlock(width, modes1, modes2) for _ in range(int(depth))]
        )
        self.width = int(width)

    def _grid(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        y = torch.linspace(0, 1, height, device=x.device, dtype=x.dtype).view(
            1, 1, height, 1
        )
        x_coord = torch.linspace(0, 1, width, device=x.device, dtype=x.dtype).view(
            1, 1, 1, width
        )
        return torch.cat(
            (x_coord.expand(batch, -1, height, -1), y.expand(batch, -1, -1, width)),
            dim=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"FNO input must be [B,C,H,W], got {tuple(x.shape)}")
        if self.use_grid:
            x = torch.cat((x, self._grid(x)), dim=1)
        x = self.lift(x)
        if self.padding:
            x = F.pad(x, (0, self.padding, 0, self.padding))
        for block in self.blocks:
            x = block(x)
        if self.padding:
            x = x[..., : -self.padding, : -self.padding]
        return x


class FNO2D(nn.Module):
    """Parent-compatible fully shared FNO with no reference conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int = 12,
        modes2: int = 12,
        width: int = 32,
        depth: int = 4,
        padding: int = 6,
        use_grid: bool = True,
    ):
        super().__init__()
        self.backbone = FNOBackbone(
            in_channels,
            width=width,
            modes1=modes1,
            modes2=modes2,
            depth=depth,
            padding=padding,
            use_grid=use_grid,
        )
        self.projection = nn.Sequential(
            nn.Conv2d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width * 2, out_channels, kernel_size=1),
        )

    def shared_parameter_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.named_parameters())

    def forward(
        self, x: torch.Tensor, reference_index: torch.Tensor | int | None = None
    ) -> torch.Tensor:
        del reference_index
        return self.projection(self.backbone(x))


class SolverConditionedFNO2D(FNO2D):
    """Parent-compatible FNO conditioned by a constant solver-ID channel."""

    def __init__(self, in_channels: int, *args, num_references: int = 3, **kwargs):
        super().__init__(in_channels + 1, *args, **kwargs)
        self.num_references = int(num_references)

    def forward(
        self, x: torch.Tensor, reference_index: torch.Tensor | int
    ) -> torch.Tensor:
        if isinstance(reference_index, int):
            reference_index = torch.full(
                (x.shape[0],), reference_index, device=x.device, dtype=x.dtype
            )
        reference_index = torch.as_tensor(
            reference_index, device=x.device, dtype=x.dtype
        ).reshape(-1)
        if reference_index.numel() == 1 and x.shape[0] != 1:
            reference_index = reference_index.expand(x.shape[0])
        if reference_index.shape[0] != x.shape[0]:
            raise ValueError("reference_index length must match batch size")
        if bool(
            ((reference_index < 0) | (reference_index >= self.num_references)).any()
        ):
            raise ValueError("reference_index contains an unknown reference")
        solver_id = reference_index[:, None, None, None].expand(
            -1, 1, x.shape[-2], x.shape[-1]
        )
        return self.projection(self.backbone(torch.cat((x, solver_id), dim=1)))


class ConditionedFNO2D(nn.Module):
    """Fully shared FNO conditioned on a discrete numerical reference id."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_references: int,
        reference_embedding_dim: int = 8,
        width: int = 32,
        modes1: int = 12,
        modes2: int = 12,
        depth: int = 4,
        padding: int = 6,
        use_grid: bool = True,
    ):
        super().__init__()
        if num_references <= 0:
            raise ValueError("num_references must be positive")
        self.reference_embedding = nn.Embedding(num_references, reference_embedding_dim)
        self.backbone = FNOBackbone(
            in_channels + reference_embedding_dim,
            width=width,
            modes1=modes1,
            modes2=modes2,
            depth=depth,
            padding=padding,
            use_grid=use_grid,
        )
        self.projection = nn.Sequential(
            nn.Conv2d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width * 2, out_channels, kernel_size=1),
        )
        self.num_references = int(num_references)

    def shared_parameter_names(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, _ in self.named_parameters()
            if name.startswith(("backbone.", "projection."))
        )

    def forward(
        self, x: torch.Tensor, reference_index: torch.Tensor | int
    ) -> torch.Tensor:
        if isinstance(reference_index, int):
            reference_index = torch.full(
                (x.shape[0],), reference_index, device=x.device, dtype=torch.long
            )
        reference_index = torch.as_tensor(
            reference_index, device=x.device, dtype=torch.long
        ).reshape(-1)
        if reference_index.numel() == 1 and x.shape[0] != 1:
            reference_index = reference_index.expand(x.shape[0])
        if reference_index.shape[0] != x.shape[0]:
            raise ValueError("reference_index length must match batch size")
        if bool(
            ((reference_index < 0) | (reference_index >= self.num_references)).any()
        ):
            raise ValueError("reference_index contains an unknown reference")
        embedding = (
            self.reference_embedding(reference_index).unsqueeze(-1).unsqueeze(-1)
        )
        embedding = embedding.expand(-1, -1, x.shape[-2], x.shape[-1])
        return self.projection(self.backbone(torch.cat((x, embedding), dim=1)))


class SharedTrunkReferenceHeads(nn.Module):
    """Shared FNO representation with a reference-specific output head."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_references: int,
        **backbone_kwargs,
    ):
        super().__init__()
        self.backbone = FNOBackbone(in_channels, **backbone_kwargs)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(self.backbone.width, self.backbone.width * 2, 1),
                    nn.GELU(),
                    nn.Conv2d(self.backbone.width * 2, out_channels, 1),
                )
                for _ in range(num_references)
            ]
        )
        self.num_references = int(num_references)

    def shared_parameter_names(self) -> tuple[str, ...]:
        return tuple(
            name for name, _ in self.named_parameters() if name.startswith("backbone.")
        )

    def forward(
        self, x: torch.Tensor, reference_index: torch.Tensor | int
    ) -> torch.Tensor:
        if isinstance(reference_index, int):
            reference_index = torch.full(
                (x.shape[0],), reference_index, device=x.device, dtype=torch.long
            )
        reference_index = torch.as_tensor(
            reference_index, device=x.device, dtype=torch.long
        ).reshape(-1)
        if reference_index.numel() == 1 and x.shape[0] != 1:
            reference_index = reference_index.expand(x.shape[0])
        if reference_index.shape[0] != x.shape[0]:
            raise ValueError("reference_index length must match batch size")
        features = self.backbone(x)
        output = torch.empty(
            x.shape[0],
            self.heads[0][-1].out_channels,
            x.shape[-2],
            x.shape[-1],
            device=x.device,
            dtype=features.dtype,
        )
        for reference in range(self.num_references):
            mask = reference_index == reference
            if bool(mask.any()):
                output[mask] = self.heads[reference](features[mask])
        return output


class IndependentReferenceModels(nn.Module):
    """Reference-specific FNOs with no shared trainable parameters."""

    def __init__(
        self, in_channels: int, out_channels: int, num_references: int, **kwargs
    ):
        super().__init__()
        self.models = nn.ModuleList(
            [
                _SingleFNO(in_channels, out_channels, **kwargs)
                for _ in range(num_references)
            ]
        )
        self.num_references = int(num_references)

    def shared_parameter_names(self) -> tuple[str, ...]:
        return ()

    def forward(
        self, x: torch.Tensor, reference_index: torch.Tensor | int
    ) -> torch.Tensor:
        if isinstance(reference_index, int):
            reference_index = torch.full(
                (x.shape[0],), reference_index, device=x.device, dtype=torch.long
            )
        reference_index = torch.as_tensor(
            reference_index, device=x.device, dtype=torch.long
        ).reshape(-1)
        if reference_index.numel() == 1 and x.shape[0] != 1:
            reference_index = reference_index.expand(x.shape[0])
        output = torch.empty(
            x.shape[0],
            self.models[0].out_channels,
            x.shape[-2],
            x.shape[-1],
            device=x.device,
            dtype=x.dtype,
        )
        for reference, model in enumerate(self.models):
            mask = reference_index == reference
            if bool(mask.any()):
                output[mask] = model(x[mask])
        return output


class _SingleFNO(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, **kwargs):
        super().__init__()
        self.backbone = FNOBackbone(in_channels, **kwargs)
        width = self.backbone.width
        self.projection = nn.Sequential(
            nn.Conv2d(width, width * 2, 1),
            nn.GELU(),
            nn.Conv2d(width * 2, out_channels, 1),
        )
        self.out_channels = int(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.backbone(x))
