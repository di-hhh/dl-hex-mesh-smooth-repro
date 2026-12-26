"""Liu Fig. 1. The only learned output is a relative displacement."""

from torch import nn

from .blocks import DisplacementHead, MaxPool, PointEncoder


class LocalRegressor(nn.Module):
    def __init__(self, points, encoder, pool, head):
        super().__init__()
        self.points = points
        self.encoder = encoder
        self.pool = pool
        self.head = head

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.points, 3):
            raise ValueError(f"Expected (B,{self.points},3), got {tuple(x.shape)}")
        return self.head(self.pool(self.encoder(x)))


def model_a(points=50, point_widths=(64, 64, 64, 128, 1024), hidden=(512, 256), layer_eps=1e-3):
    return LocalRegressor(
        points,
        PointEncoder(point_widths, layer_eps),
        MaxPool(),
        DisplacementHead(point_widths[-1], hidden, layer_eps),
    )
