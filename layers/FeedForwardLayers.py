from torch import nn


class ConvFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, activation=nn.GELU()):
        super(ConvFeedForward, self).__init__()
        self.feed_forward = nn.Sequential(
            nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1, bias=False),
            activation,
            nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1, bias=False)
        )

    def forward(self, x):
        x = self.feed_forward(x.transpose(-1, 1)).transpose(-1, 1)
        return x
