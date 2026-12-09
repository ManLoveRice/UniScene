import torch.nn as nn
import torch
import torch.nn.functional as F
import math

from .model_utils import (
        normalization,
        Downsample,
        zero_module,
        AttentionBlock
)


class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.ConvTranspose2d(in_channels=channels,
                                           out_channels=self.out_channels,
                                           kernel_size=4,
                                           stride=2, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.use_conv:
            x = self.conv(x)
        else:
            x = F.interpolate(x, scale_factor=2, mode="bilinear")
        return x


class ResBlock(nn.Module):

    def __init__(
        self,
        channels,
        out_channels=None,
        use_conv=False,
        up=False,
        down=False,
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            nn.Conv2d(channels, self.out_channels, 3, padding=1),
        )
        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, True)
            self.x_upd = Upsample(channels, True)
        elif down:
            self.h_upd = Downsample(channels, False)
            self.x_upd = Downsample(channels, False)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = nn.Conv2d(
                 channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = nn.Conv2d( channels, self.out_channels, 1)

    def forward(self, x):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        return self.skip_connection(x) + h


class AutoencoderModel(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        model_channels,
        num_res_blocks,
        channel_mult,
        attention_mult,
        num_heads = 4,
        num_heads_upsample = -1,
        num_head_channels = 64,
    ):

        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels

        self.num_res_blocks = num_res_blocks

        self.channel_mult = channel_mult

        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample

        ch = input_ch = int(channel_mult[0] * model_channels)

        self.input_blocks = nn.ModuleList(
            [nn.Conv2d(in_channels, ch, 3, padding=1)]
        )

        self._feature_size = ch
        ds = 1

        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        out_channels=int(mult * model_channels),
                    )
                ]
                ch = int(mult * model_channels)
                if ds in attention_mult:
                    layers.append(
                                AttentionBlock(
                                    ch,
                                    num_heads=num_heads,
                                    num_head_channels=num_head_channels,
                            )
                    )

                self.input_blocks.append(nn.Sequential(*layers))
                self._feature_size += ch

            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                        ResBlock(
                            ch,
                            out_channels=out_ch,
                            down=True,
                        )
                )
                ch = out_ch
                ds *= 2
                self._feature_size += ch

        self.middle_block = nn.Sequential(
            ResBlock(
                ch,
            ),
            AttentionBlock(
                ch,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
            ),
            ResBlock(
                ch,
            ),
        )

        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                layers = [
                    ResBlock(
                        ch,
                        out_channels=int(model_channels * mult),
                    )
                ]
                ch = int(model_channels * mult)
                if ds in attention_mult:
                    layers.append(
                            AttentionBlock(
                                ch,
                                num_heads=num_heads_upsample,
                                num_head_channels=num_head_channels,
                            )
                        )
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            out_channels=out_ch,
                            up=True,
                        )
                    )
                    ds //= 2
                self.output_blocks.append(nn.Sequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(nn.Conv2d(input_ch, out_channels, 3, padding=1)),
        )

    def forward(self, x):
        h = x
        hs = []

        for block in self.input_blocks:
            if isinstance(block, nn.Sequential):
                for layer in block:
                    h = layer(h)
                    if isinstance(layer, AttentionBlock):
                        hs.append(h.detach())
            else:
                h = block(h)

        for layer in self.middle_block:
            h = layer(h)
            if isinstance(layer, AttentionBlock):
                hs.append(h.detach())

        for block in self.output_blocks:
            if isinstance(block, nn.Sequential):
                for layer in block:
                    h = layer(h)
                    if isinstance(layer, AttentionBlock):
                        hs.append(h.detach())
            else:
                h = block(h)

        return self.out(h), hs


class AutoencoderModelNoHS(AutoencoderModel):
    """LogiCo CRN architecture without retaining detached attention features."""

    def forward(self, x, return_features=False, feature_indices=None):
        h = x
        features = []
        selected = set(feature_indices or ())
        if any(not isinstance(index, int) or index < 0 or index >= len(self.input_blocks)
               for index in selected):
            raise ValueError('feature_indices contain an invalid encoder block index')
        for index, block in enumerate(self.input_blocks):
            h = block(h)
            if index in selected:
                features.append((index, h))
        for layer in self.middle_block:
            h = layer(h)
        for block in self.output_blocks:
            h = block(h)
        reconstruction = self.out(h)
        if not return_features:
            return reconstruction
        if selected and {index for index, _ in features} != selected:
            raise RuntimeError('Not all requested CRN encoder features were collected')
        return reconstruction, [value for _, value in features]


class UnetModel(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        model_channels,
        num_res_blocks,
        channel_mult,
        attention_mult,
        num_heads = 4,
        num_heads_upsample = -1,
        num_head_channels = 64,
    ):

        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels

        self.num_res_blocks = num_res_blocks

        self.channel_mult = channel_mult

        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample

        ch = input_ch = int(channel_mult[0] * model_channels)

        self.input_blocks = nn.ModuleList(
            [nn.Conv2d(in_channels, ch, 3, padding=1)]
        )

        self._feature_size = ch
        input_block_chans = [ch]

        ds = 1

        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        out_channels=int(mult * model_channels),
                    )
                ]
                ch = int(mult * model_channels)

                self.input_blocks.append(nn.Sequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)


            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                        ResBlock(
                            ch,
                            out_channels=out_ch,
                            down=True,
                        )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch


        self.middle_block = nn.Sequential(
            ResBlock(
                ch,
            ),
            ResBlock(
                ch,
            ),
        )

        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        out_channels=int(model_channels * mult),
                    )
                ]
                ch = int(model_channels * mult)

                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            out_channels=out_ch,
                            up=True,
                        )
                    )
                    ds //= 2
                self.output_blocks.append(nn.Sequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(nn.Conv2d(input_ch, out_channels, 3, padding=1)),
        )


    def forward(self, x, training=False, external_skip_features=None):
        skip_features = []
        external_skip_features = external_skip_features or {}
        if not isinstance(external_skip_features, dict):
            raise ValueError('external_skip_features must be a decoder-index map')
        if any(
                not isinstance(index, int) or index < 0 or index >= len(self.output_blocks)
                for index in external_skip_features):
            raise ValueError('external skip decoder block index is out of range')
        h = F.dropout(x, 0.5, training=True) if training else x
        for block in self.input_blocks:
            if isinstance(block, nn.Sequential):
                for layer in block:
                    h = layer(h)
            else:
                h = block(h)

            skip_features.append(h)

        for layer in self.middle_block:
            h = layer(h)

        for block_index, block in enumerate(self.output_blocks):
            skip = skip_features.pop()
            if block_index in external_skip_features:
                replacement = external_skip_features[block_index]
                if not isinstance(replacement, torch.Tensor) or replacement.ndim != 4:
                    raise ValueError(f'external skip {block_index} must be a 4D tensor')
                if replacement.shape[0] != h.shape[0]:
                    raise ValueError(f'external skip {block_index} batch size does not match SRN')
                if replacement.shape[1:] != skip.shape[1:]:
                    raise ValueError(
                        f'external skip {block_index} expected shape [B,{skip.shape[1]},'
                        f'{skip.shape[2]},{skip.shape[3]}], got {tuple(replacement.shape)}')
                if replacement.device != skip.device or replacement.dtype != skip.dtype:
                    raise ValueError(f'external skip {block_index} device and dtype must match SRN')
                skip = replacement
            h = torch.cat([h, skip], dim=1)
            if isinstance(block, nn.Sequential):
                for layer in block:
                    h = layer(h)
            else:
                h = block(h)

        return self.out(h)
