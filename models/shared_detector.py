"""DINOtxt component-conditioned CRN/SMD with independent LogiCo-style SRN."""
import torch
from torch import nn
from torch.nn.init import trunc_normal_
from torch.nn import functional as F
from .unet import AutoencoderModelNoHS, UnetModel
from .local_global_attention import LocalGlobalSMD


class _SceneInput(nn.Module):
    def __init__(self, text_dim, shared_dim, smd_size, smd_channel=32):
        super().__init__()
        # Shared learned text-space projection used by CRN and SMD.
        self.text_projection = nn.Conv2d(text_dim, shared_dim, kernel_size=1)
        # SMD-only bottleneck, applied after the shared projection.
        self.smd_project = nn.Conv2d(shared_dim, smd_channel, kernel_size=1)
        self.smd = LocalGlobalSMD(smd_channel, output_channels=1, base_channels=32,
                                  n_blocks=2, attention_heads=4)
        self.size = int(smd_size)


class DINOtxtCRNSRNSMD(nn.Module):
    """Text-map -> CRN/SMD; normal visual feature -> independent SRN."""
    def __init__(self, text_embeddings, feature_dim=512, smd_size=256,
                 crn_num_res_blocks=2, crn_channel=256,
                 crn_channel_mult=(1, 2, 4), crn_attention_mult=(4,),
                 srn_num_res_blocks=2, srn_channel=256,
                 srn_channel_mult=(1, 2, 4), srn_attention_mult=()):
        super().__init__()
        if text_embeddings.ndim != 3 or text_embeddings.shape[0] != 5:
            raise ValueError('text_embeddings must be [5,max_components,1024]')
        if text_embeddings.shape[-1] != 1024 or not torch.isfinite(text_embeddings).all():
            raise ValueError('Expected finite 1024-dimensional DINOtxt component features')
        self.categories = ('breakfast_box', 'juice_bottle', 'pushpins', 'screw_bag', 'splicing_connectors')
        self.register_buffer('text_embeddings', text_embeddings.float(), persistent=True)
        self.feature_dim = int(feature_dim)
        self.scene = _SceneInput(1024, 512, smd_size)
        self.CRN = AutoencoderModelNoHS(512, feature_dim, crn_channel,
                                    crn_num_res_blocks, list(crn_channel_mult), list(crn_attention_mult))
        self.SRN = UnetModel(feature_dim, feature_dim, srn_channel,
                             srn_num_res_blocks, list(srn_channel_mult), list(srn_attention_mult))
        self.init_weights(self.CRN)
        self.init_weights(self.SRN)
        self.init_weights(self.scene)
        self.CRN_mean = self.CRN_std = None
        self.SRN_mean = self.SRN_std = None
        self.SMD_mean = self.SMD_std = None
        self.gaussian_kernel = self._gaussian()

    @property
    def device(self):
        return next(self.parameters()).device

    @staticmethod
    def init_weights(module):
        for layer in module.modules():
            if isinstance(layer, nn.Linear):
                trunc_normal_(layer.weight, std=0.01, a=-0.03, b=0.03)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
            elif isinstance(layer, nn.LayerNorm):
                nn.init.constant_(layer.bias, 0)
                nn.init.constant_(layer.weight, 1.0)

    def _gaussian(self, size=3, sigma=2.0):
        coord = torch.arange(size).float()
        grid = torch.stack(torch.meshgrid(coord, coord, indexing='ij'), -1)
        kernel = torch.exp(-((grid-(size-1)/2)**2).sum(-1)/(2*sigma*sigma))
        kernel = (kernel/kernel.sum()).view(1, 1, size, size)
        conv = nn.Conv2d(1, 1, size, padding=size//2, bias=False)
        with torch.no_grad():
            conv.weight.copy_(kernel)
        conv.weight.requires_grad_(False)
        return conv

    def get_trainable_params(self):
        return list(self.scene.parameters()) + list(self.CRN.parameters()) + list(self.SRN.parameters())

    def text_map(self, seg_map, categories, prompt_ids=None, output_size=None, projection=None):
        if (seg_map.ndim != 3 or min(seg_map.shape, default=0) <= 0 or seg_map.dtype != torch.long
                or categories is None or len(categories) != len(seg_map)):
            raise ValueError('Expected int64 [B,H,W] map and one category per image')
        if prompt_ids is None:
            prompt_ids = torch.arange(self.text_embeddings.shape[1], device=seg_map.device)
            prompt_ids = prompt_ids[None].expand(len(seg_map), -1)
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != len(seg_map):
            raise ValueError('prompt_ids must map compact component IDs to source prompt IDs')
        if bool((seg_map < 0).any()) or int(seg_map.max()) >= prompt_ids.shape[1]:
            raise ValueError('segmentation ID outside compact-to-prompt lookup table')
        if output_size is None:
            output_size = seg_map.shape[-2:]
        small = F.interpolate(seg_map[:, None].float(), size=output_size, mode='nearest')[:, 0].long()
        outputs = []
        for i, category in enumerate(categories):
            try:
                ci = self.categories.index(category)
            except ValueError as exc:
                raise ValueError(f'Unknown category: {category}') from exc
            raw_ids = prompt_ids[i].to(self.text_embeddings.device).long()
            if bool((raw_ids < 0).any()) or int(raw_ids.max()) >= self.text_embeddings.shape[1]:
                raise ValueError('prompt ID exceeds text embedding table')
            per_comp = self.text_embeddings[ci].index_select(0, raw_ids)
            projections = projection if isinstance(projection, (tuple, list)) else (projection,)
            for layer in projections:
                if layer is not None:
                    per_comp = F.linear(per_comp, layer.weight[:, :, 0, 0], layer.bias)
            pixels = per_comp.index_select(0, small[i].to(per_comp.device).flatten()).T
            outputs.append(pixels.reshape(per_comp.shape[-1], *output_size))
        return torch.stack(outputs).to(device=self.device, dtype=torch.float32)

    def branches(self, feat, seg_map, anomaly_seg_map=None, training=False,
                 categories=None, prompt_id_map=None):
        if (feat.ndim != 4 or min(feat.shape, default=0) <= 0
                or feat.shape[1] != self.feature_dim or not torch.isfinite(feat).all()):
            raise ValueError('Expected finite visual [B,512,H,W] feature maps')
        if categories is None:
            raise ValueError('Category names are required for component text lookup')
        changed = seg_map if anomaly_seg_map is None else anomaly_seg_map
        normal_crn_input = self.text_map(seg_map, categories, prompt_id_map,
                                         output_size=feat.shape[-2:],
                                         projection=self.scene.text_projection)
        paired = anomaly_seg_map is not None
        if paired:
            if anomaly_seg_map.ndim != 3 or anomaly_seg_map.shape[0] != feat.shape[0]:
                raise ValueError('Normal and synthetic segmentation maps must have matching batches')
            changed_crn_input = self.text_map(anomaly_seg_map, categories, prompt_id_map,
                                             output_size=feat.shape[-2:],
                                             projection=self.scene.text_projection)
            crn_input = torch.cat((normal_crn_input, changed_crn_input), dim=0)
        else:
            crn_input = normal_crn_input
        crn_result = self.CRN(crn_input, return_features=True, feature_indices=(0, 1, 2))
        crn_reconstruction_all, crn_encoder_features = crn_result
        if paired:
            batch_size = feat.shape[0]
            _, crn_reconstruction = crn_reconstruction_all.split(batch_size, dim=0)
            normal_encoder_features = [value[:batch_size].detach() for value in crn_encoder_features]
        else:
            crn_reconstruction = crn_reconstruction_all
            normal_encoder_features = [value.detach() for value in crn_encoder_features]
        # In the run_002 64x64 architecture, decoder blocks 6-8 consume
        # encoder skips 2-0 respectively. Only normal CRN features are used.
        external_skips = {
            6: normal_encoder_features[2],
            7: normal_encoder_features[1],
            8: normal_encoder_features[0],
        }
        srn_reconstruction = self.SRN(feat.to(self.device), training=training,
                                      external_skip_features=external_skips)
        smd_input = self.text_map(changed, categories, prompt_id_map,
                                  output_size=(self.scene.size, self.scene.size),
                                  projection=(self.scene.text_projection, self.scene.smd_project))
        smd_logits = self.scene.smd(smd_input)
        return feat.to(self.device), crn_reconstruction, srn_reconstruction, smd_logits

    @torch.no_grad()
    def raw_maps(self, feat, seg_map, categories, prompt_id_map=None):
        target, crn_recon, srn_recon, smd_logits = self.branches(
            feat, seg_map, categories=categories, prompt_id_map=prompt_id_map)
        crn = 1.0-F.cosine_similarity(target, crn_recon, dim=1).unsqueeze(1)
        srn = 1.0-F.cosine_similarity(target, srn_recon, dim=1).unsqueeze(1)
        # Match baseline map resolutions before the final output resize:
        # CRN: 64x64 -> 256x256; SRN: keep native 64x64; SMD: native 256x256.
        crn = F.interpolate(crn, size=(self.scene.size,)*2, mode='bilinear', align_corners=False)
        smd = smd_logits.sigmoid()
        return crn, srn, smd

    def calibration_state(self):
        return {f'{b}_{s}': getattr(self, f'{b}_{s}') for b in ('CRN','SRN','SMD') for s in ('mean','std')}

    def restore_calibration(self, state):
        for name, value in state.items():
            setattr(self, name, None if value is None else value.to(self.device))

    @torch.no_grad()
    def forward(self, feat, seg_map, output_size=512, categories=None):
        if categories is None or len(categories) != len(feat):
            raise ValueError('One explicit category is required for every image')
        if any(getattr(self, f'{b}_std') is None for b in ('CRN','SRN','SMD')):
            raise RuntimeError('Normal validation calibration required')
        crn, srn, smd = self.raw_maps(feat, seg_map, categories)
        size = (output_size, output_size) if isinstance(output_size, int) else output_size
        crn, srn, smd = [F.interpolate(x, size=size, mode='bilinear', align_corners=True)
                          for x in (crn, srn, smd)]
        # Evaluation-only logical fusion. The branch losses and training
        # graph remain unchanged; only the calibrated output map is averaged.
        logical = 0.5 * ((crn-self.CRN_mean)/self.CRN_std) + \
                  0.5 * ((smd-self.SMD_mean)/self.SMD_std)
        structural = (srn-self.SRN_mean)/self.SRN_std
        return self.gaussian_kernel(logical), self.gaussian_kernel(structural)
