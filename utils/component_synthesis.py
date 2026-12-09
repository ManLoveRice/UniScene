"""Prompt-map synthesis with LogiCo-style within-image component replacement.

The original component-ID sampling policy is retained; this wrapper adds compact
prompt-ID bookkeeping, deterministic RNG state, and map-resolution validation.
"""
from collections import Counter
from contextlib import contextmanager
import copy
import random
import numpy as np
import torch
from torch.nn import functional as F
from .syn import ReplaceComponents, SYNTHESIZER_MAP


def resize_map(seg, size):
    return F.interpolate(seg[None, None].float(), size=size, mode="nearest")[0, 0].long()


def canonical_map(seg):
    values, first, inverse = np.unique(seg.detach().cpu().numpy(), return_index=True, return_inverse=True)
    order = np.argsort(first)
    return torch.from_numpy(np.argsort(order)[inverse].reshape(tuple(seg.shape))).long()


def compact_map_with_prompt_ids(seg):
    """Canonicalize a prompt-ID map and return compact-ID -> original-ID lookup."""
    if not isinstance(seg, torch.Tensor) or seg.ndim != 2 or seg.dtype != torch.long or not seg.numel():
        raise ValueError('Expected nonempty int64 component map')
    if bool((seg < 0).any()):
        raise ValueError('Negative prompt ID')
    array=seg.detach().cpu().numpy()
    values,first,inverse=np.unique(array,return_index=True,return_inverse=True)
    if len(values)>64:
        raise ValueError('At most 64 prompt IDs are supported')
    order=np.argsort(first)
    compact_np=np.argsort(order)[inverse].reshape(array.shape)
    compact=torch.as_tensor(compact_np.copy(),dtype=torch.long,device=seg.device)
    table=torch.zeros(64,dtype=torch.long,device=seg.device)
    table[:len(values)]=torch.as_tensor(values[order].copy(),dtype=torch.long,device=seg.device)
    return compact,table


class LogiCoReplaceComponents(ReplaceComponents):
    """Original LogiCo replacement: choose another existing component ID at random."""
    def __init__(self, **kwargs):
        super().__init__(num_cls=0, **kwargs)

    def select(self, seg):
        array=seg.numpy()
        target=self.random_choice(array,smallest_top=self.smallest_top)
        region=self.get_component_mask(array,target)
        ground=self.get_neighborhood_id(region,array)
        return int(target),int(ground),region

    def apply(self, original, target_component, ground, region):
        changed=original.numpy().copy()
        present=np.unique(changed)
        candidates=[int(x) for x in present if int(x) not in (target_component,ground)]
        if not candidates:
            return None
        source=random.choice(candidates)
        if random.choice(['Aug','None'])=='Aug':
            augmented=self.mask_aug(region)
            changed[region.astype(bool)]=ground
            changed[augmented.astype(bool)]=source
        else:
            changed[region.astype(bool)]=source
        target=np.zeros_like(changed,dtype=np.float32)
        target[changed==source]=.5
        target[changed!=original.numpy()]=1
        return torch.from_numpy(changed).long(),torch.from_numpy(target),source


class ComponentSynthesizer:
    def __init__(self, configs, ano_percent=.5, smd_size=256, seed=42):
        if not 0<ano_percent<1 or not isinstance(smd_size,int) or smd_size<=0:
            raise ValueError('Invalid synthesis fraction or SMD size')
        self.ano_percent,self.smd_size=ano_percent,smd_size
        self.last_audit=[]
        self.operations=[]
        for name,options in configs.items():
            if name not in SYNTHESIZER_MAP:raise ValueError(f'Unknown synthesis operation: {name}')
            cls=LogiCoReplaceComponents if name=='ReplaceComponents' else SYNTHESIZER_MAP[name]
            self.operations.append((name,cls(**(options or {}))))
        if not self.operations:raise ValueError('At least one synthesis operation is required')
        self.counts=Counter()
        self._python=random.Random(seed).getstate()
        self._numpy=np.random.RandomState(seed).get_state()

    def state_dict(self):
        return copy.deepcopy(dict(python=self._python,numpy=self._numpy,source_policy_version=3))

    def load_state_dict(self,state):
        if state.get('source_policy_version') != 3:
            raise ValueError('Synthesis state uses a different replacement policy')
        # Validate RNG payload before replacing any live state.
        check=random.Random();check.setstate(state['python'])
        check_np=np.random.RandomState();check_np.set_state(state['numpy'])
        self._python,self._numpy=copy.deepcopy((state['python'],state['numpy']))

    @contextmanager
    def rng_scope(self):
        before=(random.getstate(),np.random.get_state())
        random.setstate(self._python);np.random.set_state(self._numpy)
        try:yield
        finally:
            self._python,self._numpy=random.getstate(),np.random.get_state()
            random.setstate(before[0]);np.random.set_state(before[1])

    def skip(self,reason):
        self.counts['skipped_'+reason]+=1

    @torch.no_grad()
    def __call__(self, features, seg_maps, image_paths, selected=None):
        if (features.ndim!=4 or features.dtype!=torch.float32 or not bool(torch.isfinite(features).all())
                or seg_maps.ndim!=3 or seg_maps.dtype!=torch.long or min(seg_maps.shape)==0
                or len(features)!=len(seg_maps) or len(image_paths)!=len(features)
                or bool((seg_maps<0).any()) or features.device.type!='cpu' or seg_maps.device.type!='cpu'):
            raise ValueError('Expected finite CPU FP32 features and matching nonnegative int64 maps')
        if features.shape[-2] != features.shape[-1] or seg_maps.shape[-2] != seg_maps.shape[-1]:
            raise ValueError('Feature and component maps must be square')
        if selected is None:selected=list(range(int(len(features)*self.ano_percent)))
        if len(set(selected))!=len(selected) or any(not isinstance(i,int) or i<0 or i>=len(features) for i in selected):
            raise ValueError('Invalid selected synthesis indices')
        # Keep compact IDs aligned with the original LogiCo prompt IDs. The
        # component synthesizer canonicalizes labels by first spatial occurrence.
        normal=seg_maps.clone();changed=seg_maps.clone()
        prompt_id_map=torch.zeros((len(seg_maps),64),dtype=torch.long)
        for i, raw in enumerate(seg_maps):
            compact, table=compact_map_with_prompt_ids(raw)
            normal[i]=compact
            changed[i]=compact
            prompt_id_map[i]=table
        targets=torch.zeros_like(seg_maps,dtype=torch.float32)
        audit=[];plans=[]
        with self.rng_scope():
            for i in selected:
                count=int(normal[i].max())+1
                name,operation=random.choice(self.operations)
                self.counts['attempted']+=1;self.counts[name+'_attempted']+=1
                if count<2:self.skip('single_group');continue
                plan=dict(i=i,name=name,operation=operation,count=count)
                if name=='ReplaceComponents':
                    a,g,region=operation.select(normal[i])
                    plan.update(a=a,g=g,region=region)
                else:
                    plan['changed'],plan['target']=operation(normal[i])
                plans.append(plan)
            for plan in plans:
                i=plan['i'];name=plan['name'];original=normal[i]
                original_low=resize_map(original,features.shape[-2:])
                detail=dict(image_index=i,operation=name)
                if name=='ReplaceComponents':
                    result=plan['operation'].apply(original,plan['a'],plan['g'],plan['region'])
                    if result is None:
                        self.skip('no_replacement_component');continue
                    modified,target,source_id=result
                    detail.update(source_component_id=source_id,donor_scope='same_image_existing_component',similarity_sampling=False)
                else:modified,target=plan['changed'].long(),plan['target'].float()
                new_low=resize_map(modified,features.shape[-2:]);delta=new_low!=original_low
                if not bool((modified!=original).any()):self.skip('no_change');continue
                if not bool(delta.any()):self.skip('invisible_at_feature_resolution');continue
                if torch.equal(resize_map(modified,self.smd_size),resize_map(original,self.smd_size)):
                    self.skip('invisible_at_smd_resolution');continue
                receiver_ids=new_low[delta].unique().tolist()
                if any(not bool((original_low==j).any()) for j in receiver_ids):
                    self.skip('unsupported_donor');continue
                # CRN/SMD consume component text maps; CRN and SRN targets stay
                # the original visual features. Donor visual features are not used.
                if torch.equal(canonical_map(modified),canonical_map(original)):
                    self.skip('no_content_or_partition_change');continue
                if not bool(torch.isfinite(features[i]).all()) or not bool(((target==0)|(target==.5)|(target==1)).all()):
                    raise ValueError('Invalid clean features or synthesis target')
                changed[i],targets[i]=modified,target
                self.counts['accepted']+=1;self.counts[name+'_accepted']+=1
                if name=='ReplaceComponents':
                    self.counts['replacement_same_image']+=1
                    self.counts['replace_with_half_target']+=int(bool((target==.5).any()))
                    self.counts['replace_half_target_pixels']+=int((target==.5).sum())
                detail['changed_feature_cells']=int(delta.sum());audit.append(detail)
        self.last_audit=audit
        return dict(seg_map=normal, anomaly_seg_map=changed, masks=targets,
                    prompt_id_map=prompt_id_map, synthesis_audit=audit)
