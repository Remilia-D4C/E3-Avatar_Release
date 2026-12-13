"""Motion-conditioned spatial refinement of canonical Gaussian attributes.

The paper specifies L=8 pi-frequency positional encoding, four-head attention,
and an MLP predicting position, rotation and positive scale changes. It does not
publish pose-token organization or offset activations. This reconstruction uses
24 axis-angle pose tokens plus one expression token, learned token identities,
an identity-initialized readout, a non-affine hidden normalization before ReLU,
bounded log-scale changes, and normalized wxyz quaternion residuals. Those are explicit engineering choices, not a claim of
recovering the authors' unpublished architecture details.
"""

from collections.abc import Mapping
import math

import torch
from torch import nn


class MotionSpatialRefinement(nn.Module):
    TOKEN_NAMES = tuple('body_%02d' % index for index in range(21)) + (
        'jaw', 'left_eye', 'right_eye', 'expression')
    INPUT_SIZES = {'body_pose': 63, 'jaw_pose': 3, 'leye_pose': 3,
                   'reye_pose': 3, 'expr': 50}

    def __init__(self, hidden_dim=128, num_heads=4, pe_frequencies=8,
                 max_log_scale=math.log(2.0)):
        super().__init__()
        if (hidden_dim, num_heads, pe_frequencies) != (128, 4, 8):
            raise ValueError('MSR v2 uses hidden_dim=128, num_heads=4 and pe_frequencies=8')
        if not math.isfinite(max_log_scale) or not 0 < max_log_scale <= math.log(100.0):
            raise ValueError('max_log_scale must be finite and in (0, log(100)]')
        self.register_buffer('architecture_version', torch.tensor(2, dtype=torch.long))
        self.register_buffer('frequencies', math.pi * 2.0 ** torch.arange(8, dtype=torch.float32))
        self.register_buffer('max_log_scale', torch.tensor(max_log_scale, dtype=torch.float32))
        self.query_proj = nn.Linear(48, hidden_dim)
        self.pose_proj = nn.Linear(3, hidden_dim)
        self.expression_proj = nn.Linear(50, hidden_dim)
        self.token_embedding = nn.Embedding(len(self.TOKEN_NAMES), hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.0, batch_first=True)
        self.decoder = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 8))
        # Full training exposed a dead-ReLU solution with all 64 preactivations
        # negative. Centering and scaling each hidden vector preserves ReLU
        # while preventing a shared negative offset from killing every channel.
        self.hidden_norm = nn.LayerNorm(64, elementwise_affine=False)
        # A stage transition must initially preserve all learned Gaussian assets.
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def encode_positions(self, canonical_xyz):
        """Encode each xyz coordinate with sin/cos(2**k*pi*x), k=0..7.

        Returns (N,48), with alternating sin/cos bands per coordinate and no raw
        xyz. Callers provide canonical coordinates; root translation is not an
        input of this module.
        """
        if (not torch.is_tensor(canonical_xyz) or canonical_xyz.ndim != 2
                or canonical_xyz.shape[1] != 3 or len(canonical_xyz) == 0
                or not canonical_xyz.is_floating_point()):
            raise ValueError('canonical_xyz must be a nonempty floating (N,3) tensor')
        if not torch.isfinite(canonical_xyz).all():
            raise ValueError('canonical_xyz must contain finite values')
        if canonical_xyz.device != self.query_proj.weight.device:
            raise ValueError('canonical_xyz and MSR parameters must be on the same device')
        points = canonical_xyz.to(dtype=self.query_proj.weight.dtype)
        angles = points[:, :, None] * self.frequencies.to(dtype=points.dtype)
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)

    def motion_tokens(self, smplx_param):
        """Build (1,25,128) tokens; repeated 3-vectors keep distinct identities."""
        if not isinstance(smplx_param, Mapping):
            raise ValueError('smplx_param must be a mapping')
        device, dtype = self.pose_proj.weight.device, self.pose_proj.weight.dtype
        values = {}
        for name, size in self.INPUT_SIZES.items():
            if name not in smplx_param:
                raise ValueError('Missing SMPL-X motion input: ' + name)
            value = torch.as_tensor(smplx_param[name], device=device, dtype=dtype)
            if value.numel() != size or not torch.isfinite(value).all():
                raise ValueError('SMPL-X ' + name + ' must contain %d finite values' % size)
            values[name] = value.reshape(-1)
        poses = torch.cat((values['body_pose'].reshape(21, 3),
                           values['jaw_pose'].reshape(1, 3),
                           values['leye_pose'].reshape(1, 3),
                           values['reye_pose'].reshape(1, 3)), dim=0)
        tokens = torch.cat((self.pose_proj(poses),
                            self.expression_proj(values['expr'][None])), dim=0)
        return (tokens + self.token_embedding.weight).unsqueeze(0)

    @staticmethod
    def normalize_rotation_delta(raw_residual):
        """Map residuals around identity to unit wxyz quaternions with w>=0.

        A zero-norm candidate is replaced by identity before normalization, so
        the fallback has finite derivatives and represents no rotation.
        """
        identity = raw_residual.new_tensor([1.0, 0.0, 0.0, 0.0])
        candidate = identity + raw_residual
        norm = torch.linalg.vector_norm(candidate, dim=-1, keepdim=True)
        epsilon = torch.finfo(candidate.dtype).eps
        safe_candidate = torch.where(norm > epsilon, candidate, identity)
        quaternion = safe_candidate / torch.linalg.vector_norm(safe_candidate, dim=-1, keepdim=True)
        return torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)

    def forward(self, canonical_xyz, smplx_param):
        query = self.query_proj(self.encode_positions(canonical_xyz)).unsqueeze(0)
        context = self.motion_tokens(smplx_param)
        attended, _ = self.attention(query, context, context, need_weights=False)
        hidden = self.decoder[0](attended.squeeze(0))
        raw = self.decoder[2](self.decoder[1](self.hidden_norm(hidden)))
        mean_offset = raw[:, :3]
        # Smoothly bound the log factor, so exp remains positive and finite.
        limit = self.max_log_scale.to(dtype=raw.dtype)
        log_scale_offset = limit * torch.tanh(raw[:, 3:4] / limit)
        rotation_delta = self.normalize_rotation_delta(raw[:, 4:8])
        identity = rotation_delta.new_tensor([1.0, 0.0, 0.0, 0.0])
        return {'mean_offset': mean_offset, 'log_scale_offset': log_scale_offset,
                'scale_multiplier': log_scale_offset.exp(),
                'rotation_delta': rotation_delta,
                'rotation_offset': rotation_delta - identity}

    def configuration(self):
        return {'architecture_version': int(self.architecture_version),
                'position_encoding': '48D canonical xyz sin/cos(2**k*pi*x), k=0..7; no raw xyz',
                'hidden_dim': 128, 'num_heads': 4, 'token_names': list(self.TOKEN_NAMES),
                'pose_embedding': 'shared Linear(3,128) plus learned token identity',
                'expression_embedding': 'Linear(50,128) plus learned token identity',
                'readout': 'Linear(128,64), non-affine LayerNorm(64), ReLU, zero-initialized Linear(64,8)',
                'max_log_scale': float(self.max_log_scale),
                'scale_activation': 'limit*tanh(raw/limit), positive multiplier exp(log_delta)',
                'rotation_activation': 'normalized identity-plus-residual quaternion wxyz, positive w',
                'unpublished_choices': ['token organization', 'token identity embeddings',
                                        'identity initialization', 'hidden normalization preventing dead ReLU',
                                        'offset activations and scale bound']}

    @classmethod
    def validate_state_dict(cls, state, prefix='human_gaussian.msr.'):
        """Validate the complete fixed MSR v2 group before constructing CUDA assets."""
        if not isinstance(state, Mapping):
            raise ValueError('MSR state must be a mapping')
        shapes = {'architecture_version': (), 'frequencies': (8,), 'max_log_scale': (),
                  'query_proj.weight': (128, 48), 'query_proj.bias': (128,),
                  'pose_proj.weight': (128, 3), 'pose_proj.bias': (128,),
                  'expression_proj.weight': (128, 50), 'expression_proj.bias': (128,),
                  'token_embedding.weight': (25, 128),
                  'attention.in_proj_weight': (384, 128), 'attention.in_proj_bias': (384,),
                  'attention.out_proj.weight': (128, 128), 'attention.out_proj.bias': (128,),
                  'decoder.0.weight': (64, 128), 'decoder.0.bias': (64,),
                  'decoder.2.weight': (8, 64), 'decoder.2.bias': (8,)}
        present = {key.removeprefix(prefix) for key in state if key.startswith(prefix)}
        if not present:
            return False
        unknown, missing = present - shapes.keys(), shapes.keys() - present
        if unknown:
            raise ValueError('Unknown MSR state fields: ' + ', '.join(sorted(unknown)))
        if missing:
            raise ValueError('Incomplete MSR state; missing ' + ', '.join(sorted(missing)))
        for name, shape in shapes.items():
            value = state[prefix + name]
            if (not torch.is_tensor(value) or tuple(value.shape) != shape
                    or not torch.isfinite(value).all()):
                raise ValueError('Invalid MSR state shape or nonfinite values: ' + name)
            if name == 'architecture_version':
                if value.dtype != torch.int64 or int(value) != 2:
                    raise ValueError('Unsupported MSR architecture_version')
            elif not value.is_floating_point():
                raise ValueError('MSR floating state has wrong dtype: ' + name)
        frequencies = state[prefix + 'frequencies']
        expected = math.pi * 2.0 ** torch.arange(8, device=frequencies.device, dtype=frequencies.dtype)
        if not torch.allclose(frequencies, expected, rtol=1e-6, atol=1e-6):
            raise ValueError('MSR frequencies must match L=8 pi positional encoding')
        scale_bound = float(state[prefix + 'max_log_scale'])
        if not 0 < scale_bound <= math.log(100.0):
            raise ValueError('Invalid MSR max_log_scale bound')
        return True
