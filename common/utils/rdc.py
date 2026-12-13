"""Persistent four-region thresholds for the paper's Eqs. 6 and 7.

The equations specify variance-derived regional constants but not their
estimators. New training takes the regional population standard deviation of
per-point time-mean gradients over steps 0..299. The initial gradient mean still
uses all visible pre-densification point/time samples; scale statistics stay
frozen from FI geometry. This engineering
choice, max-axis scalar scale, and missing-observation policy are documented in
``configuration``; they are not claimed to be recovered author hyperparameters.
"""

from collections.abc import Mapping

import torch
from torch import nn


class RegionAdaptiveDensityControl(nn.Module):
    # max_points == 0 disables the count cap. Positive saved values retain
    # their original behavior, including the paper's 60000-point configuration.
    REGION_NAMES = ('head', 'hands', 'torso', 'clothes')
    FLOAT_FIELDS = ('tau_grad', 'tau_scale', 'tau_scale_initial_min', 'tau_scale_initial_max',
                    'prev_scale_min', 'prev_scale_max', 'e_grad', 'e_scale', 'grad_sum',
                    'grad_square_sum', 'scale_sum', 'scale_square_sum',
                    'observed_scale_min', 'observed_scale_max', 'iu',
                    'grad_std_factor', 'scale_std_factor', 'initial_scale_std', 'initial_scale_mean')
    INTEGER_FIELDS = ('last_update_step', 'update_count', 'observation_count')
    SCALAR_INTEGER_FIELDS = ('state_version', 'start_step', 'end_step', 'update_interval', 'max_points')
    SCALAR_FLOAT_FIELDS = ('numerical_epsilon', 'scene_extent', 'screen_radius_max', 'world_scale_fraction')
    BOOLEAN_FIELDS = ('initialized', 'fallback_initialized', 'geometry_initialized', 'geometry_fallback_initialized')
    POLICY_FLOAT_FIELDS = ('split_scale_divisor',)
    POLICY_BOOLEAN_FIELDS = ('screen_pruning_enabled', 'world_pruning_enabled')
    ESTIMATOR_NAMES = ('pooled_std', 'point_mean_std')
    ESTIMATOR_INTEGER_FIELDS = ('grad_estimator', 'grad_window_start', 'grad_window_end')
    POINT_FLOAT_FIELDS = ('point_grad_sum',)
    POINT_INTEGER_FIELDS = ('point_observation_count', 'point_region_labels')

    def __init__(self, start_step=300, end_step=1000, update_interval=100,
                 iu=(10, 10, 10, 10), grad_std_factor=1.0, scale_std_factor=1.0,
                 numerical_epsilon=1e-12, max_points=0, scene_extent=0.0,
                 screen_radius_max=20.0, world_scale_fraction=0.1,
                 split_scale_divisor=2.0, screen_pruning_enabled=False, world_pruning_enabled=False,
                 grad_estimator='point_mean_std', grad_window=(0, 300)):
        super().__init__()
        for name, value in (('start_step', start_step), ('end_step', end_step),
                            ('update_interval', update_interval), ('max_points', max_points)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(name + ' must be an integer')
        if start_step < 0 or end_step < start_step or update_interval <= 0 or max_points < 0:
            raise ValueError('Invalid density-control schedule')
        for name, value in (('state_version', 3), ('start_step', start_step),
                            ('end_step', end_step), ('update_interval', update_interval), ('max_points', max_points)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.long))
        for name in self.BOOLEAN_FIELDS:
            self.register_buffer(name, torch.zeros(4, dtype=torch.bool))
        for name in self.FLOAT_FIELDS:
            self.register_buffer(name, torch.zeros(4, dtype=torch.float64))
        for name in self.INTEGER_FIELDS:
            self.register_buffer(name, torch.full((4,), -1 if name == 'last_update_step' else 0,
                                                 dtype=torch.long))
        for name, value in (('iu', iu), ('grad_std_factor', grad_std_factor),
                            ('scale_std_factor', scale_std_factor)):
            value = torch.as_tensor(value, dtype=torch.float64)
            if value.ndim == 0:
                value = value.repeat(4)
            if value.shape != (4,) or not torch.isfinite(value).all():
                raise ValueError(name + ' must be finite and scalar or length four')
            invalid = (value <= 0).any() if name == 'iu' else (value < 0).any()
            if invalid:
                raise ValueError(name + ' has invalid negative or zero values')
            getattr(self, name).copy_(value)
        epsilon = torch.as_tensor(numerical_epsilon, dtype=torch.float64)
        if epsilon.ndim != 0 or not torch.isfinite(epsilon) or epsilon <= 0:
            raise ValueError('numerical_epsilon must be finite and positive')
        self.register_buffer('numerical_epsilon', epsilon)
        for name, value in (('scene_extent', scene_extent), ('screen_radius_max', screen_radius_max),
                            ('world_scale_fraction', world_scale_fraction)):
            value = torch.as_tensor(value, dtype=torch.float64)
            if (value.ndim != 0 or not torch.isfinite(value)
                    or (value < 0 if name == 'scene_extent' else value <= 0)):
                raise ValueError(name + ' must be finite and ' + ('nonnegative' if name == 'scene_extent' else 'positive'))
            self.register_buffer(name, value)

        divisor = torch.as_tensor(split_scale_divisor, dtype=torch.float64)
        if divisor.ndim != 0 or not torch.isfinite(divisor) or divisor <= 1:
            raise ValueError('split_scale_divisor must be a finite scalar greater than one')
        self.register_buffer('split_scale_divisor', divisor)
        for name, value in (('screen_pruning_enabled', screen_pruning_enabled),
                            ('world_pruning_enabled', world_pruning_enabled)):
            if not isinstance(value, bool):
                raise ValueError(name + ' must be boolean')
            self.register_buffer(name, torch.tensor(value, dtype=torch.bool))
        if grad_estimator not in self.ESTIMATOR_NAMES:
            raise ValueError('Unknown gradient constant estimator: ' + str(grad_estimator))
        if (len(grad_window) != 2 or any(not isinstance(v, int) or isinstance(v, bool) for v in grad_window)
                or grad_window[0] < 0 or grad_window[1] <= grad_window[0]):
            raise ValueError('grad_window must be a nonempty nonnegative half-open interval')
        for name, value in zip(self.ESTIMATOR_INTEGER_FIELDS,
                               (self.ESTIMATOR_NAMES.index(grad_estimator), *grad_window)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.long))
        for name in self.POINT_FLOAT_FIELDS:
            self.register_buffer(name, torch.empty(0, dtype=torch.float64))
        for name in self.POINT_INTEGER_FIELDS:
            self.register_buffer(name, torch.empty(0, dtype=torch.long))

    @torch.no_grad()
    def _observe_points(self, grads, labels, observed):
        if not self.point_grad_sum.numel():
            self.point_grad_sum = torch.zeros_like(grads)
            self.point_observation_count = torch.zeros_like(labels)
            self.point_region_labels = labels.clone()
        if not torch.equal(self.point_region_labels, labels):
            raise ValueError('Gaussian topology or labels changed inside the gradient observation window')
        mask = observed & ~self.initialized[labels]
        self.point_grad_sum[mask] += grads[mask]
        self.point_observation_count[mask] += 1

    def _clear_point_observations(self):
        # No point history is needed after constants freeze, so mutations need
        # not remap these initialization-only buffers to clone/split children.
        for name in self.POINT_FLOAT_FIELDS + self.POINT_INTEGER_FIELDS:
            setattr(self, name, getattr(self, name).new_empty(0))

    @torch.no_grad()
    def _accumulate_region(self, region, g, s):
        if self.observation_count[region] == 0:
            self.observed_scale_min[region] = s.min()
            self.observed_scale_max[region] = s.max()
        else:
            self.observed_scale_min[region] = torch.minimum(self.observed_scale_min[region], s.min())
            self.observed_scale_max[region] = torch.maximum(self.observed_scale_max[region], s.max())
        self.observation_count[region] += g.numel()
        self.grad_sum[region] += g.sum()
        self.grad_square_sum[region] += g.square().sum()
        self.scale_sum[region] += s.sum()
        self.scale_square_sum[region] += s.square().sum()

    @torch.no_grad()
    def _initialize_geometry_values(self, scales, labels, fallback):
        for region in range(4):
            mask = (labels == region) & torch.isfinite(scales) & (scales > 0)
            if self.geometry_initialized[region] or not mask.any():
                continue
            values = scales[mask]
            self.initial_scale_std[region] = values.std(unbiased=False)
            self.initial_scale_mean[region] = values.mean()
            self.e_scale[region] = self.scale_std_factor[region] * self.initial_scale_std[region] + self.numerical_epsilon
            self.tau_scale[region] = values.mean()
            for name in ('tau_scale_initial_min', 'prev_scale_min'):
                getattr(self, name)[region] = values.min()
            for name in ('tau_scale_initial_max', 'prev_scale_max'):
                getattr(self, name)[region] = values.max()
            self.geometry_initialized[region] = True
            self.geometry_fallback_initialized[region] = fallback

    @torch.no_grad()
    def initialize_geometry(self, scales, labels):
        """Freeze FI's initial physical scale distribution before optimization.

        Empty regions can initialize when geometry later becomes available.
        Legacy models without saved geometry use a marked first-observation
        fallback; subsequent optimization never rewrites these initial bounds.
        """
        labels = torch.as_tensor(labels, device=self.tau_grad.device)
        count = labels.numel()
        _, scalar_scale, labels, _ = self._inputs(
            torch.zeros(count, device=labels.device), scales, labels,
            torch.ones(count, dtype=torch.bool, device=labels.device), 0)
        self._initialize_geometry_values(scalar_scale, labels, fallback=False)

    def _inputs(self, grads, scales, labels, observed, step):
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError('step must be a nonnegative integer')
        device = self.tau_grad.device
        grads = torch.as_tensor(grads, device=device).detach()
        scales = torch.as_tensor(scales, device=device).detach()
        labels = torch.as_tensor(labels, device=device).detach()
        observed = torch.as_tensor(observed, device=device).detach()
        count = labels.numel()
        if grads.shape not in ((count,), (count, 1)) or scales.shape != (count, 3):
            raise ValueError('Expected gradients (N,) or (N,1) and physical scales (N,3)')
        if labels.shape != (count,) or labels.dtype not in (torch.int32, torch.int64):
            raise ValueError('labels must be an integer vector')
        if observed.shape != (count,) or observed.dtype != torch.bool:
            raise ValueError('observed must be a boolean vector')
        if ((labels < 0) | (labels > 3)).any():
            raise ValueError('labels must be in [0,3]')
        grads = grads.reshape(-1).to(self.tau_grad.dtype)
        scalar_scale = scales.to(self.tau_scale.dtype).amax(dim=1)
        if (not torch.isfinite(grads[observed]).all() or (grads[observed] < 0).any()
                or not torch.isfinite(scales[observed]).all() or (scales[observed] <= 0).any()):
            raise ValueError('Observed gradients must be finite nonnegative; physical scales finite positive')
        return grads, scalar_scale, labels.long(), observed

    @torch.no_grad()
    def observe(self, grads, scales, labels, observed, step):
        """Accumulate regional population moments before ``start_step``.

        The initial mean keeps pooled point/time weighting. For e_g, visible
        observations are first averaged per point inside the saved window,
        then equally weighted across points in each region. Frozen regions and
        invisible values do not enter either estimator.
        """
        grads, scales, labels, observed = self._inputs(grads, scales, labels, observed, step)
        if step >= int(self.start_step):
            return
        self._initialize_geometry_values(scales, labels, fallback=True)
        if (int(self.grad_estimator) == 1 and int(self.grad_window_start) <= step < int(self.grad_window_end)
                and (observed & ~self.initialized[labels]).any()):
            self._observe_points(grads, labels, observed)
        for region in range(4):
            mask = observed & (labels == region)
            if self.initialized[region] or not mask.any():
                continue
            self._accumulate_region(region, grads[mask], scales[mask])

    @torch.no_grad()
    def initialize(self):
        """Freeze initial regional statistics where the window has observations."""
        for region in range(4):
            count = self.observation_count[region]
            if self.initialized[region] or count == 0:
                continue
            g_mean = self.grad_sum[region] / count
            g_std = (self.grad_square_sum[region] / count - g_mean.square()).clamp_min(0).sqrt()
            if int(self.grad_estimator) == 1 and not self.fallback_initialized[region]:
                mask = (self.point_region_labels == region) & (self.point_observation_count > 0)
                if mask.any():
                    means = self.point_grad_sum[mask] / self.point_observation_count[mask]
                    g_std = means.std(unbiased=False)
                else:
                    # No observations in the configured window: explicitly
                    # retain the existing pooled fallback for that region.
                    self.fallback_initialized[region] = True
            self.e_grad[region] = self.grad_std_factor[region] * g_std
            self.tau_grad[region] = g_mean + self.e_grad[region]
            if not self.geometry_initialized[region]:
                # Normally geometry is frozen by initialize_geometry or observe.
                # This case only occurs for imported observation-only state.
                self.tau_scale_initial_min[region] = self.observed_scale_min[region]
                self.tau_scale_initial_max[region] = self.observed_scale_max[region]
                self.prev_scale_min[region] = self.observed_scale_min[region]
                self.prev_scale_max[region] = self.observed_scale_max[region]
                self.initial_scale_mean[region] = self.scale_sum[region] / count
                variance = self.scale_square_sum[region] / count - self.initial_scale_mean[region].square()
                self.initial_scale_std[region] = variance.clamp_min(0).sqrt()
                self.e_scale[region] = self.scale_std_factor[region] * self.initial_scale_std[region] + self.numerical_epsilon
                self.tau_scale[region] = self.initial_scale_mean[region]
                self.geometry_initialized[region] = True
                self.geometry_fallback_initialized[region] = True
            self.initialized[region] = True
        self._clear_point_observations()

    @torch.no_grad()
    def update(self, grads, scales, labels, observed, step):
        """Update Eqs. 6-7 once per tick, then return pointwise selection masks.

        ``k=step/update_interval`` uses the actual training timestamp. Regional
        upper limits skip updates after their final timestamp. Scale mapping is
        deliberately not clamped: a current mean outside the previous bounds
        extrapolates Eq.7. Every observed region updates history even if no point
        passes either selection mask. Regions without initial observations or
        current observations stay inactive and retain their previous state. If a
        region had no observations before densification, its first observed tick
        supplies the initial estimates and records ``fallback_initialized``.
        """
        grads, scalar_scale, labels, observed = self._inputs(grads, scales, labels, observed, step)
        count = len(labels)
        result = {'clone_mask': torch.zeros(count, dtype=torch.bool, device=labels.device),
                  'split_mask': torch.zeros(count, dtype=torch.bool, device=labels.device),
                  'active': torch.zeros(count, dtype=torch.bool, device=labels.device),
                  'gradient_threshold': self.tau_grad[labels].clone(),
                  'scale_threshold': self.tau_scale[labels].clone(),
                  'updated_regions': torch.zeros(4, dtype=torch.bool, device=labels.device)}
        interval = int(self.update_interval)
        if step < int(self.start_step) or step > int(self.end_step) or step % interval:
            return result
        self._initialize_geometry_values(scalar_scale, labels, fallback=True)
        for region in range(4):
            mask = observed & (labels == region)
            if not self.initialized[region] and self.observation_count[region] == 0 and mask.any():
                self._accumulate_region(region, grads[mask], scalar_scale[mask])
                self.fallback_initialized[region] = True
        self.initialize()
        k = step / interval
        for region in range(4):
            mask = observed & (labels == region)
            if not self.initialized[region] or not mask.any() or k > self.iu[region]:
                continue
            # Duplicate calls at one tick do not advance the recurrence twice.
            if step < self.last_update_step[region]:
                raise ValueError('RDC update step precedes the saved regional history')
            if step > self.last_update_step[region]:
                mean_grad = grads[mask].mean()
                mean_scale = scalar_scale[mask].mean()
                self.tau_grad[region] = ((self.iu[region] - k) / self.iu[region] * self.tau_grad[region]
                                         + k / self.iu[region] * (mean_grad + self.e_grad[region]))
                width = self.tau_scale_initial_max[region] - self.tau_scale_initial_min[region]
                ratio = ((mean_scale - self.prev_scale_min[region])
                         / (self.prev_scale_max[region] - self.prev_scale_min[region] + self.e_scale[region]))
                self.tau_scale[region] = self.tau_scale_initial_min[region] + width * ratio
                self.prev_scale_min[region] = scalar_scale[mask].min()
                self.prev_scale_max[region] = scalar_scale[mask].max()
                self.last_update_step[region] = step
                self.update_count[region] += 1
                result['updated_regions'][region] = True
            result['active'][mask] = True
        result['gradient_threshold'] = self.tau_grad[labels].clone()
        result['scale_threshold'] = self.tau_scale[labels].clone()
        valid = result['active'] & (grads >= result['gradient_threshold'])
        result['clone_mask'] = valid & (scalar_scale <= result['scale_threshold'])
        result['split_mask'] = valid & (scalar_scale > result['scale_threshold'])
        return result

    def configuration(self):
        return {'regions': list(self.REGION_NAMES), 'start_step': int(self.start_step),
                'end_step': int(self.end_step), 'update_interval': int(self.update_interval),
                'iu': self.iu.tolist(), 'grad_std_factor': self.grad_std_factor.tolist(),
                'scale_std_factor': self.scale_std_factor.tolist(),
                'numerical_epsilon': float(self.numerical_epsilon),
                'max_points': int(self.max_points), 'point_budget_enabled': int(self.max_points) > 0,
                'scene_extent': float(self.scene_extent),
                'screen_radius_max': float(self.screen_radius_max),
                'world_scale_fraction': float(self.world_scale_fraction),
                'split_scale_divisor': float(self.split_scale_divisor),
                'screen_pruning_enabled': bool(self.screen_pruning_enabled),
                'world_pruning_enabled': bool(self.world_pruning_enabled),
                'grad_estimator': self.ESTIMATOR_NAMES[int(self.grad_estimator)],
                'grad_window': [int(self.grad_window_start), int(self.grad_window_end)],
                'constant_estimator': 'population standard deviation times factor; scale adds numerical epsilon',
                'initial_sample_policy': 'initial gradient mean uses all observed pre-start point/time samples; e_g uses saved estimator/window; scale bounds/std frozen from FI geometry',
                'scalar_scale': 'maximum physical scale axis', 'scale_ratio_clamped': False,
                'missing_observation_policy': 'skip unobserved regions; missing window uses marked pooled fallback; no pre-start data uses first observed tick',
                'paper_equation_6': '(iu-k)/iu*previous_threshold + k/iu*(mean_gradient+e_grad)',
                'paper_equation_7': 'initial_min + initial_width*(mean_scale-previous_min)/(previous_width+e_scale)'}

    def export_state(self):
        """Return JSON-ready configuration and the current regional history."""
        fields = ('initialized', 'fallback_initialized', 'geometry_initialized', 'geometry_fallback_initialized',
                  'initial_scale_mean', 'initial_scale_std', 'tau_grad', 'tau_scale',
                  'tau_scale_initial_min', 'tau_scale_initial_max', 'prev_scale_min',
                  'prev_scale_max', 'e_grad', 'e_scale', 'observation_count',
                  'last_update_step', 'update_count')
        values = {name: getattr(self, name).detach().cpu().tolist() for name in fields}
        return {'configuration': self.configuration(), 'regions': {
            name: {field: values[field][index] for field in fields}
            for index, name in enumerate(self.REGION_NAMES)}}

    @classmethod
    def validate_state_dict(cls, state, prefix=''):
        """Validate complete RDC v1/v2/v3 groups, or an absent legacy group."""
        if not isinstance(state, Mapping):
            raise ValueError('RDC state must be a mapping')
        legacy_names = set(cls.FLOAT_FIELDS + cls.INTEGER_FIELDS + cls.SCALAR_INTEGER_FIELDS
                    + cls.BOOLEAN_FIELDS + cls.SCALAR_FLOAT_FIELDS)
        policy_names = set(cls.POLICY_FLOAT_FIELDS + cls.POLICY_BOOLEAN_FIELDS)
        estimator_names = set(cls.ESTIMATOR_INTEGER_FIELDS + cls.POINT_FLOAT_FIELDS + cls.POINT_INTEGER_FIELDS)
        known = legacy_names | policy_names | estimator_names
        present = {name for name in known if prefix + name in state}
        unknown = {name.removeprefix(prefix) for name in state if name.startswith(prefix)} - known
        if unknown:
            raise ValueError('Unknown RDC state fields: ' + ', '.join(sorted(unknown)))
        if not present:
            return False
        version = state.get(prefix + 'state_version')
        if version is None:
            raise ValueError('Incomplete RDC state; missing state_version')
        if (not torch.is_tensor(version) or version.shape != () or version.dtype not in (torch.int32, torch.int64)
                or int(version) not in (1, 2, 3)):
            raise ValueError('Unsupported RDC state version')
        names = {1: legacy_names, 2: legacy_names | policy_names, 3: known}[int(version)]
        if present != names:
            raise ValueError('Incomplete RDC state or fields disagree with version; missing ' + ', '.join(sorted(names - present)))
        for name in names:
            value = state[prefix + name]
            if name in cls.POINT_FLOAT_FIELDS + cls.POINT_INTEGER_FIELDS:
                if not torch.is_tensor(value) or value.ndim != 1 or not torch.isfinite(value).all():
                    raise ValueError('Invalid RDC point observation buffer: ' + name)
                if name in cls.POINT_INTEGER_FIELDS:
                    if value.dtype not in (torch.int32, torch.int64):
                        raise ValueError('RDC point observation integer state has wrong dtype: ' + name)
                elif not value.is_floating_point():
                    raise ValueError('RDC point observation floating state has wrong dtype: ' + name)
                continue
            shape = () if name in cls.SCALAR_INTEGER_FIELDS + cls.SCALAR_FLOAT_FIELDS + cls.POLICY_FLOAT_FIELDS + cls.POLICY_BOOLEAN_FIELDS + cls.ESTIMATOR_INTEGER_FIELDS else (4,)
            if not torch.is_tensor(value) or tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise ValueError('Invalid RDC state shape or nonfinite values: ' + name)
            if name in cls.BOOLEAN_FIELDS + cls.POLICY_BOOLEAN_FIELDS:
                if value.dtype != torch.bool:
                    raise ValueError('RDC initialized must be boolean')
            elif name in cls.INTEGER_FIELDS + cls.SCALAR_INTEGER_FIELDS + cls.ESTIMATOR_INTEGER_FIELDS:
                if value.dtype not in (torch.int32, torch.int64):
                    raise ValueError('RDC integer state has wrong dtype: ' + name)
            elif not value.is_floating_point():
                raise ValueError('RDC floating state has wrong dtype: ' + name)
        get = lambda name: state[prefix + name]
        if int(version) >= 2 and get('split_scale_divisor') <= 1:
            raise ValueError('Invalid RDC split scale divisor')
        if int(version) == 3:
            if (int(get('grad_estimator')) not in range(len(cls.ESTIMATOR_NAMES))
                    or int(get('grad_window_start')) < 0
                    or int(get('grad_window_end')) <= int(get('grad_window_start'))):
                raise ValueError('Invalid RDC gradient estimator/window')
            sums, counts, labels = (get(name) for name in cls.POINT_FLOAT_FIELDS + cls.POINT_INTEGER_FIELDS)
            if sums.shape != counts.shape or sums.shape != labels.shape:
                raise ValueError('RDC point observation buffers disagree in length')
            if (sums < 0).any() or (counts < 0).any() or ((labels < 0) | (labels > 3)).any():
                raise ValueError('Invalid RDC point observations')
            if ((counts == 0) & (sums != 0)).any() or (int(get('grad_estimator')) == 0 and sums.numel()):
                raise ValueError('RDC point observations disagree with estimator/counts')
        if (int(get('start_step')) < 0 or int(get('end_step')) < int(get('start_step'))
                or int(get('update_interval')) <= 0 or int(get('max_points')) < 0):
            raise ValueError('Invalid RDC saved schedule')
        if (get('iu') <= 0).any() or (get('grad_std_factor') < 0).any() or (get('scale_std_factor') < 0).any() or get('numerical_epsilon') <= 0:
            raise ValueError('Invalid RDC saved constant configuration')
        if get('scene_extent') < 0 or get('screen_radius_max') <= 0 or get('world_scale_fraction') <= 0:
            raise ValueError('Invalid RDC saved pruning configuration')
        for name in ('observation_count', 'update_count', 'grad_sum', 'grad_square_sum',
                     'scale_sum', 'scale_square_sum', 'e_grad', 'e_scale', 'initial_scale_std', 'initial_scale_mean'):
            if (get(name) < 0).any():
                raise ValueError('Negative RDC state: ' + name)
        initialized = get('initialized')
        if (get('fallback_initialized') & ~initialized).any():
            raise ValueError('RDC fallback initialization requires initialized state')
        geometry = get('geometry_initialized')
        if (get('geometry_fallback_initialized') & ~geometry).any() or (initialized & ~geometry).any():
            raise ValueError('RDC geometry initialization flags disagree')
        if (initialized & ((get('observation_count') == 0) | (get('e_scale') <= 0))).any():
            raise ValueError('Initialized RDC region lacks observations or positive scale epsilon')
        for low, high in (('tau_scale_initial_min', 'tau_scale_initial_max'),
                          ('prev_scale_min', 'prev_scale_max'), ('observed_scale_min', 'observed_scale_max')):
            required = geometry if low != 'observed_scale_min' else initialized
            if (get(low) > get(high)).any() or (required & (get(low) <= 0)).any():
                raise ValueError('Invalid RDC scale bounds: ' + low)
        if (get('tau_grad') < 0).any() or (get('last_update_step') < -1).any():
            raise ValueError('Invalid RDC gradient threshold or update timestamp')
        if (((get('update_count') == 0) & (get('last_update_step') != -1))
                | ((get('update_count') > 0) & ((get('last_update_step') < get('start_step'))
                                              | (get('last_update_step') > get('end_step'))))).any():
            raise ValueError('RDC update count and timestamp disagree')
        return True

    @classmethod
    def upgrade_state_dict(cls, state, prefix='', *, policy_0011=False):
        """Upgrade old states without changing thresholds or their estimator.

        Old production v1 used /1.6 and both size pruning rules. The selected
        0011 experiment recorded /2 and opacity-only in checkpoint metadata.
        """
        result = state.copy()
        if not cls.validate_state_dict(result, prefix):
            return result
        version = int(result[prefix + 'state_version'])
        if version >= 2:
            if policy_0011 and (float(result[prefix + 'split_scale_divisor']) != 2.
                               or bool(result[prefix + 'screen_pruning_enabled'])
                               or bool(result[prefix + 'world_pruning_enabled'])):
                raise ValueError('Saved RDC policy conflicts with 0011 experiment metadata')
        device = result[prefix + 'state_version'].device
        if version == 1:
            result[prefix + 'split_scale_divisor'] = torch.tensor(2. if policy_0011 else 1.6,
                                                               dtype=torch.float64, device=device)
            for name in cls.POLICY_BOOLEAN_FIELDS:
                result[prefix + name] = torch.tensor(not policy_0011, dtype=torch.bool, device=device)
        if version < 3:
            # Old states only have pooled moments (some experiments encode
            # precomputed e_g through a multiplier). Never reinterpret them as
            # per-point means, especially when resuming before step 300.
            for name, value in zip(cls.ESTIMATOR_INTEGER_FIELDS, (0, 0, int(result[prefix + 'start_step']))):
                result[prefix + name] = torch.tensor(value if name != 'grad_window_end' else max(1, value),
                                                    dtype=torch.long, device=device)
            for name in cls.POINT_FLOAT_FIELDS:
                result[prefix + name] = torch.empty(0, dtype=torch.float64, device=device)
            for name in cls.POINT_INTEGER_FIELDS:
                result[prefix + name] = torch.empty(0, dtype=torch.long, device=device)
            result[prefix + 'state_version'] = torch.tensor(3, dtype=torch.long, device=device)
        cls.validate_state_dict(result, prefix)
        return result

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        upgraded = self.upgrade_state_dict(state_dict, prefix)
        for name in self.POINT_FLOAT_FIELDS + self.POINT_INTEGER_FIELDS:
            if prefix + name in upgraded:
                self._buffers[name] = self._buffers[name].new_empty(upgraded[prefix + name].shape)
        super()._load_from_state_dict(upgraded, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)
