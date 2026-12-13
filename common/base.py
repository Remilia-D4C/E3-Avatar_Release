import os
import os.path as osp
import math
import glob
import re
import tempfile
from collections.abc import Mapping
import abc
from torch.utils.data import DataLoader
import torch.optim
import torchvision.transforms as transforms
from config import cfg
from timer import Timer
from logger import colorlogger
from torch.nn.parallel.data_parallel import DataParallel
from model import get_model

# dynamic dataset import
exec('from ' + cfg.dataset + ' import ' + cfg.dataset)

class Base(object):
    __metaclass__ = abc.ABCMeta

    def __init__(self, log_name='logs.txt'):
        
        self.cur_epoch = 0

        # timer
        self.tot_timer = Timer()
        self.gpu_timer = Timer()
        self.read_timer = Timer()

        # logger
        self.logger = colorlogger(cfg.log_dir, log_name=log_name)

    def _load_checkpoint(self, model_path):
        self.logger.info('Load checkpoint from ' + model_path)
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, Mapping) or 'network' not in checkpoint:
            raise ValueError('Checkpoint must contain a network state dict: ' + model_path)
        if not isinstance(checkpoint.get('epoch'), int) or checkpoint['epoch'] < 0:
            raise ValueError('Checkpoint must contain a nonnegative epoch: ' + model_path)
        if not isinstance(checkpoint['network'], Mapping):
            raise ValueError('Checkpoint network must be a state dict: ' + model_path)
        checkpoint = dict(checkpoint)
        network = checkpoint['network'].copy()
        from utils.rdc import RegionAdaptiveDensityControl
        policy = checkpoint.get('ablation_policy', {})
        selected_0011 = isinstance(policy, Mapping) and policy.get('bits') == '0011'
        if selected_0011 and (policy.get('threshold_policy') != 'repaired equations 6-7'
                              or policy.get('pruning_policy') != 'opacity_only'
                              or policy.get('split_scale_divisor') != 2.):
            raise ValueError('Incomplete or conflicting 0011 experiment policy')
        network = RegionAdaptiveDensityControl.upgrade_state_dict(
            network, prefix='human_gaussian.rdc.', policy_0011=selected_0011)
        prefix = 'human_gaussian.'
        point_num = network.get(prefix + 'point_num')
        if not torch.is_tensor(point_num) or point_num.numel() != 1:
            raise ValueError('Checkpoint is missing a scalar human_gaussian.point_num')
        count = int(point_num.item())
        if count <= 0 or count != point_num.item():
            raise ValueError('Checkpoint Gaussian point count must be a positive integer')

        if prefix + 'feature_dc' in network:
            dc = network.pop(prefix + 'feature_dc')
            if not torch.is_tensor(dc) or tuple(dc.shape) != (count, 1, 3):
                raise ValueError('Historical feature_dc must have shape (point_num, 1, 3)')
            network[prefix + 'rgb'] = torch.clamp_min(0.28209479177387814 * dc[:, 0, :] + 0.5, 0.0)
            network.pop(prefix + 'feature_rest', None)
            self.logger.info('Converted historical degree-0 SH colors to RGB. '
                             'Higher-order SH coefficients were unused by the original renderer.')

        shapes = {'mean_3d': (count, 3), 'scale': (count, 3),
                  'rotation': (count, 6), 'opacity': (count, 1), 'rgb': (count, 3)}
        for name, shape in shapes.items():
            value = network.get(prefix + name)
            if not torch.is_tensor(value) or tuple(value.shape) != shape:
                raise ValueError('Checkpoint ' + prefix + name + ' must have shape ' + str(shape))
        self._validate_prior_bindings(network, count, network.get(prefix + 'skinning_weight'))
        self._validate_density_control(network, count)
        refinement_kind = self._validate_spatial_refinement(network, checkpoint['epoch'])
        checkpoint['reinitialize_msr'] = refinement_kind == 'legacy'
        checkpoint['network'] = network
        return checkpoint

    def _validate_spatial_refinement(self, network, checkpoint_epoch=None):
        prefix = 'human_gaussian.'
        new_prefix = prefix + 'msr.'
        old_groups = ('query_proj', 'context_proj', 'attn', 'out_proj', 'pts_embedder')
        legacy_keys = {name for name in network if any(name.startswith(prefix + group + '.')
                                                      for group in old_groups)}
        if any(name.startswith(new_prefix) for name in network):
            if legacy_keys:
                raise ValueError('Checkpoint mixes legacy attention and versioned MSR state')
            from nets.msr import MotionSpatialRefinement
            MotionSpatialRefinement.validate_state_dict(network, prefix=new_prefix)
            return 'current'
        if not legacy_keys:
            return 'absent'
        legacy_shapes = {
            'query_proj.weight': (128, 63), 'query_proj.bias': (128,),
            'context_proj.weight': (128, 122), 'context_proj.bias': (128,),
            'attn.in_proj_weight': (384, 128), 'attn.in_proj_bias': (384,),
            'attn.out_proj.weight': (128, 128), 'attn.out_proj.bias': (128,),
            'out_proj.0.weight': (64, 128), 'out_proj.0.bias': (64,),
            'out_proj.2.weight': (8, 64), 'out_proj.2.bias': (8,),
        }
        expected = {prefix + name for name in legacy_shapes}
        if legacy_keys != expected:
            raise ValueError('Legacy MSR state is incomplete or contains unknown attention fields')
        for name, shape in legacy_shapes.items():
            value = network[prefix + name]
            if (not torch.is_tensor(value) or tuple(value.shape) != shape
                    or not value.is_floating_point() or not torch.isfinite(value).all().item()):
                raise ValueError('Invalid legacy MSR parameter: ' + prefix + name)
        if checkpoint_epoch is not None and checkpoint_epoch >= 1:
            raise ValueError('Legacy MSR refinement checkpoint is incompatible with the repaired architecture. '
                             'Restart refinement from snapshot_0.pth; legacy stage-1 output cannot be '
                             'preserved by resetting its attention weights.')
        return 'legacy'

    def _validate_density_control(self, network, point_count):
        prefix = 'human_gaussian.rdc.'
        present = {name for name in network if name.startswith(prefix)}
        if not present:
            return False
        # Import only the CPU-safe RDC module; checkpoint inspection precedes
        # constructing the avatar and must not require CUDA/SMPL-X assets.
        from utils.rdc import RegionAdaptiveDensityControl
        RegionAdaptiveDensityControl.validate_state_dict(network, prefix=prefix)
        point_observations = network.get(prefix + 'point_grad_sum')
        if point_observations is not None and point_observations.numel() not in (0, point_count):
            raise ValueError('RDC point observation count differs from Gaussian point count')
        maximum = network.get(prefix + 'max_points')
        if maximum is not None and int(maximum) > 0 and point_count > int(maximum):
            raise ValueError('Checkpoint Gaussian point count exceeds its saved RDC max_points budget')
        return True

    def _validate_prior_bindings(self, network, point_count, skinning_weights=None):
        prefix = 'human_gaussian.'
        names = ('point_skinning_weight', 'region_labels', 'binding_vertex_indices')
        present = [name for name in names if prefix + name in network]
        if not present:
            return
        if len(present) != len(names):
            missing = [prefix + name for name in names if name not in present]
            raise ValueError('Checkpoint FI binding buffers are incomplete. Missing ' + ', '.join(missing))

        shapes = {'point_skinning_weight': (point_count, 55),
                  'region_labels': (point_count,), 'binding_vertex_indices': (point_count,)}
        for name, shape in shapes.items():
            value = network[prefix + name]
            if not torch.is_tensor(value) or tuple(value.shape) != shape:
                raise ValueError('Checkpoint ' + prefix + name + ' must have shape ' + str(shape))
            if not torch.isfinite(value).all().item():
                raise ValueError('Checkpoint ' + prefix + name + ' must contain finite values')

        weights = network[prefix + 'point_skinning_weight']
        labels = network[prefix + 'region_labels']
        vertices = network[prefix + 'binding_vertex_indices']
        integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
        if not weights.is_floating_point():
            raise ValueError('Checkpoint FI skinning weights must be floating-point values')
        if labels.dtype not in integer_dtypes or vertices.dtype not in integer_dtypes:
            raise ValueError('Checkpoint FI region labels and vertex indices must have integer dtype')

        # A legacy checkpoint saved after loading contains this initialized group.
        legacy = labels.dtype != torch.uint8 and torch.all(labels == -1).item()
        if legacy:
            if torch.count_nonzero(weights).item() or torch.count_nonzero(vertices).item():
                raise ValueError('Checkpoint legacy FI sentinel requires zero weights and zero vertex indices')
            return
        if torch.any((labels < 0) | (labels > 3)).item():
            raise ValueError('Checkpoint FI region labels must all be in [0, 3], or all -1 for legacy data')
        if torch.any(weights < 0).item() or not torch.allclose(
                weights.sum(dim=1), torch.ones(point_count, dtype=weights.dtype, device=weights.device),
                rtol=1e-4, atol=1e-5):
            raise ValueError('Checkpoint FI skinning weights must be nonnegative and sum to one per Gaussian')
        if torch.any(vertices < 0).item():
            raise ValueError('Checkpoint FI binding vertex indices must be nonnegative')
        if torch.is_tensor(skinning_weights) and skinning_weights.ndim == 2:
            if torch.any(vertices >= skinning_weights.shape[0]).item():
                raise ValueError('Checkpoint FI binding vertex index exceeds the SMPL-X vertex count')

    def _load_network(self, model, network, checkpoint_epoch=None, preserve_dataset_smplx=False):
        # Dataset-specific SMPL-X entries and initialization-only buffers can differ.
        from utils.rdc import RegionAdaptiveDensityControl
        network = RegionAdaptiveDensityControl.upgrade_state_dict(network, prefix='human_gaussian.rdc.')
        expected = model.state_dict()
        if preserve_dataset_smplx:
            # Capture/frame names can collide across train/test without naming
            # the same motion (e.g. 00034 Take6). Evaluation must be driven by
            # the test dataset's fitted poses, never a training pose with a
            # coincidentally matching state-dict key. Human identity and avatar
            # parameters remain checkpoint-controlled.
            dataset_prefix = 'smplx_param_dict.smplx_params.'
            ignored = sum(name.startswith(dataset_prefix) for name in network)
            retained = sum(name.startswith(dataset_prefix) for name in expected)
            network = {name: value for name, value in network.items()
                       if not name.startswith(dataset_prefix)}
            self.logger.info('Preserving %d dataset SMPL-X pose/expression entries; '
                             'ignoring %d checkpoint motion entries for evaluation.' % (retained, ignored))
        msr_prefix = 'human_gaussian.msr.'
        expects_msr = any(name.startswith(msr_prefix) for name in expected)
        refinement_kind = self._validate_spatial_refinement(network, checkpoint_epoch)
        reinitialize_msr = expects_msr and refinement_kind == 'legacy'
        if expects_msr and refinement_kind == 'absent':
            raise ValueError('Checkpoint is missing both versioned MSR state and a complete legacy attention group')
        if reinitialize_msr and checkpoint_epoch != 0:
            raise ValueError('Legacy MSR migration requires an explicit epoch-0 checkpoint')
        if reinitialize_msr:
            network = {name: value for name, value in network.items()
                       if not any(name.startswith('human_gaussian.' + group + '.') for group in
                                  ('query_proj', 'context_proj', 'attn', 'out_proj', 'pts_embedder'))}
            self.logger.warning('Migrating epoch-0 legacy attention to repaired MSR with identity initialization. '
                                'Gaussian, FI and RDC state are preserved; legacy refinement weights '
                                'and their optimizer state are not transferred.')
        required = {name for name, _ in model.named_parameters()
                    if name.startswith('human_gaussian.')
                    and not name.startswith('human_gaussian.smplx_layer.')
                    and not (reinitialize_msr and name.startswith(msr_prefix))}
        missing_params = required - network.keys()
        if missing_params:
            raise ValueError('Checkpoint is missing Gaussian parameters: ' + ', '.join(sorted(missing_params)))
        prefix = 'human_gaussian.'
        self._validate_prior_bindings(network, int(expected[prefix + 'point_num'].item()),
                                      expected.get(prefix + 'skinning_weight'))
        has_rdc = self._validate_density_control(network, int(expected[prefix + 'point_num'].item()))
        rdc_prefix = prefix + 'rdc.'
        expected_rdc = {name for name in expected if name.startswith(rdc_prefix)}
        if has_rdc:
            saved_rdc = {name for name in network if name.startswith(rdc_prefix)}
            if saved_rdc != expected_rdc:
                raise ValueError('Checkpoint RDC buffers differ from the model state schema')
            self.logger.info('Restoring complete RDC state, including saved schedule, regional constants, '
                             'threshold history and point budget.')
        elif expected_rdc:
            self.logger.warning('Legacy checkpoint has no RDC state. Using initialized RDC configuration '
                                'and deriving regional statistics from subsequent observed gradients; '
                                'historical threshold progress is unavailable.')
        missing = expected.keys() - network.keys()
        unexpected = network.keys() - expected.keys()
        if missing:
            self.logger.warning('Using initialized values for %d checkpoint keys. Sample keys: %s' % (len(missing), ', '.join(sorted(missing)[:8])))
        if unexpected:
            self.logger.warning('Ignoring unused checkpoint keys (%d). Sample keys: %s' % (len(unexpected), ', '.join(sorted(unexpected)[:8])))
        expected.update({name: value for name, value in network.items() if name in expected})
        model.load_state_dict(expected, strict=True)

    @staticmethod
    def _optimizer_state_compatible(checkpoint, model_epoch, optimizer):
        saved_groups = checkpoint.get('optimizer', {}).get('param_groups', [])
        if checkpoint.get('reinitialize_msr', False) or not saved_groups:
            return False
        same_stage = (checkpoint['epoch'] == 0) == (model_epoch == 0)
        group_schema = lambda groups: [(group.get('name'), len(group['params'])) for group in groups]
        return same_stage and group_schema(saved_groups) == group_schema(optimizer.param_groups)

    @abc.abstractmethod
    def _make_batch_generator(self):
        return

    @abc.abstractmethod
    def _make_model(self):
        return

class Trainer(Base):
    
    def __init__(self):
        super(Trainer, self).__init__(log_name = 'train_logs.txt')

    def get_optimizer(self, optimizable_params):
        optimizer = torch.optim.Adam(optimizable_params, lr=0.0, eps=1e-15)
        return optimizer
    
    def set_lr(self, cur_itr, tot_itr):
        for param_group in self.optimizer.param_groups:
            if 'human' in param_group['name']:
                if (cur_itr > 0.75 * tot_itr) and (cur_itr <= 0.95 * tot_itr):
                    param_group['lr'] = cfg.lr / 10
                elif (cur_itr > 0.95 * tot_itr):
                    param_group['lr'] = cfg.lr / 100
            elif 'smplx' in param_group['name']:
                lr = cfg.smplx_param_lr
                if 'hand' in param_group['name']:
                    lr = cfg.smplx_hand_param_lr
                if (cur_itr > 0.75 * tot_itr) and (cur_itr <= 0.95 * tot_itr):
                    param_group['lr'] = lr / 10
                elif (cur_itr > 0.95 * tot_itr):
                    param_group['lr'] = lr / 100

    def _make_batch_generator(self):
        # data load and construct batch generator
        self.logger.info("Creating dataset...")
        trainset_loader = eval(cfg.dataset)(transforms.ToTensor(), 'train')
        self.itr_per_epoch = math.ceil(len(trainset_loader) / cfg.num_gpus / cfg.batch_size)
        self.batch_generator = DataLoader(dataset=trainset_loader, batch_size=cfg.num_gpus*cfg.batch_size, shuffle=True, num_workers=cfg.num_thread, pin_memory=True)
        self.smplx_params = trainset_loader.smplx_params

    def _make_model(self, epoch=None):
        checkpoint = None
        if cfg.continue_train:
            if epoch is None:
                checkpoint = self.load_model()
            else:
                model_path = osp.join(cfg.model_dir, 'snapshot_%d.pth' % (epoch - 1))
                checkpoint = self._load_checkpoint(model_path)
        start_epoch = checkpoint['epoch'] + 1 if checkpoint is not None else 0
        model_epoch = start_epoch if epoch is None else max(epoch, start_epoch)
        point_num = None
        if checkpoint is not None:
            point_num = int(checkpoint['network']['human_gaussian.point_num'].item())
        model = get_model(self.smplx_params, model_epoch, point_num)
        if checkpoint is not None:
            self._load_network(model, checkpoint['network'], checkpoint_epoch=checkpoint['epoch'])
        model = DataParallel(model).cuda()
        optimizer = self.get_optimizer(model.module.optimizable_params)

        if checkpoint is not None:
            saved_optimizer = checkpoint.get('optimizer', {})
            if self._optimizer_state_compatible(checkpoint, model_epoch, optimizer):
                optimizer.load_state_dict(saved_optimizer)
                self.logger.info('Restored optimizer state for the same training stage.')
            else:
                self.logger.info('Created a new optimizer for the training stage or parameter groups.')
        model.train()
        for module in model.module.eval_modules:
            module.eval()

        self.start_epoch = start_epoch
        self.model = model
        self.optimizer = optimizer

    def save_model(self, state, epoch):
        file_path = osp.join(cfg.model_dir, 'snapshot_{}.pth'.format(epoch))
        descriptor, temporary_path = tempfile.mkstemp(dir=cfg.model_dir, prefix='.snapshot_', suffix='.tmp')
        try:
            with os.fdopen(descriptor, 'wb') as temporary_file:
                torch.save(state, temporary_file)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, file_path)
        finally:
            if osp.exists(temporary_path):
                os.unlink(temporary_path)
        self.logger.info('Write snapshot into ' + file_path)

    def load_model(self):
        candidates = []
        for model_path in glob.glob(osp.join(cfg.model_dir, 'snapshot_*.pth')):
            match = re.fullmatch(r'snapshot_(\d+)\.pth', osp.basename(model_path))
            if match:
                candidates.append((int(match.group(1)), model_path))
        if not candidates:
            raise FileNotFoundError('No snapshot_<epoch>.pth checkpoints found in ' + cfg.model_dir)
        _, model_path = max(candidates)
        return self._load_checkpoint(model_path)

class Tester(Base):
    def __init__(self, test_epoch):
        super(Tester, self).__init__(log_name = 'test_logs.txt')
        self.test_epoch = int(test_epoch)

    def _make_batch_generator(self):
        # data load and construct batch generator
        self.logger.info("Creating dataset...")
        testset_loader = eval(cfg.dataset)(transforms.ToTensor(), 'test')
        batch_generator = DataLoader(dataset=testset_loader, batch_size=cfg.num_gpus*cfg.batch_size, shuffle=False, num_workers=cfg.num_thread, pin_memory=True)
        
        self.testset = testset_loader
        self.batch_generator = batch_generator
        self.smplx_params = testset_loader.smplx_params

    def _make_model(self):
        model_path = osp.join(cfg.model_dir, 'snapshot_%d.pth' % self.test_epoch)
        if not osp.isfile(model_path):
            raise FileNotFoundError('Cannot find model at ' + model_path)
        checkpoint = self._load_checkpoint(model_path)
        point_num = int(checkpoint['network']['human_gaussian.point_num'].item())
        self.logger.info('Creating graph...')
        self.model_epoch = checkpoint['epoch']
        model = get_model(self.smplx_params, self.model_epoch, point_num)
        self._load_network(model, checkpoint['network'], checkpoint_epoch=checkpoint['epoch'],
                           preserve_dataset_smplx=True)
        model = DataParallel(model).cuda()
        model.eval()
        self.model = model
