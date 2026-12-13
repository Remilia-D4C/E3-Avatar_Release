import os
import os.path as osp
import sys


class Config:
    # Training values recovered from config.cpython-38.pyc.
    lr = 1e-3
    warmup_itr = 100
    smplx_param_lr = 0
    end_epoch = 2
    max_sh_degree = 3
    increase_sh_degree_interval = 1000
    densify_interval = 100
    stage_iterations = 1500
    densify_end_itr = 1000
    densify_start_itr = 300
    rdc_max_points = 0  # 0 disables the point-count cap; use 60000 for the paper setting.
    rdc_region_upper_timestamps = (10, 10, 10, 10)
    rdc_grad_std_factor = 1.0
    rdc_grad_estimator = 'point_mean_std'
    rdc_grad_window = (0, 300)  # Steps 0..299, before the first density update.
    rdc_scale_std_factor = 1.0
    rdc_screen_radius_max = 20
    rdc_world_scale_fraction = 0.1
    # Adopt the measured 0011 policy: Eq.6-7, /2 split, opacity-only pruning.
    rdc_split_scale_divisor = 2.0
    rdc_screen_pruning_enabled = False
    rdc_world_pruning_enabled = False
    opacity_reset_interval = 4000
    densify_grad_thr = 0.0002
    opacity_min = 0.005
    dense_percent_thr = 0.01
    lamda_split_pos_grad = -9.0
    lamda_clone_pos_grad = 0.0
    body_alpha = 1e-5
    hand_alpha = 1e-5
    face_alpha = 1e-5
    semantic_grad = True
    percent_dense = 0.01
    densify_grad_threshold = 0.0002
    face_grad_thr = 0.0021
    hand_grad_thr = 0.0011
    body_grad_thr = 0.0002
    position_lr_init = 0.00016
    position_lr_final = 0.0000016
    position_lr_delay_mult = 0.01
    position_lr_max_steps = 30000
    feature_lr = 0.0025
    opacity_lr = 0.05
    scale_lr = 0.005
    rotation_lr = 0.001

    rgb_loss_weight = 1.0
    ssim_loss_weight = 0.005
    lpips_weight = 0.005
    msr_lr = 1e-3
    msr_mean_reg_weight = 1e-3
    msr_scale_reg_weight = 1e-3
    msr_rotation_reg_weight = 1e-3
    # Preserve the previous auxiliary joint/image ratio after removing the
    # image losses' global factor of 100. Not specified by the paper.
    joint_reg_weight = 0.01
    dataset = 'XHumans'
    num_thread = 8
    num_gpus = 1
    batch_size = 1
    smplx_gender = 'male'

    # FI distances are expressed in the fitted SMPL-X coordinate units.
    fi_prior_path = None
    fi_prior_encoding = 'auto'
    fi_color_encoding = 'auto'
    fi_reference_capture = None
    fi_reference_frame = None
    fi_icp_thresholds = (0.15, 0.08, 0.04)
    fi_icp_iterations = 15
    fi_nonrigid_max_displacement = 0.02
    # Correct severe local hand/forearm mismatch before semantic and LBS binding.
    # Disable to reproduce the earlier global-registration-only FI initialization.
    fi_hand_refinement = True
    fi_hand_quality_gate = 0.015
    fi_hand_strength = 0.8
    fi_hand_taper_radius = 0.18
    fi_hand_max_translation = 0.08
    fi_hand_max_rotation_degrees = 15.0
    fi_parser_model = 'mattmdjaga/segformer_b2_clothes'
    fi_masks_dir = None
    fi_view_size = 512

    cur_dir = osp.dirname(osp.abspath(__file__))
    root_dir = osp.dirname(cur_dir)
    data_dir = osp.join(root_dir, 'data')
    output_dir = osp.join(root_dir, 'output')
    model_dir = osp.join(output_dir, 'model_dump')
    vis_dir = osp.join(output_dir, 'vis')
    log_dir = osp.join(output_dir, 'log')
    result_dir = osp.join(output_dir, 'result')
    human_model_path = osp.join(root_dir, 'common', 'utils', 'human_model_files')
    continue_train = False
    is_warmup = True

    @property
    def subject_dir(self):
        return osp.join(self.data_dir, self.dataset, 'data', self.subject_id)

    def set_continue(self, continue_train):
        self.continue_train = continue_train

    def set_args(self, subject_id, continue_train=False, output_dir=None):
        self.subject_id = subject_id
        self.continue_train = continue_train
        if output_dir is not None:
            self.output_dir = osp.abspath(osp.expanduser(output_dir))
        self.model_dir = osp.join(self.output_dir, 'model_dump', subject_id)
        self.result_dir = osp.join(self.output_dir, 'result', subject_id)
        self.vis_dir = osp.join(self.output_dir, 'vis')
        self.log_dir = osp.join(self.output_dir, 'log')
        for directory in [self.model_dir, self.result_dir, self.vis_dir, self.log_dir]:
            os.makedirs(directory, exist_ok=True)

    def set_stage(self, itr):
        self.is_warmup = itr < self.warmup_itr


cfg = Config()

for module_dir in [osp.join(cfg.root_dir, 'common'), cfg.data_dir,
                   osp.join(cfg.data_dir, cfg.dataset)]:
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

for output_dir in [cfg.model_dir, cfg.vis_dir, cfg.log_dir, cfg.result_dir]:
    os.makedirs(output_dir, exist_ok=True)
