import torch
import torch.nn as nn
from torch.nn import functional as F
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix, matrix_to_quaternion, quaternion_to_matrix, axis_angle_to_matrix, matrix_to_axis_angle
from pytorch3d.ops import knn_points
from utils.transforms import eval_sh, RGB2SH, get_fov, get_view_matrix, get_proj_matrix
from utils.smpl_x import smpl_x
from utils.smplx.smplx.lbs import batch_rigid_transform
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from pytorch3d.structures import Meshes
from config import cfg
import copy
from plyfile import PlyData, PlyElement
import pickle
import json
import hashlib
import numpy as np
from utils.flame import flame
import math
import os.path as osp
from pathlib import Path
from utils.gaussian_prior import load_gaussian_prior, register_gaussian_prior, transform_gaussian_covariances
from utils.hand_registration import refine_hand_registration, HAND_REGISTRATION_VERSION
from utils.prior_binding import bind_prior_to_mesh, predefined_vertex_region_labels, transfer_vertex_region_labels
from utils.prior_semantics import render_prior_views, render_torso_views, segment_images, backproject_torso_clothing, VIEW_NAMES
from utils.rdc import RegionAdaptiveDensityControl
from nets.msr import MotionSpatialRefinement

def cat_params_to_optimizer(params_new, optimizer):
    optimizable_params = {}
    for group in optimizer.param_groups:
        if group['name'] not in params_new:
            continue
        param_new = params_new[group['name']]
        stored_state = optimizer.state.get(group['params'][0], None)
        if stored_state is not None:
            stored_state['exp_avg'] = torch.cat((stored_state['exp_avg'], torch.zeros_like(param_new)))
            stored_state['exp_avg_sq'] = torch.cat((stored_state['exp_avg_sq'], torch.zeros_like(param_new)))

            del optimizer.state[group['params'][0]]
            group['params'][0] = nn.Parameter(torch.cat((group['params'][0], param_new)).requires_grad_(True))
            optimizer.state[group['params'][0]] = stored_state

            optimizable_params[group['name']] = group['params'][0]
        else:
            group['params'][0] = nn.Parameter(torch.cat((group['params'][0], param_new)).requires_grad_(True))
            optimizable_params[group['name']] = group['params'][0]
    return optimizable_params

def prune_params_from_optimizer(param_names, is_valid, optimizer):
    optimizable_params = {}
    for group in optimizer.param_groups:
        if group['name'] not in param_names:
            continue
        stored_state = optimizer.state.get(group['params'][0], None)
        if stored_state is not None:
            stored_state['exp_avg'] = stored_state['exp_avg'][is_valid]
            stored_state['exp_avg_sq'] = stored_state['exp_avg_sq'][is_valid]

            del optimizer.state[group['params'][0]]
            group['params'][0] = nn.Parameter((group['params'][0][is_valid].requires_grad_(True)))
            optimizer.state[group['params'][0]] = stored_state

            optimizable_params[group['name']] = group['params'][0]
        else:
            group['params'][0] = nn.Parameter(group['params'][0][is_valid].requires_grad_(True))
            optimizable_params[group['name']] = group['params'][0]
    return optimizable_params

def replace_param_from_optimizer(param, name, optimizer):
    optimizable_params = {}
    for group in optimizer.param_groups:
        if group['name'] == name:
            stored_state = optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state['exp_avg'] = torch.zeros_like(param)
                stored_state['exp_avg_sq'] = torch.zeros_like(param)
                del optimizer.state[group['params'][0]]

            group['params'][0] = nn.Parameter(param.requires_grad_(True))
            if stored_state is not None:
                optimizer.state[group['params'][0]] = stored_state
            optimizable_params[group['name']] = group['params'][0]
    return optimizable_params


class HumanGaussian(nn.Module):
    def __init__(self):
        super(HumanGaussian, self).__init__()

        self.smplx_layer = copy.deepcopy(smpl_x.layer[cfg.smplx_gender]).cuda()
        self.shape_param = nn.Parameter(smpl_x.shape_param.float().cuda())
        self.joint_offset = nn.Parameter(smpl_x.joint_offset.float().cuda())

        self.mean_3d = nn.Parameter(torch.empty(0).cuda())
        self.scale = nn.Parameter(torch.empty(0).cuda())
        self.rotation = nn.Parameter(torch.empty(0).cuda())
        self.opacity = nn.Parameter(torch.empty(0).cuda())
        self.rgb = nn.Parameter(torch.empty(0).cuda())
        self.rdc = RegionAdaptiveDensityControl(
            start_step=cfg.densify_start_itr, end_step=cfg.densify_end_itr,
            update_interval=cfg.densify_interval, iu=cfg.rdc_region_upper_timestamps,
            grad_std_factor=cfg.rdc_grad_std_factor, scale_std_factor=cfg.rdc_scale_std_factor,
            grad_estimator=cfg.rdc_grad_estimator, grad_window=cfg.rdc_grad_window,
            max_points=cfg.rdc_max_points, screen_radius_max=cfg.rdc_screen_radius_max,
            world_scale_fraction=cfg.rdc_world_scale_fraction,
            split_scale_divisor=cfg.rdc_split_scale_divisor,
            screen_pruning_enabled=cfg.rdc_screen_pruning_enabled,
            world_pruning_enabled=cfg.rdc_world_pruning_enabled).cuda()

        self.msr = MotionSpatialRefinement().cuda()

    def init(self):
        skinning_weight = self.smplx_layer.lbs_weights.float()
        prior_path = cfg.fi_prior_path or osp.join(cfg.root_dir, 'output', 'priors', cfg.subject_id, 'coarse.ply')
        prior = load_gaussian_prior(prior_path, cfg.fi_prior_encoding, cfg.fi_color_encoding)
        if int(self.rdc.max_points) > 0 and len(prior['xyz']) > int(self.rdc.max_points):
            count_before = len(prior['xyz'])
            keep = np.sort(np.argsort(-prior['opacity'][:, 0], kind='stable')[:int(self.rdc.max_points)])
            for name in ('xyz', 'scales', 'quaternions', 'opacity', 'rgb'):
                prior[name] = prior[name][keep]
            prior['metadata']['vertex_count'] = len(keep)
            prior['metadata']['point_budget'] = dict(original_count=count_before, retained_count=len(keep),
                                                     selection='highest opacity, original order retained')
        self.fi_prior_metadata = prior['metadata']
        smplx_param, posed_mesh, _, trans = self.get_smplx(use_id_info=True)
        registration_options = {}
        if prior['metadata']['declarations'].get('lgm_config') in ('big', 'small', 'tiny', 'lrm'):
            # LGM's canonical +Y/up and +Z/front frame is known. Root pose maps
            # that frame into the fitted SMPL-X reference, resolving PCA flips.
            registration_options = dict(
                orientation_hint=axis_angle_to_matrix(smplx_param['root_pose'])[0].cpu().numpy(),
                scale_estimator='height', center_mode='bbox')
        registered = register_gaussian_prior(
            prior, posed_mesh.cpu().numpy(), icp_thresholds=cfg.fi_icp_thresholds,
            icp_iterations=cfg.fi_icp_iterations,
            nonrigid_max_displacement=cfg.fi_nonrigid_max_displacement, **registration_options)
        self.rdc.scene_extent.copy_((posed_mesh.amax(0) - posed_mesh.amin(0)).norm())
        vertex_region_labels = predefined_vertex_region_labels(
            len(posed_mesh), smpl_x.face_vertex_idx,
            smpl_x.lhand_vertex_idx, smpl_x.rhand_vertex_idx)
        hand_configuration = dict(
            quality_gate_m=cfg.fi_hand_quality_gate, strength=cfg.fi_hand_strength,
            taper_radius_m=cfg.fi_hand_taper_radius,
            max_translation_m=cfg.fi_hand_max_translation,
            max_rotation_degrees=cfg.fi_hand_max_rotation_degrees)
        global_registered_xyz = registered['xyz']
        if cfg.fi_hand_refinement:
            initial_anatomy = transfer_vertex_region_labels(
                registered['xyz'], posed_mesh.cpu().numpy(), vertex_region_labels)
            registered, hand_report = refine_hand_registration(
                registered, posed_mesh.cpu().numpy(), self.smplx_layer.faces,
                {'left': smpl_x.lhand_vertex_idx, 'right': smpl_x.rhand_vertex_idx},
                skinning_weight.cpu().numpy(), source_region_labels=initial_anatomy['labels'],
                protected_vertex_ids=smpl_x.face_vertex_idx, **hand_configuration)
        else:
            hand_report = dict(algorithm_version=HAND_REGISTRATION_VERSION, enabled=False,
                               configuration=hand_configuration)
        registered['registration']['hand_local_refinement'] = hand_report
        binding = bind_prior_to_mesh(
            registered['xyz'], posed_mesh.cpu().numpy(), self.smplx_layer.faces,
            skinning_weight.cpu().numpy(), vertex_region_labels=vertex_region_labels)
        assets = {name: torch.as_tensor(registered[key], dtype=torch.float32, device='cuda')
                  for name, key in [('xyz', 'xyz'), ('scale', 'scales'), ('rotation', 'quaternions'),
                                    ('opacity', 'opacity'), ('rgb', 'rgb')]}
        output = Path(cfg.result_dir) / 'initialization'
        render_prior_views(assets, output / 'views', image_size=cfg.fi_view_size)
        views, cameras, torso_indices = render_torso_views(assets, binding['labels'], output / 'torso_views', image_size=cfg.fi_view_size)
        if cfg.fi_masks_dir is not None:
            from PIL import Image
            masks = torch.stack([torch.as_tensor(np.asarray(Image.open(
                Path(cfg.fi_masks_dir) / (name + '.png')).convert('L')).copy()) > 127 for name in VIEW_NAMES])
            parser_metadata = {'masks_dir': str(cfg.fi_masks_dir)}
        elif len(torso_indices):
            masks, parser_metadata = segment_images(views, cfg.fi_parser_model)
        else:
            masks = torch.zeros((4, cfg.fi_view_size, cfg.fi_view_size), dtype=torch.bool)
            parser_metadata = {'empty_torso': True}
        semantics = backproject_torso_clothing(assets, masks, binding['labels'], cameras)
        from PIL import Image
        (output / 'masks').mkdir(exist_ok=True)
        for name, mask in zip(VIEW_NAMES, masks):
            Image.fromarray(mask.cpu().numpy().astype(np.uint8) * 255).save(output / 'masks' / (name + '.png'))
        self.pri_num = len(prior['xyz'])
        self.register_buffer('point_num', torch.LongTensor([self.pri_num]).cuda())
        self.register_buffer('skinning_weight', skinning_weight)
        self.register_buffer('point_skinning_weight', torch.as_tensor(binding['skinning_weights'], dtype=torch.float32, device='cuda'))
        self.register_buffer('region_labels', semantics['labels'])
        self.register_buffer('binding_vertex_indices', torch.as_tensor(binding['vertex_indices'], device='cuda'))

        self.register_buffer('radius_max', torch.zeros((self.pri_num)).float().cuda())
        self.register_buffer('xyz_grad_accum', torch.zeros((self.pri_num,1)).float().cuda())
        self.register_buffer('track_cnt', torch.zeros((self.pri_num,1)).float().cuda())


        self.flag = 1

        self.register_buffer('cam_dist_trans', torch.zeros((3)).float().cuda())
        self.register_buffer('cam_dist_radius', torch.zeros((1)).float().cuda())

        mesh_neutral_pose, _, _, transform_mat_neutral_pose = self.get_neutral_pose_human(jaw_zero_pose=True, use_id_info=True)
        joint_zero_pose = self.get_zero_pose_human()
        transform_mat_joint = self.get_transform_mat_joint(transform_mat_neutral_pose, joint_zero_pose, smplx_param)
        transform_mat_vertex = self.get_transform_mat_vertex(transform_mat_joint, self.binding_vertex_indices, int(self.point_num))
        transform_mat_vertex  = torch.inverse(transform_mat_vertex)
        transformed_mean_3d = self.lbs(
            assets['xyz'],
            transform_mat_vertex, 
            torch.zeros_like(assets['xyz']),
            int(self.point_num)
        )
        self.mean_3d = nn.Parameter(transformed_mean_3d)
        canonical_scale, canonical_rotation = transform_gaussian_covariances(
            registered['scales'], registered['quaternions'], transform_mat_vertex[:, :3, :3].cpu().numpy())
        self.scale = nn.Parameter(torch.as_tensor(np.log(canonical_scale), dtype=torch.float32, device='cuda'))
        self.rotation = nn.Parameter(matrix_to_rotation_6d(quaternion_to_matrix(
            torch.as_tensor(canonical_rotation, dtype=torch.float32, device='cuda'))))
        self.opacity = nn.Parameter(torch.logit(assets['opacity'].clamp(1e-6, 1 - 1e-6)))
        self.rgb = nn.Parameter(assets['rgb'])
        self.rdc.initialize_geometry(self.scale.detach().exp(), self.region_labels)
        self.register_buffer('trans', trans)
        self.register_buffer('pripose_mean3d', posed_mesh)
        region_colors = assets['rgb'].new_tensor([[0.9, 0.2, 0.2], [1.0, 0.7, 0.1],
                                                  [0.2, 0.45, 0.95], [0.2, 0.8, 0.35]])
        render_prior_views(dict(assets, rgb=region_colors[semantics['labels']]),
                           output / 'regions', image_size=cfg.fi_view_size)
        forward_skinning = torch.linalg.inv(transform_mat_vertex)
        roundtrip_xyz = self.lbs(self.mean_3d, forward_skinning, torch.zeros_like(assets['xyz']), self.pri_num)
        canonical_factors = quaternion_to_matrix(matrix_to_quaternion(rotation_6d_to_matrix(self.rotation))) * self.scale.exp()[:, None, :]
        posed_factors = torch.bmm(forward_skinning[:, :3, :3], canonical_factors)
        target_factors = quaternion_to_matrix(assets['rotation']) * assets['scale'][:, None, :]
        covariance_error = (posed_factors @ posed_factors.transpose(1, 2)
                            - target_factors @ target_factors.transpose(1, 2)).abs().max()
        partition_sources = {}
        for name in ('SMPL-X__FLAME_vertex_ids.npy', 'MANO_SMPLX_vertex_ids.pkl'):
            path = Path(cfg.human_model_path) / 'smplx' / name
            partition_sources[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        anatomy = dict(
            method=binding['semantic_method'], k=1,
            coordinate_space='registered Gaussian centers and source-frame posed SMPL-X, translation removed',
            head_definition='fixed FLAME to SMPL-X vertex IDs (includes neck)',
            hands_definition='fixed left/right MANO to SMPL-X vertex IDs',
            torso_definition='remaining original SMPL-X vertices',
            partition_sources=partition_sources,
            template_region_counts={name: int((vertex_region_labels == index).sum())
                                    for index, name in enumerate(('head', 'hands', 'torso'))},
            base_region_counts={name: int((binding['labels'] == index).sum())
                                for index, name in enumerate(('head', 'hands', 'torso'))},
            mean_distance=float(binding['semantic_distances'].mean()),
            max_distance=float(binding['semantic_distances'].max()),
            skinning_correspondence='independent triangle barycentric interpolation',
            exact_author_partition_verified=False)
        report = dict(prior=prior['metadata'], registration=registered['registration'], parser=parser_metadata,
                      anatomical_assignment=anatomy,
                      reference=self.fi_reference, region_counts={name: int((semantics['labels'] == index).sum())
                          for index, name in enumerate(['head', 'hands', 'torso', 'clothes'])},
                      binding=dict(method='nearest of 32 centroid-candidate triangles, barycentric skinning',
                                   mean_distance=float(binding['distances'].mean()),
                                   max_distance=float(binding['distances'].max())),
                      inverse_skinning_roundtrip=dict(max_position_error=float((roundtrip_xyz - assets['xyz']).abs().max()),
                                                     max_covariance_error=float(covariance_error)),
                      semantics=dict(visible_points=int((semantics['support_weight'] > 1e-8).sum()),
                                     mask_pixel_counts=[int(mask.sum()) for mask in masks],
                                     clothing_threshold=0.5, weighting='torso-only rasterizer color derivative alpha*T',
                                     rendered_subset='base_labels == 2', torso_points=len(torso_indices)))
        (output / 'report.json').write_text(json.dumps(report, indent=2))
        (output / 'hand_refinement.json').write_text(
            json.dumps(hand_report, indent=2, allow_nan=False) + '\n')
        if cfg.fi_hand_refinement:
            np.savez_compressed(output / 'hand_local_registration.npz',
                                corrected_mask=registered['hand_corrected_mask'],
                                offsets=registered['hand_local_offsets'],
                                jacobians=registered['hand_local_jacobians'],
                                original_registered_xyz=global_registered_xyz,
                                refined_registered_xyz=registered['xyz'])
        np.savez_compressed(output / 'correspondence.npz', face_indices=binding['face_indices'],
                            barycentric=binding['barycentric'], skinning_weights=binding['skinning_weights'],
                            base_labels=binding['labels'], vertex_region_labels=vertex_region_labels,
                            semantic_vertex_indices=binding['semantic_vertex_indices'],
                            semantic_distances=binding['semantic_distances'],
                            labels=semantics['labels'].cpu().numpy(), clothing_score=semantics['clothing_score'].cpu().numpy(),
                            support_weight=semantics['support_weight'].cpu().numpy(),
                            vertex_indices=binding['vertex_indices'])
        np.savez_compressed(output / 'registered_prior.npz', xyz=registered['xyz'], scales=registered['scales'],
                            quaternions=registered['quaternions'], rgb=registered['rgb'], opacity=registered['opacity'],
                            jacobians=registered['jacobians'], nonrigid_offsets=registered['nonrigid_offsets'],
                            target_mesh=posed_mesh.cpu().numpy())


    def init_from_point_num(self, point_num):
        # upsample mesh and other assets
        xyz, mesh_neutral_pose_wo_sample , _ ,  _ = self.get_neutral_pose_human(jaw_zero_pose=False, use_id_info=False)
        skinning_weight = self.smplx_layer.lbs_weights.float()

        self.register_buffer('trans', torch.zeros((1, 3)).float().cuda())

        self.mean_3d = nn.Parameter(torch.zeros((point_num,3)).float().cuda())
        self.scale = nn.Parameter(torch.zeros((point_num,3)).float().cuda())
        self.rotation = nn.Parameter(torch.zeros((point_num,6)).float().cuda())
        self.rgb = nn.Parameter(torch.zeros((point_num,3)).float().cuda())
        self.opacity = nn.Parameter(torch.zeros((point_num,1)).float().cuda())

        self.register_buffer('skinning_weight', skinning_weight)
        self.register_buffer('point_skinning_weight', torch.zeros((point_num, smpl_x.joint_num), device='cuda'))
        self.register_buffer('region_labels', torch.full((point_num,), -1, dtype=torch.long, device='cuda'))
        self.register_buffer('binding_vertex_indices', torch.zeros(point_num, dtype=torch.long, device='cuda'))

        #gaussian adjust
        self.register_buffer('radius_max', torch.zeros((point_num)).float().cuda())
        self.register_buffer('xyz_grad_accum', torch.zeros((point_num,1)).float().cuda())
        self.register_buffer('track_cnt', torch.zeros((point_num,1)).float().cuda())
        self.register_buffer('cam_dist_trans', torch.zeros((3)).float().cuda())
        self.register_buffer('cam_dist_radius', torch.zeros((1)).float().cuda())
        self.register_buffer('point_num', torch.LongTensor([point_num]).cuda())
        self.flag = 1

    def get_optimizable_params(self, epoch):
        refinement = epoch >= 1
        # Appearance and identity are fixed after density control; base spatial
        # attributes and the motion network remain optimizable in stage two.
        for parameter in (self.rgb, self.opacity, self.shape_param, self.joint_offset):
            parameter.requires_grad_(not refinement)
        self.msr.requires_grad_(refinement)
        groups = [
            {'params': [self.mean_3d], 'name': 'mean_3d', 'lr': cfg.position_lr_init},
            {'params': [self.scale], 'name': 'scale', 'lr': cfg.scale_lr},
            {'params': [self.rotation], 'name': 'rotation', 'lr': cfg.rotation_lr},
        ]
        if refinement:
            groups.append({'params': self.msr.parameters(), 'name': 'msr', 'lr': cfg.msr_lr})
        else:
            groups += [
                {'params': [self.shape_param], 'name': 'shape_param_human', 'lr': cfg.lr},
                {'params': [self.joint_offset], 'name': 'joint_offset_human', 'lr': cfg.lr},
                {'params': [self.opacity], 'name': 'opacity', 'lr': cfg.opacity_lr},
                {'params': [self.rgb], 'name': 'rgb', 'lr': 0.001},
            ]
        return groups

    def track_stats(self, mean_2d_grad, do_update):
        mean_2d_grad = mean_2d_grad[0:int(self.point_num)]
        self.xyz_grad_accum[do_update,:] += torch.norm(mean_2d_grad[do_update,:2], dim=1, keepdim=True)
        self.track_cnt[do_update,:] += 1

    def _rdc_labels(self):
        if torch.all(self.region_labels >= 0):
            return self.region_labels
        # Old checkpoints do not contain clothing provenance. Keep their LBS
        # fallback and classify only head/hands/rest for density decisions.
        _, hands, heads, _ = self.get_mask()
        labels = torch.full_like(self.region_labels, 2)
        labels[hands] = 1
        labels[heads] = 0
        return labels

    def observe_rdc(self, gradients, visible, step):
        self.rdc.observe(gradients, self.scale.detach().exp(), self._rdc_labels(), visible, step)

    @torch.no_grad()
    def densify_and_prune(self, screen_size_max, optimizer, cur_itr):
        count_before = int(self.point_num)
        gradients = torch.nan_to_num(self.xyz_grad_accum / self.track_cnt.clamp_min(1),
                                     nan=0.0, posinf=0.0, neginf=0.0)
        observed = self.track_cnt[:, 0] > 0
        if float(self.rdc.scene_extent) <= 0:
            self.rdc.scene_extent.copy_((self.mean_3d.amax(0) - self.mean_3d.amin(0)).norm().clamp_min(1e-6))
        prune = self.opacity.sigmoid()[:, 0] < cfg.opacity_min
        if bool(self.rdc.screen_pruning_enabled) and screen_size_max is not None:
            prune |= self.radius_max > screen_size_max
        world_limit = self.rdc.scene_extent * self.rdc.world_scale_fraction
        if bool(self.rdc.world_pruning_enabled):
            prune |= self.scale.exp().amax(1) > world_limit
        # Always preserve one point so an unexpectedly empty mask is recoverable.
        if prune.all():
            prune[self.opacity[:, 0].argmax()] = False
        # Oversized historical priors are also brought within the saved budget.
        survivors = torch.where(~prune)[0]
        budget = int(self.rdc.max_points)
        if budget > 0 and len(survivors) > budget:
            ranked = torch.argsort(self.opacity[survivors, 0], descending=True, stable=True)
            prune[survivors[ranked[budget:]]] = True
        pruned_count = int(prune.sum())
        gradients, observed = gradients[~prune], observed[~prune]
        if pruned_count:
            self.prune_points(prune, optimizer)
        labels = self._rdc_labels()
        decision = self.rdc.update(gradients, self.scale.exp(), labels, observed, cur_itr)
        clone = decision['clone_mask']
        split = decision['split_mask']
        candidates = torch.where(clone | split)[0]
        requested = len(candidates)
        # A clone adds one point and a two-child split replaces one with two:
        # each selected parent costs exactly one final point, with no overshoot.
        capacity = max(0, budget - int(self.point_num)) if budget > 0 else len(candidates)
        if len(candidates) > capacity:
            score = gradients[:, 0] / decision['gradient_threshold'].clamp_min(1e-12)
            order = torch.argsort(score[candidates], descending=True, stable=True)
            candidates = candidates[order[:capacity]]
        accepted = torch.zeros_like(clone)
        accepted[candidates] = True
        clone_indices = torch.where(clone & accepted)[0]
        split_indices = torch.where(split & accepted)[0]
        self.clone_points(gradients, optimizer, selected_indices=clone_indices)
        self.split_points(gradients, optimizer, selected_indices=split_indices)
        # Old points retain radii until all pruning decisions have consumed them.
        self.radius_max.zero_()
        self.xyz_grad_accum.zero_()
        self.track_cnt.zero_()
        self.idx, _, _, _ = self.get_mask()
        self.flag = 0
        event = dict(step=int(cur_itr), before=count_before, pruned=pruned_count,
                     requested_parents=requested, cloned=len(clone_indices), split=len(split_indices),
                     budget_rejected=requested-len(candidates), after=int(self.point_num),
                     point_budget=budget if budget > 0 else None, budget_enabled=budget > 0,
                     region_counts=[int((self._rdc_labels() == region).sum()) for region in range(4)],
                     state={name: value.detach().cpu().tolist() for name, value in self.rdc.state_dict().items()})
        directory = Path(cfg.result_dir) / 'rdc'
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(event) + '\n')
        (directory / 'state.json').write_text(json.dumps(self.rdc.export_state(), indent=2) + '\n')
        return event

    def clone_points(self, grad, optimizer, lambda_pos_grad=0.0, selected_indices=None):
        if selected_indices is None:
            raise ValueError('RDC cloning requires indices from the shared four-region decision')
        if len(selected_indices) == 0:
            return
        self.densify(self.mean_3d[selected_indices], self.rgb[selected_indices], self.opacity[selected_indices],
                     self.scale[selected_indices], self.rotation[selected_indices], optimizer, selected_indices)

    def densify(self, mean_3d, rgb, opacity, scale, rotation, optimizer, parent_indices, parent_attributes=None):
        if parent_attributes is None:
            parent_attributes = {name: getattr(self, name)[parent_indices].clone() for name in
                                 ('point_skinning_weight', 'region_labels', 'binding_vertex_indices')}
        optimizable_params_new = {'mean_3d': mean_3d, 'rgb': rgb, 'opacity': opacity, 'scale': scale, 'rotation': rotation}

        optimizable_params = cat_params_to_optimizer(optimizable_params_new, optimizer)
        self.point_num[:] = optimizable_params['mean_3d'].shape[0]
        self.mean_3d = optimizable_params['mean_3d']
        self.rgb = optimizable_params['rgb']
        self.opacity = optimizable_params['opacity']
        self.scale = optimizable_params['scale']
        self.rotation = optimizable_params['rotation']

        for name, values in parent_attributes.items():
            setattr(self, name, torch.cat((getattr(self, name), values)))

        self.radius_max = torch.cat((self.radius_max, self.radius_max.new_zeros(len(parent_indices))))
        self.xyz_grad_accum = torch.cat((self.xyz_grad_accum, self.xyz_grad_accum.new_zeros((len(parent_indices), 1))))
        self.track_cnt = torch.cat((self.track_cnt, self.track_cnt.new_zeros((len(parent_indices), 1))))


    def split_points(self, grad, optimizer, split_factor=2, lambda_pos_grad=0.3, selected_indices=None):
        if split_factor != 2:
            raise ValueError('The saved RDC point budget uses two children per split')
        if selected_indices is None:
            raise ValueError('RDC splitting requires indices from the shared four-region decision')
        if len(selected_indices) == 0:
            return
        indices = selected_indices.repeat(split_factor)
        scales = self.scale[indices].exp()
        samples = torch.normal(mean=torch.zeros_like(scales), std=scales)
        rotation = rotation_6d_to_matrix(self.rotation[indices])
        means = self.mean_3d[indices] + torch.bmm(rotation, samples.unsqueeze(-1)).squeeze(-1)
        # New runs use the verified 0011 divisor; resumed runs use saved policy.
        additions = [means, self.rgb[indices].clone(), self.opacity[indices].clone(),
                     self.scale[indices] - math.log(float(self.rdc.split_scale_divisor)), self.rotation[indices].clone()]
        inheritance = {name: getattr(self, name)[indices].clone() for name in
                       ('point_skinning_weight', 'region_labels', 'binding_vertex_indices')}
        prune = torch.zeros(int(self.point_num), dtype=torch.bool, device=self.mean_3d.device)
        prune[selected_indices] = True
        self.prune_points(prune, optimizer)
        self.densify(*additions, optimizer, indices, parent_attributes=inheritance)

    def prune_points(self, do_prune, optimizer):
        param_names = ['mean_3d', 'rgb', 'opacity', 'scale', 'rotation']
        is_valid = ~do_prune
        optimizable_params = prune_params_from_optimizer(param_names, is_valid, optimizer)
        
        self.point_num[:] = optimizable_params['mean_3d'].shape[0]
        self.mean_3d = optimizable_params['mean_3d']
        self.rgb = optimizable_params['rgb']
        self.opacity = optimizable_params['opacity']
        self.scale = optimizable_params['scale']
        self.rotation = optimizable_params['rotation']

        self.point_skinning_weight = self.point_skinning_weight[is_valid]
        self.region_labels = self.region_labels[is_valid]
        self.binding_vertex_indices = self.binding_vertex_indices[is_valid]

        self.radius_max = self.radius_max[is_valid]
        self.xyz_grad_accum = self.xyz_grad_accum[is_valid]
        self.track_cnt = self.track_cnt[is_valid]

    def reset_opacity(self, optimizer):
        opacity_new = torch.minimum(torch.sigmoid(self.opacity), torch.ones_like(self.opacity)*0.01)
        opacity_new = torch.log(opacity_new / (1 - opacity_new)) # inverse of sigmoid
        optimizable_params = replace_param_from_optimizer(opacity_new, 'opacity', optimizer)
        self.opacity = optimizable_params['opacity']

    def get_neutral_pose_human(self, jaw_zero_pose, use_id_info):
        zero_pose = torch.zeros((1,3)).float().cuda()
        neutral_body_pose = smpl_x.neutral_body_pose.view(1,-1).cuda() # 大 pose
        zero_hand_pose = torch.zeros((1,len(smpl_x.joint_part['lhand'])*3)).float().cuda()
        zero_expr = torch.zeros((1,smpl_x.expr_param_dim)).float().cuda()
        if jaw_zero_pose:
            jaw_pose = torch.zeros((1,3)).float().cuda()
        else:
            jaw_pose = smpl_x.neutral_jaw_pose.view(1,3).cuda() # open mouth
        if use_id_info:
            shape_param = self.shape_param[None,:]
            face_offset = smpl_x.face_offset[None,:,:].float().cuda()
            joint_offset = smpl_x.get_joint_offset(self.joint_offset[None,:,:])
            #joint_offset = None
        else:
            shape_param = torch.zeros((1,smpl_x.shape_param_dim)).float().cuda()
            face_offset = None
            joint_offset = None
        output = self.smplx_layer(global_orient=zero_pose, body_pose=neutral_body_pose, left_hand_pose=zero_hand_pose, right_hand_pose=zero_hand_pose, jaw_pose=jaw_pose, leye_pose=zero_pose, reye_pose=zero_pose, expression=zero_expr, betas=shape_param, face_offset=face_offset, joint_offset=joint_offset)
        
        mesh_neutral_pose = output.vertices[0] # 大 pose human
        mesh_neutral_pose_upsampled = smpl_x.upsample_mesh(mesh_neutral_pose) # 大 pose human
        joint_neutral_pose = output.joints[0][:smpl_x.joint_num,:] # 大 pose human

        # compute transformation matrix for making 大 pose to zero pose
        neutral_body_pose = neutral_body_pose.view(len(smpl_x.joint_part['body'])-1,3)
        zero_hand_pose = zero_hand_pose.view(len(smpl_x.joint_part['lhand']),3)
        neutral_body_pose_inv = matrix_to_axis_angle(torch.inverse(axis_angle_to_matrix(neutral_body_pose)))
        jaw_pose_inv = matrix_to_axis_angle(torch.inverse(axis_angle_to_matrix(jaw_pose)))
        pose = torch.cat((zero_pose, neutral_body_pose_inv, jaw_pose_inv, zero_pose, zero_pose, zero_hand_pose, zero_hand_pose)) 
        pose = axis_angle_to_matrix(pose)
        _, transform_mat_neutral_pose = batch_rigid_transform(pose[None,:,:,:], joint_neutral_pose[None,:,:], self.smplx_layer.parents)
        transform_mat_neutral_pose = transform_mat_neutral_pose[0]
        
        return mesh_neutral_pose_upsampled, mesh_neutral_pose, joint_neutral_pose, transform_mat_neutral_pose

    def get_smplx(self, use_id_info=False):
        import hashlib

        capture = cfg.fi_reference_capture
        frame = cfg.fi_reference_frame
        subject_dir = Path(cfg.subject_dir)
        declarations = getattr(self, 'fi_prior_metadata', {}).get('declarations', {})
        source_image = declarations.get('source_image')
        expected_hash = source_image.get('sha256') if isinstance(source_image, dict) else None
        if source_image is not None and (not isinstance(expected_hash, str) or len(expected_hash) != 64
                                         or any(character not in '0123456789abcdefABCDEF' for character in expected_hash)):
            raise ValueError('Prior source_image metadata must contain its SHA256 hash')
        if expected_hash is not None:
            expected_hash = expected_hash.lower()

        if capture is None and frame is None and expected_hash is None and (subject_dir / 'mesh-f00002_smplx.pkl').is_file():
            smplx_param_path = subject_dir / 'mesh-f00002_smplx.pkl'
            flame_path = subject_dir / '000002.json'
            self.fi_reference = {'capture': 'legacy_reference', 'frame': 2,
                                 'source_image_verified': False,
                                 'verification': 'Historical prior has no source-image provenance'}
        else:
            train_dir = subject_dir / 'train'
            capture_paths = sorted(path for path in train_dir.iterdir() if path.is_dir())
            if capture is not None:
                capture_path = train_dir / capture
                if not capture_path.is_dir():
                    raise FileNotFoundError('Reference training capture is missing: ' + str(capture_path))
                capture_paths = [capture_path]
            image_paths = sorted(image for capture_path in capture_paths
                                 for image in (capture_path / 'render' / 'image').glob('color_*.png'))
            if frame is not None:
                image_paths = [image for image in image_paths if int(image.stem.split('_')[1]) == frame]
            if not image_paths:
                raise FileNotFoundError('No training image matches the requested FI reference')
            if expected_hash is None:
                image_path = image_paths[0]
                verification = 'Historical prior has no source-image provenance'
            else:
                source_path = Path(source_image.get('path', '')).expanduser()
                # Prefer the original path, then its filename, before hashing other frames.
                image_paths.sort(key=lambda image: (image.resolve() != source_path.resolve(),
                                                    image.name != source_path.name, str(image)))
                image_path = None
                for candidate in image_paths:
                    digest = hashlib.sha256()
                    with candidate.open('rb') as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                            digest.update(chunk)
                    if digest.hexdigest() == expected_hash:
                        image_path = candidate
                        break
                if image_path is None:
                    raise ValueError('The requested training reference does not match the prior source-image SHA256')
                verification = 'Training image SHA256 matches prior source-image provenance'
            capture_path = image_path.parents[2]
            frame = int(image_path.stem.split('_')[1])
            smplx_param_path = capture_path / 'SMPLX' / ('mesh-f%05d_smplx.pkl' % frame)
            flame_path = capture_path / 'render' / 'flame_init' / 'flame_params' / ('%06d.json' % frame)
            self.fi_reference = {'capture': capture_path.name, 'frame': frame, 'image': str(image_path),
                                 'source_image_verified': expected_hash is not None,
                                 'source_image_sha256': expected_hash, 'verification': verification}
        for required_path in (smplx_param_path, flame_path):
            if not required_path.is_file():
                raise FileNotFoundError('Reference fitting file is missing: ' + str(required_path))

        with open(smplx_param_path, 'rb') as f:
            smplx_raw = pickle.load(f, encoding='latin1')

        with open(flame_path) as f:
            flame_param = json.load(f)
            if flame_param['is_valid']:
                expr = np.array(flame_param['expr'], dtype=np.float32)
            else:
                expr = np.zeros((flame.expr_param_dim), dtype=np.float32)

        smplx_param = {
            'root_pose': torch.from_numpy(smplx_raw['global_orient']).float().cuda().view(1, 3),
            'body_pose': torch.from_numpy(smplx_raw['body_pose'].reshape(-1, 3)).float().cuda(),
            'jaw_pose': torch.from_numpy(smplx_raw['jaw_pose']).float().cuda().view(1, 3),
            'leye_pose': torch.from_numpy(smplx_raw['leye_pose']).float().cuda().view(1, 3),
            'reye_pose': torch.from_numpy(smplx_raw['reye_pose']).float().cuda().view(1, 3),
            'lhand_pose': torch.from_numpy(smplx_raw['left_hand_pose'].reshape(-1, 3)).float().cuda(),
            'rhand_pose': torch.from_numpy(smplx_raw['right_hand_pose'].reshape(-1, 3)).float().cuda(),
            'trans': torch.from_numpy(smplx_raw['transl']).float().cuda().view(1, 3),
            'expr': torch.from_numpy(expr).float().cuda().view(1, -1)
        }

        root_pose = smplx_param['root_pose']
        body_pose = smplx_param['body_pose'].view(1, -1)
        jaw_pose = smplx_param['jaw_pose']
        leye_pose = smplx_param['leye_pose']
        reye_pose = smplx_param['reye_pose']
        lhand_pose = smplx_param['lhand_pose'].view(1, -1)
        rhand_pose = smplx_param['rhand_pose'].view(1, -1)
        expr = smplx_param['expr']
        trans = smplx_param['trans']

        if use_id_info:
            shape_param = self.shape_param[None, :]
            face_offset = smpl_x.face_offset[None, :, :].float().cuda()
            joint_offset = smpl_x.get_joint_offset(self.joint_offset[None, :, :])
        else:
            shape_param = torch.zeros((1, smpl_x.shape_param_dim)).float().cuda()
            face_offset = None
            joint_offset = None

        output = self.smplx_layer(
            global_orient=root_pose,
            body_pose=body_pose,
            left_hand_pose=lhand_pose,
            right_hand_pose=rhand_pose,
            jaw_pose=jaw_pose,
            leye_pose=leye_pose,
            reye_pose=reye_pose,
            expression=expr,
            betas=shape_param,
            face_offset=face_offset,
            joint_offset=joint_offset
        )

        mesh_pri_mean = output.vertices[0]
        joint_pri_pose = output.joints[0][:smpl_x.joint_num, :]

        return smplx_param, mesh_pri_mean, joint_pri_pose, trans


    def get_zero_pose_human(self, return_mesh=False):
        zero_pose = torch.zeros((1,3)).float().cuda()
        zero_body_pose = torch.zeros((1,(len(smpl_x.joint_part['body'])-1)*3)).float().cuda()
        zero_hand_pose = torch.zeros((1,len(smpl_x.joint_part['lhand'])*3)).float().cuda()
        zero_expr = torch.zeros((1,smpl_x.expr_param_dim)).float().cuda()
        shape_param = self.shape_param[None,:]
        face_offset = smpl_x.face_offset[None,:,:].float().cuda()
        joint_offset = smpl_x.get_joint_offset(self.joint_offset[None,:,:])
        #joint_offset = None 
        output = self.smplx_layer(global_orient=zero_pose, body_pose=zero_body_pose, left_hand_pose=zero_hand_pose, right_hand_pose=zero_hand_pose, jaw_pose=zero_pose, leye_pose=zero_pose, reye_pose=zero_pose, expression=zero_expr, betas=shape_param, face_offset=face_offset, joint_offset=joint_offset)
        
        joint_zero_pose = output.joints[0][:smpl_x.joint_num,:] # zero pose human
        if not return_mesh:
            return joint_zero_pose
        else: 
            mesh_zero_pose = output.vertices[0] # zero pose human
            mesh_zero_pose_upsampled = smpl_x.upsample_mesh(mesh_zero_pose) # zero pose human
            return mesh_zero_pose_upsampled, mesh_zero_pose, joint_zero_pose

    def get_transform_mat_joint(self, transform_mat_neutral_pose, joint_zero_pose, smplx_param):
        transform_mat_joint_1 = transform_mat_neutral_pose

        root_pose = smplx_param['root_pose'].view(1,3)
        body_pose = smplx_param['body_pose'].view(len(smpl_x.joint_part['body'])-1,3)
        jaw_pose = smplx_param['jaw_pose'].view(1,3)
        leye_pose = smplx_param['leye_pose'].view(1,3)
        reye_pose = smplx_param['reye_pose'].view(1,3)
        lhand_pose = smplx_param['lhand_pose'].view(len(smpl_x.joint_part['lhand']),3)
        rhand_pose = smplx_param['rhand_pose'].view(len(smpl_x.joint_part['rhand']),3)
        trans = smplx_param['trans'].view(1,3)

        pose = torch.cat((root_pose, body_pose, jaw_pose, leye_pose, reye_pose, lhand_pose, rhand_pose)) 
        pose = axis_angle_to_matrix(pose)
        _, transform_mat_joint_2 = batch_rigid_transform(pose[None,:,:,:], joint_zero_pose[None,:,:], self.smplx_layer.parents)
        transform_mat_joint_2 = transform_mat_joint_2[0]
        
        transform_mat_joint = torch.bmm(transform_mat_joint_2, transform_mat_joint_1)
        return transform_mat_joint
    
    def get_transform_mat_vertex(self, transform_mat_joint, nn_vertex_idxs,point_num):
        if self.point_skinning_weight.shape[0] == point_num and torch.all(self.region_labels >= 0):
            skinning_weight = self.point_skinning_weight
        else:
            skinning_weight = self.skinning_weight[nn_vertex_idxs,:]
        transform_mat_vertex = torch.matmul(skinning_weight, transform_mat_joint.view(smpl_x.joint_num,16)).view(point_num,4,4)
        return transform_mat_vertex

    def lbs(self, xyz, transform_mat_vertex, trans,point_num):
        xyz = torch.cat((xyz, torch.ones_like(xyz[:,:1])),1) # 大 pose. xyz1
        xyz = torch.bmm(transform_mat_vertex, xyz[:,:,None]).view(point_num,4)[:,:3]
        xyz = xyz + trans
        return xyz
    
    def lr_idx_to_hr_idx(self, idx):
        return idx

    def get_mask(self):
        if torch.all(self.region_labels >= 0):
            return (self.binding_vertex_indices, self.region_labels == 1,
                    self.region_labels == 0, self.region_labels >= 2)
        mesh_neutral_pose, mesh_neutral_pose_wo_upsample, _, transform_mat_neutral_pose = self.get_neutral_pose_human(
            jaw_zero_pose=True, use_id_info=True
        )

        lgm_idxs = knn_points(
            self.mean_3d[None, :, :],
            mesh_neutral_pose_wo_upsample[None, :, :],
            K=1,
            return_nn=True
        ).idx[0, :, 0]

        ori_idxs = self.lr_idx_to_hr_idx(lgm_idxs)

        rhand_idx = torch.tensor(smpl_x.rhand_vertex_idx, device=lgm_idxs.device)
        lhand_idx = torch.tensor(smpl_x.lhand_vertex_idx, device=lgm_idxs.device)
        hand_vertex_idx = torch.cat([rhand_idx, lhand_idx], dim=0)
        hand_mask = torch.isin(lgm_idxs, hand_vertex_idx)

        face_idx = torch.tensor(smpl_x.face_vertex_idx, device=lgm_idxs.device)
        face_mask = torch.isin(lgm_idxs, face_idx)

        body_mask = ~(hand_mask | face_mask)  

        return ori_idxs, hand_mask, face_mask, body_mask

    def quatProduct_batch(self,q1, q2):
        r1 = q1[:,0] # [B]
        r2 = q2[:,0]
        v1 = torch.stack((q1[:,1], q1[:,2], q1[:,3]), dim=-1) #[B,3]
        v2 = torch.stack((q2[:,1], q2[:,2], q2[:,3]), dim=-1)

        r = r1 * r2 - torch.sum(v1*v2, dim=1) # [B]
        v = r1.unsqueeze(1) * v2 + r2.unsqueeze(1) * v1 + torch.cross(v1, v2) #[B,3]
        q = torch.stack((r, v[:,0], v[:,1], v[:,2]), dim=1)

        return q
        
    def forward(self, smplx_param, epoch,cam_param=None,is_world_coord=True):
        mesh_neutral_pose, _, _, transform_mat_neutral_pose = self.get_neutral_pose_human(jaw_zero_pose=True, use_id_info=True)
        joint_zero_pose = self.get_zero_pose_human()

        rotation = matrix_to_quaternion(torch.eye(3).float().cuda()[None, :, :].repeat(int(self.point_num), 1, 1))
        # rotation = matrix_to_quaternion(rotation_6d_to_matrix(self.rotation)) 
        if self.flag:
            self.idx, hand_mask,face_mask, body_mask = self.get_mask()
            self.flag = 0
        transform_mat_joint = self.get_transform_mat_joint(transform_mat_neutral_pose, joint_zero_pose, smplx_param)
        transform_mat_vertex = self.get_transform_mat_vertex(transform_mat_joint, self.idx ,int(self.point_num))
        
        bound_prior = torch.all(self.region_labels >= 0)
        canonical_mean = self.mean_3d
        scale = self.scale.exp()
        if bound_prior or epoch >= 1:
            rotation = matrix_to_quaternion(rotation_6d_to_matrix(self.rotation))
        rgb = self.rgb
        opacity = self.opacity.sigmoid()
        offsets = {'mean_offset': None, 'scale_offset': None, 'rotation_offset': None}
        if epoch >= 1:
            refined = self.msr(self.mean_3d, smplx_param)
            canonical_mean = self.mean_3d + refined['mean_offset']
            scale = scale * refined['scale_multiplier']
            rotation = F.normalize(self.quatProduct_batch(rotation, refined['rotation_delta']), dim=1)
            offsets = {'mean_offset': refined['mean_offset'],
                       'scale_offset': refined['log_scale_offset'],
                       'rotation_offset': refined['rotation_offset']}
        transformed_mean_3d = self.lbs(canonical_mean, transform_mat_vertex,
                                       smplx_param['trans'], int(self.point_num))
        covariance = None
        if bound_prior:
            factors = torch.bmm(transform_mat_vertex[:, :3, :3], quaternion_to_matrix(rotation) * scale[:, None, :])
            covariance_matrix = torch.bmm(factors, factors.transpose(1, 2))
            covariance = torch.stack([covariance_matrix[:, 0, 0], covariance_matrix[:, 0, 1],
                                      covariance_matrix[:, 0, 2], covariance_matrix[:, 1, 1],
                                      covariance_matrix[:, 1, 2], covariance_matrix[:, 2, 2]], dim=1)
        with torch.no_grad():
            ori_mean_3d = self.mean_3d+smplx_param['trans']
        ori_rotation = rotation.detach()
        ori_opacity = opacity.detach()
        ori_scale = scale.detach()
        ori_rgb = rgb.detach()

        assets = {
                'mean_3d': transformed_mean_3d, 
                'opacity': opacity, 
                'scale': scale, 
                'rotation': rotation, 
                'rgb': rgb
                }
        if covariance is not None:
            assets['covariance'] = covariance
            assets['covariance_factor'] = factors
        ori_assets ={
                'mean_3d': ori_mean_3d, 
                'opacity': ori_opacity, 
                'scale': ori_scale, 
                'rotation': ori_rotation, 
                'rgb': ori_rgb
        }
        return assets, offsets, ori_assets ,mesh_neutral_pose , int(self.point_num)

class GaussianRenderer(nn.Module):
    def __init__(self):
        super(GaussianRenderer, self).__init__()
    
    def forward(self, gaussian_assets, img_shape, cam_param, body_num, bg=None):
        # assets for the rendering
        mean_3d = gaussian_assets['mean_3d']
        opacity = gaussian_assets['opacity']
        scale = gaussian_assets['scale']
        rotation = gaussian_assets['rotation']
        covariance = gaussian_assets.get('covariance')
        rgb = gaussian_assets['rgb']

        # create rasterizer
        fov = get_fov(cam_param['focal'], cam_param['princpt'], img_shape)
        view_matrix = get_view_matrix(cam_param['R'], cam_param['t']).permute(1,0)
        proj_matrix = get_proj_matrix(cam_param['focal'], cam_param['princpt'], img_shape, 0.01, 100, 1.0).permute(1,0)
        full_proj_matrix = torch.mm(view_matrix, proj_matrix)
        cam_pos = view_matrix.inverse()[3,:3]

        if bg is None:
            bg = torch.ones((3)).float().cuda()

        raster_settings = GaussianRasterizationSettings(
            image_height=img_shape[0],
            image_width=img_shape[1],
            tanfovx=float(torch.tan(fov[0] / 2)),
            tanfovy=float(torch.tan(fov[1] / 2)),
            bg=bg,
            scale_modifier=1.0,
            viewmatrix=view_matrix,
            projmatrix=full_proj_matrix,
            sh_degree=0,   
            campos=cam_pos,
            prefiltered=False,
            debug=False
        )

        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
        
        # prepare Gaussian position in the image space for the gradient tracking
        point_num = mean_3d.shape[0]
        mean_2d = torch.zeros((point_num, 3)).float().cuda()
        mean_2d.requires_grad = True
        mean_2d.retain_grad()

        # normal rendering (no depthmap)
        render_outputs = rasterizer(
            means3D=mean_3d,
            means2D=mean_2d,
            shs=None,
            colors_precomp=rgb,
            opacities=opacity,
            scales=scale if covariance is None else None,
            rotations=rotation if covariance is None else None,
            cov3D_precomp=covariance
        )

        render_img, radius = render_outputs[:2]
        result = {
            'img': render_img,
            'mean_2d': mean_2d,
            'is_vis': radius[0:body_num] > 0,
            'radius': radius[0:body_num]
        }
        # The local LGM rasterizer also returns depth and alpha after radii.
        if len(render_outputs) == 4:
            result['depth'] = render_outputs[2]
            result['mask'] = render_outputs[3]
        return result


class SMPLXParamDict(nn.Module):
    def __init__(self):
        super(SMPLXParamDict, self).__init__()

    # initialize SMPL-X parameters of all frames
    # used to train models from scratch
    def init(self, smplx_params):
        _smplx_params = {}
        for capture_id in smplx_params.keys():
            _smplx_params[capture_id] = nn.ParameterDict({})
            for frame_idx in smplx_params[capture_id].keys():
                _smplx_params[capture_id][str(frame_idx)] = nn.ParameterDict({})
                for param_name in ['root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'lhand_pose', 'rhand_pose', 'expr', 'trans']:
                    if 'pose' in param_name:
                        _smplx_params[capture_id][str(frame_idx)][param_name] = nn.Parameter(matrix_to_rotation_6d(axis_angle_to_matrix(smplx_params[capture_id][frame_idx][param_name].cuda())))
                    else:
                        _smplx_params[capture_id][str(frame_idx)][param_name] = nn.Parameter(smplx_params[capture_id][frame_idx][param_name].cuda())
        self.smplx_params = nn.ParameterDict(_smplx_params)

    def get_optimizable_params(self):
        optimizable_params = []
        for capture_id in self.smplx_params.keys():
            for frame_idx in self.smplx_params[capture_id].keys():
                for param_name in self.smplx_params[capture_id][frame_idx].keys():
                    optimizable_params.append({'params': [self.smplx_params[capture_id][frame_idx][param_name]], 'name': 'smplx_' + param_name + '_' + capture_id + '_' + frame_idx, 'lr': cfg.smplx_param_lr})
        return optimizable_params

    def forward(self, capture_ids, frame_idxs):
        out = []
        for capture_id, frame_idx in zip(capture_ids, frame_idxs):
            capture_id = str(capture_id)
            frame_idx = str(int(frame_idx))
            smplx_param = {}

            for param_name in self.smplx_params[capture_id][frame_idx].keys():
                if 'pose' in param_name:
                    smplx_param[param_name] = matrix_to_axis_angle(rotation_6d_to_matrix(self.smplx_params[capture_id][frame_idx][param_name]))
                else:
                    smplx_param[param_name] = self.smplx_params[capture_id][frame_idx][param_name]
            out.append(smplx_param)
        return out

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, hidden_layers=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.fcs = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim)] + [nn.Linear(hidden_dim, hidden_dim) for i in range(hidden_layers - 1)]
        )
        self.output_linear = nn.Linear(hidden_dim, output_dim)

    def forward(self, input):
        # input: B,V,d
        batch_size, N_v, input_dim = input.shape
        input_ori = input.reshape(batch_size * N_v, -1)
        h = input_ori
        for i, l in enumerate(self.fcs):
            h = self.fcs[i](h)
            h = F.relu(h)
        output = self.output_linear(h)
        output = output.reshape(batch_size, N_v, -1)

        return output


class Embedder(nn.Module):
    def __init__(self, N_freqs, input_dims=3, include_input=True) -> None:
        super().__init__()
        self.log_sampling = True
        self.periodic_fns = [torch.sin, torch.cos]
        self.max_freq = N_freqs - 1
        self.N_freqs = N_freqs
        self.include_input = include_input
        self.input_dims = input_dims
        embed_fns = []
        if self.include_input:
            embed_fns.append(lambda x: x)

        if self.log_sampling:
            freq_bands = 2. ** torch.linspace(0.,
                                              self.max_freq, steps=self.N_freqs)
        else:
            freq_bands = torch.linspace(
                2. ** 0., 2. ** self.max_freq, steps=self.N_freqs)

        for freq in freq_bands:
            for p_fn in self.periodic_fns:
                embed_fns.append(lambda x, p_fn=p_fn,
                                        freq=freq: p_fn(x * freq))
        self.embed_fns = embed_fns
        self.dim_embeded = self.input_dims * len(self.embed_fns)

    def forward(self, inputs, alpha=10.):
        output = torch.cat([fn(inputs) for fn in self.embed_fns], 2)
        start = 0
        # print(alpha)
        # if self.include_input:
        #     start = 1
        # for i in range(output.shape[1]//2):
        #     output[:, (2*i+start)*self.input_dims:(2*(i+1)+start)*self.input_dims] *= (1-math.cos(math.pi*(max(min(alpha-i, 1.), 0.))))*.5
        return output
