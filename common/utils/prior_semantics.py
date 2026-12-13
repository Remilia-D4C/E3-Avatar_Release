"""Four-view clothing parsing and visibility-weighted Gaussian backprojection."""

import json
import math
import os
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F


REGION_NAMES = {0: 'head', 1: 'hands', 2: 'torso', 3: 'clothes'}
VIEW_NAMES = ('azimuth_000', 'azimuth_090', 'azimuth_180', 'azimuth_270')
CLOTHING_NAMES = {'upperclothes', 'skirt', 'pants', 'dress', 'belt', 'scarf', 'coat', 'jacket'}
SHOE_NAMES = {'leftshoe', 'rightshoe', 'shoes', 'shoe'}


def _physical_gaussians(gaussians):
    xyz = gaussians['xyz'].detach().float().contiguous()
    count = xyz.shape[0]
    expected = {'xyz': (count, 3), 'scale': (count, 3), 'rotation': (count, 4),
                'opacity': (count, 1), 'rgb': (count, 3)}
    assets = {}
    for name, shape in expected.items():
        value = gaussians[name].detach().to(device=xyz.device, dtype=torch.float32).contiguous()
        if tuple(value.shape) != shape or not torch.isfinite(value).all().item():
            raise ValueError('Physical Gaussian ' + name + ' must be finite with shape ' + str(shape))
        assets[name] = value
    if count == 0 or (assets['scale'] <= 0).any().item():
        raise ValueError('Gaussian inputs must contain points with positive physical scales')
    if ((assets['opacity'] < 0) | (assets['opacity'] > 1)).any().item():
        raise ValueError('Physical Gaussian opacity must be in [0, 1]')
    norm = torch.linalg.vector_norm(assets['rotation'], dim=1, keepdim=True)
    if (norm == 0).any().item():
        raise ValueError('Gaussian rotation must be a nonzero wxyz quaternion')
    assets['rotation'] = (assets['rotation'] / norm).contiguous()
    return assets


def create_four_view_cameras(gaussians, image_size=512, fovy=49.1):
    """Return horizontal, Y-up orbit cameras fitted around the position bbox center."""
    if not isinstance(image_size, int) or image_size <= 0 or not 0 < fovy < 180:
        raise ValueError('image_size must be positive and fovy must be between 0 and 180 degrees')
    assets = _physical_gaussians(gaussians)
    xyz = assets['xyz']
    lower, upper = xyz.amin(dim=0), xyz.amax(dim=0)
    center = (lower + upper) / 2
    # A conservative sphere includes Gaussian support and fits at all four angles.
    extent = (upper - lower) / 2 + 3 * assets['scale'].amax()
    radius = max(float(torch.linalg.vector_norm(extent).item()), 1e-4)
    tan_half_fov = math.tan(math.radians(fovy) / 2)
    distance = 1.1 * radius / math.sin(math.radians(fovy) / 2)
    near = max((distance - radius) * 0.1, 1e-5)
    far = distance + 2 * radius
    projection = xyz.new_zeros((4, 4))
    projection[0, 0] = projection[1, 1] = 1 / tan_half_fov
    projection[2, 2] = (far + near) / (far - near)
    projection[3, 2] = -(far * near) / (far - near)
    projection[2, 3] = 1
    cameras = []
    for azimuth in (0, 90, 180, 270):
        angle = math.radians(azimuth)
        position = center + xyz.new_tensor([math.sin(angle), 0, math.cos(angle)]) * distance
        # OpenGL orbit convention, followed by the Y/Z flips used by LGM inference.
        backward = F.normalize(position - center, dim=0)
        right = F.normalize(torch.linalg.cross(xyz.new_tensor([0., 1., 0.]), backward), dim=0)
        up = torch.linalg.cross(backward, right)
        pose = torch.eye(4, dtype=xyz.dtype, device=xyz.device)
        pose[:3, :3] = torch.stack((right, -up, -backward), dim=1)
        pose[:3, 3] = position
        view = torch.linalg.inv(pose).transpose(0, 1).contiguous()
        cameras.append({
            'view': view, 'view_projection': (view @ projection).contiguous(),
            'position': position.contiguous(), 'image_size': image_size,
            'tan_half_fov': tan_half_fov, 'azimuth': azimuth, 'elevation': 0,
            'target': center, 'near': near, 'far': far,
        })
    return cameras


def _render(assets, camera, colors):
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    settings = GaussianRasterizationSettings(
        image_height=camera['image_size'], image_width=camera['image_size'],
        tanfovx=camera['tan_half_fov'], tanfovy=camera['tan_half_fov'],
        bg=assets['xyz'].new_ones(3), scale_modifier=1.0,
        viewmatrix=camera['view'], projmatrix=camera['view_projection'],
        sh_degree=0, campos=camera['position'], prefiltered=False, debug=False,
    )
    result = GaussianRasterizer(raster_settings=settings)(
        means3D=assets['xyz'], means2D=torch.zeros_like(assets['xyz']),
        shs=None, colors_precomp=colors, opacities=assets['opacity'],
        scales=assets['scale'], rotations=assets['rotation'], cov3D_precomp=None,
    )
    # Both the upstream 2-output and the LGM 4-output rasterizers put RGB first.
    return result[0]


def camera_metadata(cameras):
    return [{name: value.detach().cpu().tolist() if torch.is_tensor(value) else value
             for name, value in camera.items()} for camera in cameras]


def _atomic_json(path, metadata):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name, suffix='.tmp')
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _save_views(images, cameras, output_dir):
    if output_dir is not None:
        from PIL import Image

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for name, view in zip(VIEW_NAMES, images):
            pixels = (view.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype('uint8')
            Image.fromarray(pixels).save(directory / (name + '.png'))
        _atomic_json(directory / 'cameras.json', {'cameras': camera_metadata(cameras)})


def _region_labels(assets, base_labels):
    xyz = assets['xyz']
    labels = torch.as_tensor(base_labels, device=xyz.device)
    if tuple(labels.shape) != (xyz.shape[0],) or not torch.isin(labels, xyz.new_tensor(list(REGION_NAMES))).all().item():
        raise ValueError('base_labels must contain one region ID (0=head,1=hands,2=torso,3=clothes) per Gaussian')
    return labels.long().clone()


def render_prior_views(gaussians, output_dir=None, image_size=512, fovy=49.1):
    """Return float RGB [4,3,H,W] and matching cameras, optionally saving PNGs."""
    assets = _physical_gaussians(gaussians)
    cameras = create_four_view_cameras(assets, image_size=image_size, fovy=fovy)
    with torch.no_grad():
        images = torch.stack([_render(assets, camera, assets['rgb']) for camera in cameras])
    _save_views(images, cameras, output_dir)
    return images, cameras


def render_torso_views(gaussians, base_labels, output_dir=None, image_size=512, fovy=49.1):
    """Render only base torso points from cameras fitted to the complete prior.

    Returns RGB [4,3,H,W], full-prior cameras and original torso row indices.
    With no torso points, all four views are white and the renderer is not used.
    """
    assets = _physical_gaussians(gaussians)
    labels = _region_labels(assets, base_labels)
    cameras = create_four_view_cameras(assets, image_size=image_size, fovy=fovy)
    indices = torch.nonzero(labels == 2, as_tuple=True)[0]
    if len(indices):
        torso = {name: value[indices].contiguous() for name, value in assets.items()}
        with torch.no_grad():
            images = torch.stack([_render(torso, camera, torso['rgb']) for camera in cameras])
    else:
        images = assets['xyz'].new_ones((4, 3, image_size, image_size))
    _save_views(images, cameras, output_dir)
    return images, cameras, indices


def segment_images(images, model_id='mattmdjaga/segformer_b2_clothes', device='cuda',
                   include_shoes=False, local_files_only=False):
    """Parse RGB tensors/PIL images, returning CPU clothing masks and parser metadata."""
    from PIL import Image
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    if torch.is_tensor(images):
        images = [Image.fromarray((view.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255)
                                  .round().astype('uint8')) for view in images]
    else:
        images = [image.convert('RGB') for image in images]
    if not images or len({image.size for image in images}) != 1:
        raise ValueError('Parser images must be a nonempty sequence with identical sizes')
    processor = SegformerImageProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id, local_files_only=local_files_only)
    model = model.to(device).eval()
    id_to_label = {int(index): name for index, name in model.config.id2label.items()}
    names = CLOTHING_NAMES | (SHOE_NAMES if include_shoes else set())
    clothing_ids = [index for index, label in id_to_label.items()
                    if ''.join(character for character in label.lower() if character.isalnum()) in names]
    if not clothing_ids:
        raise ValueError('The parser has no recognized clothing labels in id2label')
    inputs = processor(images=images, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        parsed = processor.post_process_semantic_segmentation(
            outputs, target_sizes=[(image.height, image.width) for image in images])
    clothing_ids_tensor = torch.tensor(clothing_ids, device=parsed[0].device)
    masks = torch.stack([torch.isin(labels, clothing_ids_tensor) for labels in parsed]).cpu()
    metadata = {
        'parser_model': str(model_id), 'parser_label_names': id_to_label,
        'clothing_label_ids': clothing_ids,
        'clothing_label_names': [id_to_label[index] for index in clothing_ids],
        'include_shoes': include_shoes,
    }
    return masks, metadata


def backproject_clothing(gaussians, masks, base_labels, cameras=None, threshold=0.5,
                         min_support=1e-8):
    """Accumulate exact rasterizer alpha*T color derivatives across four views.

    Each masked color-channel derivative sums alpha_i*T_i inside clothing pixels.
    A second, unmasked channel gives all visible support. Their four-view ratio
    decides clothing membership only for base torso points. Unseen points retain
    their original labels. All result fields are tensors on the Gaussian device.
    """
    assets = _physical_gaussians(gaussians)
    masks, labels, cameras = _backprojection_inputs(assets, masks, base_labels, cameras,
                                                   threshold, min_support)
    return _backproject_clothing(assets, masks, labels, cameras, threshold, min_support)


def _backprojection_inputs(assets, masks, base_labels, cameras, threshold, min_support):
    if not 0 <= threshold <= 1 or min_support < 0:
        raise ValueError('threshold must be in [0, 1] and min_support must be nonnegative')
    xyz = assets['xyz']
    masks = torch.as_tensor(masks, device=xyz.device, dtype=torch.float32)
    if masks.ndim != 3 or masks.shape[0] != 4 or masks.shape[1] != masks.shape[2]:
        raise ValueError('Expected four square masks with shape (4, H, W)')
    if not torch.isfinite(masks).all().item() or ((masks < 0) | (masks > 1)).any().item():
        raise ValueError('Clothing masks must contain finite weights in [0, 1]')
    labels = _region_labels(assets, base_labels)
    if cameras is None:
        cameras = create_four_view_cameras(assets, image_size=masks.shape[-1])
    if len(cameras) != 4 or any(camera['image_size'] != masks.shape[-1] for camera in cameras):
        raise ValueError('Four matching cameras must use the mask image size')
    return masks, labels, cameras


def _backproject_clothing(assets, masks, labels, cameras, threshold, min_support):
    xyz = assets['xyz']
    clothing_weight = xyz.new_zeros(xyz.shape[0])
    support_weight = torch.zeros_like(clothing_weight)
    with torch.enable_grad():
        for camera, mask in zip(cameras, masks):
            colors = assets['rgb'].clone().requires_grad_(True)
            rendered = _render(assets, camera, colors)
            # Channel 0 measures clothing support, channel 1 measures total support.
            objective = (rendered[0] * mask + rendered[1]).sum()
            gradient = torch.autograd.grad(objective, colors, only_inputs=True)[0]
            clothing_weight += gradient[:, 0].detach().clamp_min(0)
            support_weight += gradient[:, 1].detach().clamp_min(0)
    score = clothing_weight / support_weight.clamp_min(max(min_support, torch.finfo(xyz.dtype).tiny))
    observed = support_weight > min_support
    labels[(labels == 2) & observed & (score >= threshold)] = 3
    return {'labels': labels, 'clothing_score': score.clamp(0, 1),
            'clothing_weight': clothing_weight, 'support_weight': support_weight}


def backproject_torso_clothing(gaussians, masks, base_labels, cameras=None, threshold=0.5,
                               min_support=1e-8):
    """Backproject torso-only alpha*T weights and scatter them to full prior rows.

    Head, hand and pre-existing clothes rows do not participate in rendering or
    occlusion; their labels remain unchanged and their returned support is zero.
    Camera fitting still uses the full prior, matching ``render_torso_views``.
    """
    assets = _physical_gaussians(gaussians)
    masks, labels, cameras = _backprojection_inputs(assets, masks, base_labels, cameras,
                                                   threshold, min_support)
    indices = torch.nonzero(labels == 2, as_tuple=True)[0]
    result = {'labels': labels}
    for name in ('clothing_score', 'clothing_weight', 'support_weight'):
        result[name] = assets['xyz'].new_zeros(len(labels))
    if len(indices):
        torso = {name: value[indices].contiguous() for name, value in assets.items()}
        projected = _backproject_clothing(torso, masks, labels[indices], cameras, threshold, min_support)
        for name, values in projected.items():
            result[name][indices] = values
    return result
