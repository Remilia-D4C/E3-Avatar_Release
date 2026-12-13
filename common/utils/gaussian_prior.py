"""CPU Gaussian-prior decoding and registration.

The registration defaults are explicit engineering choices. The paper specifies
uniform scaling, PCA and progressively tightened ICP, but does not supply the
parameters or a complete non-rigid solver. Here the final local correction uses
a regularized displacement graph, bounded in displacement and local strain.
"""

import itertools
import json
import hashlib
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import expit


SH_C0 = 0.28209479177387814


def _array(value, name, columns):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != columns or len(result) == 0:
        raise ValueError(f'{name} must be a nonempty (N, {columns}) array')
    if not np.isfinite(result).all():
        raise ValueError(f'{name} contains non-finite values')
    return result


def _quaternions(value):
    quaternion = _array(value, 'quaternions', 4)
    magnitude = np.max(np.abs(quaternion), axis=1, keepdims=True)
    if np.any(magnitude == 0):
        raise ValueError('A Gaussian quaternion has zero norm')
    quaternion = quaternion / magnitude
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    quaternion[quaternion[:, 0] < 0] *= -1
    return quaternion


def _declarations(ply, path, sidecar_path):
    declarations = {}
    evidence = []

    def merge(values, source):
        for key in ('encoding', 'color_encoding', 'source_image', 'source_checkpoint'):
            if key in declarations and key in values and declarations[key] != values[key]:
                raise ValueError(f'Gaussian prior {source} conflicts with previous metadata: {key}')
        declarations.update(values)

    # plyfile attaches comments following an element declaration to that element.
    # Earlier published priors placed provenance immediately before end_header.
    comment_groups = [('ply_comment', ply.comments)]
    comment_groups.extend(('ply_element_comment:' + element.name, element.comments)
                          for element in ply.elements)
    for source, comments in comment_groups:
        for comment in comments:
            comment = comment.strip()
            key, _, value = comment.partition(' ')
            if '=' in key:
                key, _, value = comment.partition('=')
            if key == 'e3avatar_metadata':
                values = json.loads(value)
            elif key in ('e3avatar_encoding', 'e3avatar_color_encoding'):
                values = {key.removeprefix('e3avatar_'): value.strip()}
            else:
                continue
            if not isinstance(values, dict):
                raise ValueError('e3avatar_metadata must contain a JSON object')
            merge(values, source)
            evidence.append({'source': source, 'declaration': values})

    sidecar = Path(sidecar_path).expanduser() if sidecar_path is not None else Path(str(path) + '.json')
    if sidecar_path is not None or sidecar.is_file():
        values = json.loads(sidecar.read_text())
        if isinstance(values, dict) and 'e3avatar' in values:
            values = values['e3avatar']
        if not isinstance(values, dict):
            raise ValueError('Gaussian prior sidecar must contain a JSON object')
        if 'ply_sha256' in values:
            digest = hashlib.sha256()
            with Path(path).open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != values['ply_sha256']:
                raise ValueError('Gaussian prior sidecar hash does not match the PLY file')
        merge(values, 'sidecar')
        evidence.append({'source': str(sidecar), 'declaration': values})
    return declarations, evidence


def load_gaussian_prior(path, encoding='auto', color_encoding='auto', sidecar_path=None):
    """Return physical Gaussian arrays without inferring ambiguous encodings.

    ``splat`` denotes the standard compatible PLY representation with logit
    opacity, log scales and degree-zero SH colors. ``activated`` denotes physical
    opacity and scales, with separately declared ``rgb`` or ``sh`` colors. Both
    use the existing f_dc_0..2 color fields and rot_0..3 wxyz quaternion fields.
    RGB values are decoded without clipping.

    Auto accepts e3avatar_encoding / e3avatar_color_encoding PLY comments or a
    ``<path>.json`` sidecar. Explicit arguments take precedence. Merely having
    standard field names or particular numeric ranges does not establish an
    encoding, including for unannotated files produced by other exporters.
    """
    path = Path(path).expanduser()
    ply = PlyData.read(path)
    vertex = ply['vertex']
    fields = ['x', 'y', 'z', 'opacity']
    fields += [f'f_dc_{i}' for i in range(3)]
    fields += [f'scale_{i}' for i in range(3)]
    fields += [f'rot_{i}' for i in range(4)]
    missing = set(fields) - set(vertex.data.dtype.names or ())
    if missing:
        raise ValueError('Gaussian PLY is missing fields ' + ', '.join(sorted(missing)))

    values = {name: np.asarray(vertex[name], dtype=np.float64) for name in fields}
    if not len(vertex) or any(v.ndim != 1 or not np.isfinite(v).all() for v in values.values()):
        raise ValueError('Gaussian PLY must contain nonempty finite scalar vertex fields')
    declarations, evidence = _declarations(ply, path, sidecar_path)
    if encoding == 'auto':
        encoding = declarations.get('encoding')
    else:
        evidence.append({'source': 'explicit_argument', 'encoding': encoding})
    if encoding not in ('splat', 'activated'):
        raise ValueError('Prior encoding is unknown. Declare splat or activated explicitly or in metadata')

    if color_encoding == 'auto':
        color_encoding = declarations.get('color_encoding', 'sh' if encoding == 'splat' else None)
    else:
        evidence.append({'source': 'explicit_argument', 'color_encoding': color_encoding})
    if color_encoding not in ('rgb', 'sh'):
        raise ValueError('Prior color encoding is unknown. Declare rgb or sh explicitly or in metadata')
    if encoding == 'splat' and color_encoding != 'sh':
        raise ValueError('splat encoding requires degree-zero SH colors')

    xyz = np.column_stack([values[name] for name in ('x', 'y', 'z')])
    scales = np.column_stack([values[f'scale_{i}'] for i in range(3)])
    opacity = values['opacity'][:, None]
    rgb = np.column_stack([values[f'f_dc_{i}'] for i in range(3)])
    if encoding == 'splat':
        with np.errstate(over='ignore', under='ignore'):
            scales = np.exp(scales)
        opacity = expit(opacity)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('Decoded Gaussian scales must be finite and strictly positive')
    if np.any(opacity < 0) or np.any(opacity > 1):
        raise ValueError('Activated Gaussian opacity must lie within [0, 1]')
    if color_encoding == 'sh':
        rgb = SH_C0 * rgb + 0.5
    if not np.isfinite(rgb).all():
        raise ValueError('Decoded Gaussian colors contain non-finite values')
    quaternion = _quaternions(np.column_stack([values[f'rot_{i}'] for i in range(4)]))
    return {
        'xyz': xyz, 'scales': scales, 'quaternions': quaternion,
        'opacity': opacity, 'rgb': rgb,
        'metadata': {
            'path': str(path), 'encoding': encoding, 'color_encoding': color_encoding,
            'evidence': evidence, 'declarations': declarations, 'vertex_count': len(xyz),
            'raw_ranges': {name: [float(v.min()), float(v.max())] for name, v in values.items()},
            'quaternion_order': 'wxyz', 'colors_clipped': False,
        },
    }


def transform_gaussian_covariances(scales, quaternions, jacobians):
    """Map covariances through one 3x3 matrix or an (N,3,3) Jacobian array.

    Returns positive scales and normalized wxyz quaternions. Axis ordering can
    change during factor decomposition, while the represented covariance is kept.
    """
    scales = _array(scales, 'scales', 3)
    quaternions = _quaternions(quaternions)
    if len(scales) != len(quaternions) or np.any(scales <= 0):
        raise ValueError('Gaussian scales and quaternions must have equal length and positive scales')
    jacobians = np.asarray(jacobians, dtype=np.float64)
    if jacobians.shape not in ((3, 3), (len(scales), 3, 3)) or not np.isfinite(jacobians).all():
        raise ValueError('jacobians must be finite with shape (3,3) or (N,3,3)')
    rotations = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]]).as_matrix()
    factors = np.matmul(jacobians, rotations * scales[:, None, :])
    if not np.isfinite(factors).all():
        raise ValueError('Transformed Gaussian covariance factor is non-finite')
    # Factor SVD propagates J covariance J^T without squaring its condition number.
    axes, new_scales, _ = np.linalg.svd(factors)
    if np.any(new_scales <= 0):
        raise ValueError('The transform collapsed a Gaussian covariance')
    axes[:, :, 0] *= np.where(np.linalg.det(axes) < 0, -1.0, 1.0)[:, None]
    quaternion = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
    return new_scales, _quaternions(quaternion)


def _principal_axes(points):
    centered = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered / len(points))
    axes = vectors[:, ::-1]
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    return axes


def _trimmed_mean_square(distances, fraction):
    count = max(1, int(len(distances) * fraction))
    kept = np.partition(distances, count - 1)[:count]
    return float(np.mean(kept ** 2))


def _pca_alignment(source, target, tie_tolerance, trim_fraction, orientation_hint=None,
                   max_orientation_angle=np.pi / 3, center_mode='centroid'):
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_axes = _principal_axes(source)
    target_axes = _principal_axes(target)
    target_tree = cKDTree(target)
    candidates = []
    rotations = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            mapping = np.eye(3)[:, permutation] * np.asarray(signs)[None, :]
            if np.linalg.det(mapping) < 0:
                continue
            rotations.append(target_axes @ mapping @ source_axes.T)
    # LGM exports in a declared canonical frame; the fitted root orientation
    # resolves PCA sign/permutation ambiguity without using image appearance.
    if orientation_hint is not None:
        rotations.append(orientation_hint)
    for rotation in rotations:
        if orientation_hint is not None and Rotation.from_matrix(rotation @ orientation_hint.T).magnitude() > max_orientation_angle:
            continue
        if center_mode == 'bbox':
            frame = np.eye(3) if orientation_hint is None else orientation_hint
            rotated = source @ rotation.T @ frame
            local_target = target @ frame
            source_box_center = (rotated.min(0) + rotated.max(0)) / 2
            target_box_center = (local_target.min(0) + local_target.max(0)) / 2
            translation = (target_box_center - source_box_center) @ frame.T
        else:
            translation = target_center - rotation @ source_center
        transformed = source @ rotation.T + translation
        forward = target_tree.query(transformed)[0]
        reverse = cKDTree(transformed).query(target)[0]
        score = np.sqrt((_trimmed_mean_square(forward, trim_fraction)
                         + _trimmed_mean_square(reverse, trim_fraction)) / 2)
        angle = float(Rotation.from_matrix(rotation).magnitude())
        candidates.append((score, angle, rotation, translation))
    if not candidates:
        raise ValueError('No PCA candidate satisfies the declared orientation constraint')
    best_score = min(candidate[0] for candidate in candidates)
    tied = [candidate for candidate in candidates if candidate[0] <= best_score + tie_tolerance]
    score, angle, rotation, translation = min(tied, key=lambda candidate: (candidate[1], candidate[0]))
    report = {'candidate_count': len(candidates), 'unfiltered_candidate_count': len(rotations), 'best_distance': best_score,
              'selected_distance': score, 'selected_rotation_radians': angle,
              'distance_tie_tolerance': tie_tolerance, 'center_mode': center_mode,
              'orientation_constrained': orientation_hint is not None}
    return rotation, translation, report


def _rigid_fit(source, target):
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    return rotation, target_center - rotation @ source_center


def _progressive_icp(source, target, thresholds, iterations, trim_fraction, tolerance):
    points = source.copy()
    target_tree = cKDTree(target)
    rotation = np.eye(3)
    translation = np.zeros(3)
    stages = []
    for threshold in thresholds:
        completed = 0
        for _ in range(iterations):
            distance, indices = target_tree.query(points)
            valid = distance <= threshold
            if valid.sum() < 3:
                break
            inlier_count = int(valid.sum())
            fraction = max(trim_fraction, 3 / inlier_count)
            cutoff = np.quantile(distance[valid], min(fraction, 1.0))
            valid &= distance <= cutoff
            if valid.sum() < 3:
                break
            step_rotation, step_translation = _rigid_fit(points[valid], target[indices[valid]])
            points = points @ step_rotation.T + step_translation
            rotation = step_rotation @ rotation
            translation = step_rotation @ translation + step_translation
            completed += 1
            if (np.linalg.norm(step_translation) <= tolerance
                    and Rotation.from_matrix(step_rotation).magnitude() <= tolerance):
                break
        distance = target_tree.query(points)[0]
        valid = distance <= threshold
        stages.append({'threshold': float(threshold), 'iterations': completed,
                       'inlier_count': int(valid.sum()),
                       'inlier_rmse': float(np.sqrt(np.mean(distance[valid] ** 2))) if valid.any() else None})
    return points, rotation, translation, stages


def _local_displacement_gradients(points, offsets, indices, distances):
    dx = points[indices] - points[:, None, :]
    du = offsets[indices] - offsets[:, None, :]
    spacing = np.maximum(np.median(distances, axis=1), np.finfo(np.float64).eps)
    weights = np.exp(-0.5 * (distances / spacing[:, None]) ** 2)
    gram = np.einsum('nki,nk,nkj->nij', dx, weights, dx)
    rhs = np.einsum('nki,nk,nkj->nij', dx, weights, du)
    ridge = np.maximum(np.trace(gram, axis1=1, axis2=2) * 1e-3, np.finfo(np.float64).eps)
    gram += ridge[:, None, None] * np.eye(3)
    gradients = np.swapaxes(np.linalg.solve(gram, rhs), 1, 2)
    neighbor_strain = np.linalg.norm(du, axis=2) / np.maximum(distances, np.finfo(np.float64).eps)
    return gradients, float(neighbor_strain.max())


def _nonrigid_refinement(points, target, threshold, max_displacement, neighbors,
                         regularization, strength, max_strain, anchor_weight):
    target_distance, target_indices = cKDTree(target).query(points)
    eligible = target_distance < threshold
    offsets = np.zeros_like(points)
    identity = np.broadcast_to(np.eye(3), (len(points), 3, 3)).copy()
    if not eligible.any() or max_displacement == 0 or strength == 0:
        return offsets, identity, {'eligible_count': int(eligible.sum()), 'max_displacement': 0.0,
                                    'max_neighbor_strain': 0.0, 'strain_rescale': 1.0}

    distances, indices = cKDTree(points).query(points, k=min(neighbors + 1, len(points)))
    distances, indices = distances[:, 1:], indices[:, 1:]
    spacing = max(float(np.median(distances[:, -1])), np.finfo(np.float64).eps)
    weights = np.exp(-0.5 * (distances / spacing) ** 2)
    rows = np.repeat(np.arange(len(points)), indices.shape[1])
    adjacency = sparse.csr_matrix((weights.ravel(), (rows, indices.ravel())), shape=(len(points), len(points)))
    adjacency = (adjacency + adjacency.T) * 0.5
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    laplacian = (sparse.diags(degree) - adjacency) / max(float(np.median(degree)), 1e-12)
    confidence = (1 - (target_distance[eligible] / threshold) ** 2) ** 2
    residual = target[target_indices[eligible]] - points[eligible]
    system = sparse.diags(confidence + anchor_weight) + regularization * laplacian[eligible][:, eligible]
    offsets[eligible] = spsolve(system.tocsc(), confidence[:, None] * strength * residual)
    if not np.isfinite(offsets).all():
        raise ValueError('Non-rigid graph solve produced non-finite displacements')
    norms = np.linalg.norm(offsets, axis=1)
    offsets *= np.minimum(1, max_displacement / np.maximum(norms, 1e-15))[:, None]

    gradients, neighbor_strain = _local_displacement_gradients(points, offsets, indices, distances)
    gradients[~eligible] = 0
    largest_gradient = float(np.linalg.svd(gradients, compute_uv=False)[:, 0].max())
    strain_rescale = min(1.0, max_strain / max(largest_gradient, neighbor_strain, 1e-15))
    offsets *= strain_rescale
    jacobians = identity + gradients * strain_rescale
    report = {'eligible_count': int(eligible.sum()),
              'max_displacement': float(np.linalg.norm(offsets, axis=1).max()),
              'max_neighbor_strain': neighbor_strain * strain_rescale,
              'strain_rescale': strain_rescale,
              'jacobian_min_singular_value': float(np.linalg.svd(jacobians, compute_uv=False)[:, -1].min()),
              'jacobian_method': 'ridge-regularized local neighbor least squares',
              'far_points': 'zero displacement outside correspondence threshold'}
    return offsets, jacobians, report


def _distance_summary(source, target):
    distance = cKDTree(target).query(source)[0]
    return {'rmse': float(np.sqrt(np.mean(distance ** 2))),
            'median': float(np.median(distance)), 'p95': float(np.quantile(distance, 0.95))}


def register_gaussian_prior(prior, target_xyz, *, scale_factor=None, pca=True,
                            pca_tie_tolerance=0.002, icp_thresholds=(0.15, 0.08, 0.04),
                            icp_iterations=15, icp_trim_fraction=0.9, icp_tolerance=1e-6,
                            nonrigid=True, nonrigid_threshold=0.04,
                            nonrigid_max_displacement=0.02, nonrigid_neighbors=8,
                            nonrigid_regularization=10.0, nonrigid_strength=0.5,
                            nonrigid_max_strain=0.25, nonrigid_anchor_weight=0.1,
                            orientation_hint=None, max_orientation_angle=np.pi / 3,
                            scale_estimator='rms', center_mode='centroid'):
    """Register a physical prior and propagate its complete covariances.

    Distances use the target coordinate units. ``scale_factor=None`` estimates
    epsilon by the ratio of target/source RMS radii about their centroids. Eq.5
    scaling acts around the source centroid and multiplies all physical scales.
    PCA evaluates the 24 proper signed axis permutations. Candidate distances
    within ``pca_tie_tolerance * target_RMS_radius`` favor the rotation nearest
    identity to reduce arbitrary flips of nearly symmetric bodies.

    For a declared canonical human frame, ``orientation_hint`` maps that frame
    into the target and bounds PCA/ICP rotation relative to it. ``height`` uses
    a single uniform factor from canonical Y extents, while ``bbox`` aligns
    box centers in that frame. These options avoid bias from different face
    vertex/point densities; they are explicit reconstruction choices.

    The final graph correction only moves points inside its correspondence
    threshold, keeps a fraction of the residual, and bounds displacement plus
    estimated local strain. Distant hair/clothing points retain their residual
    offsets. These constraints preserve local graph shape but do not assert a
    globally injective deformation. Returned Jacobians are local estimates of
    the complete map from the original source coordinates, including epsilon.
    """
    source = _array(prior['xyz'], 'xyz', 3)
    target = _array(target_xyz, 'target_xyz', 3)
    scales = _array(prior['scales'], 'scales', 3)
    quaternion = _quaternions(prior['quaternions'])
    if min(len(source), len(target)) < 3 or len(scales) != len(source) or len(quaternion) != len(source):
        raise ValueError('Registration needs at least three points and matching Gaussian attribute lengths')
    if np.any(scales <= 0):
        raise ValueError('Gaussian scales must be positive')
    if scale_estimator not in ('rms', 'height') or center_mode not in ('centroid', 'bbox'):
        raise ValueError('Unknown registration scale estimator or center mode')
    if orientation_hint is not None:
        orientation_hint = np.asarray(orientation_hint, dtype=np.float64)
        if (orientation_hint.shape != (3, 3) or not np.isfinite(orientation_hint).all()
                or not np.allclose(orientation_hint.T @ orientation_hint, np.eye(3), atol=1e-6)
                or np.linalg.det(orientation_hint) < 0.999999):
            raise ValueError('orientation_hint must be a proper rotation matrix')
    if scale_estimator == 'height' and orientation_hint is None:
        raise ValueError('Height scaling requires a declared orientation_hint')
    if not np.isfinite(max_orientation_angle) or not 0 < max_orientation_angle < np.pi:
        raise ValueError('max_orientation_angle must lie in (0, pi)')
    thresholds = tuple(float(value) for value in icp_thresholds)
    if any(not np.isfinite(v) or v <= 0 for v in thresholds):
        raise ValueError('ICP thresholds must be finite and positive')
    if any(first < second for first, second in zip(thresholds, thresholds[1:])):
        raise ValueError('ICP thresholds must tighten monotonically')
    if (not 0 < icp_trim_fraction <= 1 or not isinstance(icp_iterations, (int, np.integer))
            or icp_iterations < 0 or not np.isfinite(icp_tolerance) or icp_tolerance <= 0):
        raise ValueError('Invalid ICP iteration, trimming or convergence parameters')
    if (not np.isfinite(pca_tie_tolerance) or pca_tie_tolerance < 0
            or not np.isfinite(nonrigid_threshold) or nonrigid_threshold <= 0
            or not np.isfinite(nonrigid_max_displacement) or nonrigid_max_displacement < 0
            or not isinstance(nonrigid_neighbors, (int, np.integer)) or nonrigid_neighbors < 1
            or not np.isfinite(nonrigid_regularization) or nonrigid_regularization < 0
            or not np.isfinite(nonrigid_strength) or not 0 <= nonrigid_strength <= 1
            or not np.isfinite(nonrigid_max_strain) or not 0 < nonrigid_max_strain < 1
            or not np.isfinite(nonrigid_anchor_weight) or nonrigid_anchor_weight <= 0):
        raise ValueError('Invalid PCA or non-rigid registration parameters')

    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_radius = float(np.sqrt(np.mean(np.sum((source - source_center) ** 2, axis=1))))
    target_radius = float(np.sqrt(np.mean(np.sum((target - target_center) ** 2, axis=1))))
    if min(source_radius, target_radius) <= np.finfo(np.float64).eps:
        raise ValueError('Cannot register a zero-extent point cloud')
    if scale_factor is not None:
        epsilon = float(scale_factor)
    elif scale_estimator == 'height':
        source_height = np.ptp(source[:, 1])
        target_height = np.ptp((target @ orientation_hint)[:, 1])
        if min(source_height, target_height) <= np.finfo(np.float64).eps:
            raise ValueError('Cannot use height scaling on a zero-height point cloud')
        epsilon = target_height / source_height
    else:
        epsilon = target_radius / source_radius
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('scale_factor must be finite and positive')
    scaled = epsilon * (source - source_center) + source_center
    if pca:
        pca_rotation, pca_translation, pca_report = _pca_alignment(
            scaled, target, pca_tie_tolerance * target_radius, icp_trim_fraction,
            orientation_hint, max_orientation_angle, center_mode)
    else:
        pca_rotation = np.eye(3) if orientation_hint is None else orientation_hint
        if center_mode == 'bbox':
            frame = np.eye(3) if orientation_hint is None else orientation_hint
            rotated = scaled @ pca_rotation.T @ frame
            local_target = target @ frame
            pca_translation = ((local_target.min(0) + local_target.max(0)
                                - rotated.min(0) - rotated.max(0)) / 2) @ frame.T
        else:
            pca_translation = target_center - pca_rotation @ source_center
        pca_report = {'candidate_count': 0}
    aligned = scaled @ pca_rotation.T + pca_translation
    rigid, icp_rotation, icp_translation, stages = _progressive_icp(
        aligned, target, thresholds, icp_iterations, icp_trim_fraction, icp_tolerance)
    total_rotation = icp_rotation @ pca_rotation
    if orientation_hint is not None and Rotation.from_matrix(total_rotation @ orientation_hint.T).magnitude() > max_orientation_angle:
        raise ValueError('ICP exceeded the declared orientation constraint')
    linear = epsilon * total_rotation
    pca_offset = pca_rotation @ ((1 - epsilon) * source_center) + pca_translation
    translation = icp_rotation @ pca_offset + icp_translation
    offsets = np.zeros_like(rigid)
    local_jacobians = np.broadcast_to(np.eye(3), (len(source), 3, 3)).copy()
    nonrigid_report = {'enabled': bool(nonrigid)}
    if nonrigid:
        offsets, local_jacobians, details = _nonrigid_refinement(
            rigid, target, nonrigid_threshold, nonrigid_max_displacement, nonrigid_neighbors,
            nonrigid_regularization, nonrigid_strength, nonrigid_max_strain, nonrigid_anchor_weight)
        nonrigid_report.update(details)
    registered = rigid + offsets
    jacobians = local_jacobians @ linear
    new_scales, new_quaternion = transform_gaussian_covariances(scales, quaternion, jacobians)
    report = {
        'method': 'uniform scaling, proper PCA, progressive rigid ICP, bounded graph-Laplacian residual',
        'exact_paper_reproduction': False,
        'epsilon': epsilon, 'scale_estimator': ('RMS radius ratio' if scale_estimator == 'rms' else 'canonical height extent ratio') if scale_factor is None else 'explicit',
        'source_centroid': source_center.tolist(), 'target_centroid': target_center.tolist(),
        'pca_rotation': pca_rotation.tolist(), 'pca_translation': pca_translation.tolist(),
        'icp_rotation': icp_rotation.tolist(), 'icp_translation': icp_translation.tolist(),
        'registration_linear': linear.tolist(), 'registration_translation': translation.tolist(),
        'pca': pca_report, 'icp_stages': stages, 'nonrigid': nonrigid_report,
        'before': _distance_summary(source, target),
        'after_rigid': _distance_summary(rigid, target), 'after': _distance_summary(registered, target),
        'parameters': {
            'orientation_hint': orientation_hint.tolist() if orientation_hint is not None else None,
            'max_orientation_angle': float(max_orientation_angle), 'center_mode': center_mode,
            'scale_estimator': scale_estimator,
            'pca': bool(pca), 'pca_tie_tolerance': float(pca_tie_tolerance),
            'icp_thresholds': list(thresholds), 'icp_iterations': int(icp_iterations),
            'icp_trim_fraction': float(icp_trim_fraction), 'icp_tolerance': float(icp_tolerance),
            'nonrigid_threshold': float(nonrigid_threshold),
            'nonrigid_max_displacement': float(nonrigid_max_displacement),
            'nonrigid_neighbors': int(nonrigid_neighbors),
            'nonrigid_regularization': float(nonrigid_regularization),
            'nonrigid_strength': float(nonrigid_strength),
            'nonrigid_max_strain': float(nonrigid_max_strain),
            'nonrigid_anchor_weight': float(nonrigid_anchor_weight),
        },
    }
    result = dict(prior)
    result.update(xyz=registered, scales=new_scales, quaternions=new_quaternion,
                  registration_linear=linear, jacobians=jacobians,
                  nonrigid_offsets=offsets, registration=report)
    return result
