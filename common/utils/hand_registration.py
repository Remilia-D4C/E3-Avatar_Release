"""Conservative local hand correction for Gaussian feature initialization.

A hand with a severe geometric mismatch receives a bounded balanced-soft rigid
fit. An analytic spatial field tapers that fit into its own forearm. This solver
preserves Gaussian count, color and opacity; it is an engineering reconstruction,
not a claim to reproduce the paper's unpublished registration solver.
"""

from contextlib import nullcontext
import hashlib
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from utils.gaussian_prior import transform_gaussian_covariances


HAND_REGISTRATION_VERSION = 'severe-hand-balanced-rigid-v1'


def stats(values, multiplier=1.0):
    values = np.asarray(values, dtype=np.float64).reshape(-1) * multiplier
    if not len(values):
        return {'count': 0}
    return {'count': int(len(values)), 'min': float(values.min()), 'mean': float(values.mean()),
            'median': float(np.median(values)), 'p95': float(np.quantile(values, .95)),
            'max': float(values.max())}


def array_hash(array):
    array = np.ascontiguousarray(array)
    h = hashlib.sha256(str((array.dtype.str, array.shape)).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def weighted_median(values, weights):
    order = np.argsort(values)
    return float(np.interp(.5, np.cumsum(weights[order]) / weights.sum(), values[order]))


def _target_coverage(source, target):
    # Transparent priors may contain no points above an opacity cutoff. In that
    # case record no observations rather than serializing infinite distances.
    return stats(cKDTree(source).query(target)[0], 1000) if len(source) else {'count': 0}


def coverage(source, target, opacity, template_weights, first_finger_joint):
    result = {'all_source_to_hand_vertices_mm': stats(cKDTree(target).query(source)[0], 1000),
              'all_hand_vertices_to_source_mm': stats(cKDTree(source).query(target)[0], 1000),
              'opaque_coverage': {}, 'fingers': {}}
    for cutoff in (.1, .5):
        selected = source[opacity > cutoff]
        result['opaque_coverage'][str(cutoff)] = {
            'point_count': int(len(selected)),
            'source_to_hand_vertices_mm': stats(cKDTree(target).query(selected)[0], 1000),
            'hand_vertices_to_source_mm': _target_coverage(selected, target),
        }
    dominant = template_weights.argmax(1)
    for name, offset in (('index', 0), ('middle', 3), ('pinky', 6), ('ring', 9), ('thumb', 12)):
        fingers = target[np.isin(dominant, np.arange(first_finger_joint + offset,
                                                    first_finger_joint + offset + 3))]
        row = {'template_vertex_count': int(len(fingers)),
               'target_to_all_hand_source_mm': stats(cKDTree(source).query(fingers)[0], 1000),
               'opaque_target_to_source_mm': {}}
        for cutoff in (.1, .5):
            row['opaque_target_to_source_mm'][str(cutoff)] = _target_coverage(
                source[opacity > cutoff], fingers)
        result['fingers'][name] = row
    return result


def _soft_rigid_fit(source, target, opacity, max_rotation_degrees):
    """Balanced entropic transport gives bidirectional coverage without collapse."""
    # A small floor retains low-opacity geometry without letting it dominate.
    a = np.maximum(np.asarray(opacity, dtype=np.float64), .05)
    a /= a.sum()
    b = np.full(len(target), 1.0 / len(target))
    source_center = a @ source
    target_center = b @ target
    rotation = np.eye(3)
    translation = target_center - source_center
    stages = []
    try:
        from threadpoolctl import threadpool_limits
        context = threadpool_limits(limits=1, user_api='blas')
    except ImportError:
        context = nullcontext()
    with context:
        for sigma in (.030, .020, .012, .008):
            for _ in range(3):
                current = source @ rotation.T + translation
                kernel = np.exp(-cdist(current, target, metric='sqeuclidean') / (2 * sigma * sigma))
                kernel = np.maximum(kernel, 1e-200)
                v = np.ones(len(target))
                for _ in range(80):
                    u = a / np.maximum(kernel @ v, 1e-200)
                    v = b / np.maximum(kernel.T @ u, 1e-200)
                transport = u[:, None] * kernel * v[None, :]
                transport /= transport.sum()
                covariance = (source - source_center).T @ transport @ (target - target_center)
                left, _, right = np.linalg.svd(covariance)
                rotation = right.T @ np.diag([1., 1., np.linalg.det(right.T @ left.T)]) @ left.T
                vector = Rotation.from_matrix(rotation).as_rotvec()
                maximum = math.radians(max_rotation_degrees)
                if np.linalg.norm(vector) > maximum:
                    rotation = Rotation.from_rotvec(vector * maximum / np.linalg.norm(vector)).as_matrix()
                translation = target_center - rotation @ source_center
            stages.append({'sigma_m': sigma, 'rotation_degrees': float(
                np.linalg.norm(Rotation.from_matrix(rotation).as_rotvec()) * 180 / math.pi)})
    return rotation, source_center, target_center, stages


def _smooth_rigid_field(points, hand_points, allowed, rotation, translation, radius):
    """Return actual positions/Jacobians of x+w(d)(Rx+t-x)."""
    distance, indices = cKDTree(hand_points).query(points)
    normalized = np.clip(distance / radius, 0.0, 1.0)
    weight = 1 - (3 * normalized ** 2 - 2 * normalized ** 3)
    weight[(distance >= radius) | ~allowed] = 0
    derivative = (-6 * normalized + 6 * normalized ** 2) / radius
    derivative[(distance >= radius) | (distance <= 1e-12) | ~allowed] = 0
    direction = (points - hand_points[indices]) / np.maximum(distance[:, None], 1e-12)
    gradient = derivative[:, None] * direction
    delta = points @ rotation.T + translation - points
    jacobian = (np.eye(3)[None] + weight[:, None, None] * (rotation - np.eye(3))[None]
                + delta[:, :, None] * gradient[:, None, :])
    result = points + weight[:, None] * delta
    touched = weight > 0
    result[~touched] = points[~touched]
    jacobian[~touched] = np.eye(3)
    return result, jacobian, touched, weight


def refine_hand_registration(prior, target_vertices, faces, hand_vertex_ids,
                             vertex_skinning_weights, *, source_region_labels=None,
                             protected_vertex_ids=None, quality_gate_m=.015,
                             strength=.8, taper_radius_m=.18,
                             max_translation_m=.08, max_rotation_degrees=15.):
    """Return (updated registered-prior dictionary, audit dictionary).

    Inputs are physical NumPy Gaussian arrays (xyz/scales/wxyz quaternions/rgb/
    opacity), source-frame posed SMPL-X vertices, fixed anatomical MANO indices,
    and SMPL-X vertex skinning weights. Call before binding/inverse LBS/RDC.
    ``faces`` is accepted for integration symmetry; fitting uses vertex sets.
    Current RGB/opacity/count/order are exact invariants. Covariances are already
    transported in the returned scales/quaternions; do not reapply jacobians.
    """
    del faces
    configuration = dict(quality_gate_m=quality_gate_m, strength=strength,
                         taper_radius_m=taper_radius_m, max_translation_m=max_translation_m,
                         max_rotation_degrees=max_rotation_degrees)
    if not all(np.isfinite(value) for value in configuration.values()):
        raise ValueError('Hand registration parameters must be finite')
    if quality_gate_m < 0 or not 0 < strength <= 1 or taper_radius_m <= 0:
        raise ValueError('Require quality_gate_m >= 0, 0 < strength <= 1 and taper_radius_m > 0')
    if max_translation_m < 0 or not 0 <= max_rotation_degrees <= 180:
        raise ValueError('Require max_translation_m >= 0 and 0 <= max_rotation_degrees <= 180')
    xyz = np.asarray(prior['xyz'], dtype=np.float64)
    vertices = np.asarray(target_vertices, dtype=np.float64)
    weights = np.asarray(vertex_skinning_weights, dtype=np.float64)
    opacity = np.asarray(prior['opacity'], dtype=np.float64).reshape(-1)
    nearest = cKDTree(vertices).query(xyz)[1]
    ids = {side: np.asarray(hand_vertex_ids[side], dtype=np.int64) for side in ('left', 'right')}
    hand_masks = {side: np.isin(nearest, values) for side, values in ids.items()}
    if source_region_labels is None:
        source_region_labels = np.full(len(xyz), 2, dtype=np.int64)
        source_region_labels[hand_masks['left'] | hand_masks['right']] = 1
    labels = np.asarray(source_region_labels)
    protected = np.zeros(len(xyz), dtype=bool)
    if protected_vertex_ids is not None:
        protected |= np.isin(nearest, np.asarray(protected_vertex_ids))
    protected |= labels == 0
    result_xyz = xyz.copy()
    total_local_jacobian = np.broadcast_to(np.eye(3), (len(xyz), 3, 3)).copy()
    touched_union = np.zeros(len(xyz), dtype=bool)
    reports = {}
    for side, first_joint, elbow, wrist in (('left', 25, 18, 20), ('right', 40, 19, 21)):
        mask = hand_masks[side]
        source, target = xyz[mask], vertices[ids[side]]
        if not len(source):
            reports[side] = {'applied': False, 'reason': 'no source hand points'}
            continue
        before = coverage(source, target, opacity[mask], weights[ids[side]], first_joint)
        forward = cKDTree(target).query(source)[0]
        gate_value = weighted_median(forward, np.maximum(opacity[mask], .05))
        row = {'before': before, 'quality_gate_opacity_weighted_forward_median_mm': gate_value * 1000,
               'quality_gate_mm': quality_gate_m * 1000}
        if gate_value <= quality_gate_m:
            reports[side] = dict(row, applied=False, reason='already within conservative quality gate')
            continue
        rotation, source_center, target_center, stages = _soft_rigid_fit(
            source, target, opacity[mask], max_rotation_degrees)
        shift = target_center - source_center
        if np.linalg.norm(shift) > max_translation_m:
            shift *= max_translation_m / np.linalg.norm(shift)
        own_arm = weights[nearest][:, [elbow, wrist] + list(range(first_joint, first_joint + 15))].sum(1)
        # Protect other anatomy; the spatial taper expires before the elbow.
        opposite = hand_masks['right' if side == 'left' else 'left']
        allowed = ((own_arm > .25) | mask) & ~opposite & ~protected
        alpha = strength
        for attempt in range(10):
            rigid_rotation = Rotation.from_rotvec(Rotation.from_matrix(rotation).as_rotvec() * alpha).as_matrix()
            rigid_translation = source_center + alpha * shift - rigid_rotation @ source_center
            proposed, jacobian, touched, spatial_weight = _smooth_rigid_field(
                xyz, source, allowed, rigid_rotation, rigid_translation, taper_radius_m)
            singular = np.linalg.svd(jacobian[touched], compute_uv=False)
            determinant = np.linalg.det(jacobian[touched])
            if (singular.min() >= .5 and singular.max() <= 2. and determinant.min() > 0):
                break
            alpha *= .8
        else:
            reports[side] = dict(row, applied=False, reason='Jacobian constraints failed')
            continue
        after = coverage(proposed[mask], target, opacity[mask], weights[ids[side]], first_joint)
        old_objective = before['all_source_to_hand_vertices_mm']['mean'] + before['all_hand_vertices_to_source_mm']['mean']
        new_objective = after['all_source_to_hand_vertices_mm']['mean'] + after['all_hand_vertices_to_source_mm']['mean']
        if new_objective >= old_objective * .9:
            reports[side] = dict(row, applied=False, reason='insufficient bidirectional geometric improvement',
                                 proposed_after=after)
            continue
        if np.any(touched_union & touched):
            raise ValueError('Hand correction fields overlap; refusing ambiguous composition')
        result_xyz[touched] = proposed[touched]
        total_local_jacobian[touched] = jacobian[touched]
        touched_union |= touched
        displacement = np.linalg.norm(proposed - xyz, axis=1)
        row.update(applied=True, after=after, soft_fit_stages=stages,
                   strength_requested=strength, strength_used=alpha,
                   coherent_center_shift_full_mm=(shift * 1000).tolist(),
                   applied_rigid_center_shift_mm=(alpha * shift * 1000).tolist(),
                   applied_rigid_rotation=rigid_rotation.tolist(),
                   applied_rigid_translation=rigid_translation.tolist(),
                   tapered_field_radius_mm=taper_radius_m * 1000,
                   touched_point_count=int(touched.sum()),
                   touched_nonhand_point_count=int((touched & ~mask).sum()),
                   hand_displacement_mm=stats(displacement[mask], 1000),
                   nonhand_transition_displacement_mm=stats(displacement[touched & ~mask], 1000),
                   Jacobian_singular_values=stats(singular),
                   Jacobian_determinant=stats(determinant),
                   hand_interior_jacobian_is_rigid_rotation=bool(np.allclose(
                       jacobian[mask], rigid_rotation[None], rtol=0, atol=1e-12)),
                   spatial_weight=stats(spatial_weight[touched]),
                   guard='same-side elbow/wrist/finger weight mass >.25; head/opposite hand protected')
        reports[side] = row
    result = dict(prior)
    result['xyz'] = result_xyz
    result['scales'] = np.asarray(prior['scales']).copy()
    result['quaternions'] = np.asarray(prior['quaternions']).copy()
    if touched_union.any():
        new_scales, new_quaternions = transform_gaussian_covariances(
            result['scales'][touched_union], result['quaternions'][touched_union],
            total_local_jacobian[touched_union])
        result['scales'][touched_union] = new_scales
        result['quaternions'][touched_union] = new_quaternions
    old_jacobian = np.asarray(prior.get('jacobians', np.broadcast_to(np.eye(3), total_local_jacobian.shape)))
    result['jacobians'] = total_local_jacobian @ old_jacobian
    result['nonrigid_offsets'] = np.asarray(prior.get('nonrigid_offsets', np.zeros_like(xyz))).copy()
    result['nonrigid_offsets'][touched_union] += (result_xyz - xyz)[touched_union]
    result['hand_local_offsets'] = result_xyz - xyz
    result['hand_local_jacobians'] = total_local_jacobian
    result['hand_corrected_mask'] = touched_union
    post_indices = cKDTree(vertices).query(result_xyz)[1]
    report = {
        'algorithm_version': HAND_REGISTRATION_VERSION,
        'enabled': True,
        'configuration': dict(quality_gate_m=quality_gate_m, strength=strength,
                              taper_radius_m=taper_radius_m, max_translation_m=max_translation_m,
                              max_rotation_degrees=max_rotation_degrees),
        'hook_position': 'after global registration; before KNN, barycentric binding, inverse LBS and RDC geometry statistics',
        'method': 'severe-hand gated balanced-soft rigid registration + analytic smooth same-arm spatial field',
        'exact_paper_reproduction': False,
        'hands': reports,
        'point_count': len(xyz),
        'point_count_unchanged': len(result_xyz) == len(xyz),
        'rgb_unchanged': array_hash(prior['rgb']) == array_hash(result['rgb']),
        'opacity_unchanged': array_hash(prior['opacity']) == array_hash(result['opacity']),
        'initial_region_touched_counts': {str(region): int((touched_union & (labels == region)).sum())
                                         for region in np.unique(labels)},
        'post_nearest_vertex_hand_counts': {side: int(np.isin(post_indices, values).sum())
                                           for side, values in ids.items()},
        'covariance_transport': 'Transform current physical covariance with hand_local_jacobians only; total jacobians are composed for provenance.',
        'protected_anatomy_xyz_exact': bool(np.array_equal(result_xyz[protected], xyz[protected])),
        'skipped_hand_xyz_exact': {side: bool(np.array_equal(result_xyz[hand_masks[side]], xyz[hand_masks[side]]))
                                   for side, row in reports.items() if not row['applied']},
        'outside_field_xyz_scales_quaternion_exact': bool(
            np.array_equal(result_xyz[~touched_union], xyz[~touched_union])
            and np.array_equal(result['scales'][~touched_union], np.asarray(prior['scales'])[~touched_union])
            and np.array_equal(result['quaternions'][~touched_union], np.asarray(prior['quaternions'])[~touched_union])),
        'limitations': [
            'SMPL-X hand fit is imperfect; geometric improvement does not establish photorealistic improvement.',
            'No per-finger nonrigid fitting or opacity/color changes; this corrects coherent severe-hand pose bias.',
            'The smooth field is differentiated analytically within its nearest-source Voronoi cells; same-arm/protected-anatomy guards are discrete.',
            'Current side masks are used for diagnostics; rebind KNN semantics and skinning after this correction and before inverse LBS.',
            'The quality gate checks geometry relative to fitted SMPL-X; new sequences still need image-based validation.',
        ],
    }
    if not all(report[name] for name in ('point_count_unchanged', 'rgb_unchanged', 'opacity_unchanged',
                                         'outside_field_xyz_scales_quaternion_exact', 'protected_anatomy_xyz_exact')):
        raise ValueError('Hand registration invariant check failed')
    if not all(report['skipped_hand_xyz_exact'].values()):
        raise ValueError('Hand registration invariant check failed')
    return result, report

