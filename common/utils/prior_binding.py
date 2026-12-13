"""Independent motion bindings and anatomical label transfer for FI."""

from numbers import Integral
import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point, points_to_barycentric


def _vertex_indices(indices, vertex_count, name):
    indices = np.asarray(indices)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in 'iu'):
        raise ValueError(name + ' must be a one-dimensional array of integer vertex indices')
    if np.any(indices < 0) or np.any(indices >= vertex_count):
        raise ValueError(name + ' contains a vertex index outside the SMPL-X mesh')
    indices = indices.astype(np.int64)
    if len(np.unique(indices)) != len(indices):
        raise ValueError(name + ' contains duplicate vertex indices')
    return indices


def predefined_vertex_region_labels(vertex_count, face_vertex_idx,
                                    left_hand_vertex_idx, right_hand_vertex_idx):
    """Build fixed head/hands/torso labels from template vertex index sets.

    The early project uses the SMPL-X/FLAME correspondence for the head and
    SMPL-X/MANO correspondences for the hands. These topology indices are fixed
    before querying Gaussian positions; LBS weights do not define the labels.
    The caller owns loading the assets and recording their provenance.
    """
    if isinstance(vertex_count, bool) or not isinstance(vertex_count, Integral) or vertex_count <= 0:
        raise ValueError('vertex_count must be a positive integer')
    regions = [
        _vertex_indices(face_vertex_idx, vertex_count, 'face_vertex_idx'),
        _vertex_indices(left_hand_vertex_idx, vertex_count, 'left_hand_vertex_idx'),
        _vertex_indices(right_hand_vertex_idx, vertex_count, 'right_hand_vertex_idx'),
    ]
    combined = np.concatenate(regions)
    if len(np.unique(combined)) != len(combined):
        raise ValueError('Predefined head, left-hand and right-hand vertex sets must not overlap')
    labels = np.full(vertex_count, 2, dtype=np.int64)
    labels[regions[0]] = 0
    labels[regions[1]] = 1
    labels[regions[2]] = 1
    return labels


def _coordinates(values, name, allow_empty=False):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or (not allow_empty and len(values) == 0):
        raise ValueError(name + ' must have shape (N, 3)' + ('' if allow_empty else ' with N > 0'))
    if not np.isfinite(values).all():
        raise ValueError(name + ' must contain finite coordinates')
    return values


def transfer_vertex_region_labels(points, vertices, vertex_region_labels):
    """Transfer the pre-defined mesh partition by exact Euclidean K=1 search.

    Both arrays must describe the same posed reference space. Clothing parsing
    happens later and may only refine the returned torso (2) labels. An empty
    query cloud is supported, but an empty source mesh has no nearest vertex.
    """
    points = _coordinates(points, 'points', allow_empty=True)
    vertices = _coordinates(vertices, 'vertices')
    if vertex_region_labels is None:
        raise ValueError('vertex_region_labels is required: supply the pre-defined SMPL-X '
                         'head/hands/torso partition before KNN label transfer')
    vertex_region_labels = np.asarray(vertex_region_labels)
    if (vertex_region_labels.shape != (len(vertices),) or vertex_region_labels.dtype.kind not in 'iu'
            or not np.isin(vertex_region_labels, [0, 1, 2]).all()):
        raise ValueError('vertex_region_labels must contain one integer label '
                         '(0=head, 1=hands, 2=torso) per mesh vertex')
    if len(points):
        distances, indices = cKDTree(vertices).query(points, k=1)
        indices = np.asarray(indices, dtype=np.int64)
    else:
        distances = np.empty(0, dtype=np.float64)
        indices = np.empty(0, dtype=np.int64)
    return dict(labels=vertex_region_labels[indices].astype(np.int64, copy=True),
                semantic_vertex_indices=indices, semantic_distances=distances,
                semantic_method='predefined_smplx_vertex_knn')


def bind_prior_to_mesh(points, vertices, faces, vertex_skinning_weights, candidates=32,
                       *, vertex_region_labels=None):
    """Project onto nearby triangles and interpolate their vertex skinning weights.

    A centroid KD-tree limits the triangle search. The projected point uses exact
    point-to-triangle distance within that candidate set. This approximation is
    appropriate for the dense SMPL-X triangulation and is recorded in FI reports.
    Anatomical labels independently come from the pre-defined vertex partition
    via exact K=1 transfer, never from these interpolated motion weights.
    """
    points = _coordinates(points, 'points', allow_empty=True)
    vertices = _coordinates(vertices, 'vertices')
    semantics = transfer_vertex_region_labels(points, vertices, vertex_region_labels)
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu':
        raise ValueError('faces must be a nonempty (F, 3) array of integer vertex indices')
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError('faces contains a vertex index outside the mesh')
    faces = faces.astype(np.int64)
    if isinstance(candidates, bool) or not isinstance(candidates, Integral) or candidates <= 0:
        raise ValueError('candidates must be a positive integer')
    vertex_skinning_weights = np.asarray(vertex_skinning_weights, dtype=np.float64)
    if (vertex_skinning_weights.ndim != 2 or vertex_skinning_weights.shape[0] != len(vertices)
            or vertex_skinning_weights.shape[1] == 0 or not np.isfinite(vertex_skinning_weights).all()
            or (vertex_skinning_weights < 0).any() or (vertex_skinning_weights.sum(axis=1) <= 0).any()):
        raise ValueError('vertex_skinning_weights must be finite nonnegative (V, J) weights '
                         'with positive mass at every mesh vertex')
    triangles = vertices[faces]
    tree = cKDTree(triangles.mean(axis=1))
    face_indices = np.empty(len(points), dtype=np.int64)
    barycentric = np.empty_like(points)
    distances = np.empty(len(points))
    for start in range(0, len(points), 1024):
        batch = points[start:start + 1024]
        _, neighbors = tree.query(batch, k=min(candidates, len(faces)))
        neighbors = np.asarray(neighbors).reshape(len(batch), -1)
        nearby = triangles[neighbors]
        repeated = np.broadcast_to(batch[:, None, :], nearby.shape[:2] + (3,))
        projected = closest_point(nearby.reshape(-1, 3, 3), repeated.reshape(-1, 3))
        projected = projected.reshape(len(batch), -1, 3)
        squared = ((projected - batch[:, None, :]) ** 2).sum(axis=2)
        chosen = squared.argmin(axis=1)
        selected_faces = neighbors[np.arange(len(batch)), chosen]
        selected_points = projected[np.arange(len(batch)), chosen]
        weights = points_to_barycentric(triangles[selected_faces], selected_points)
        weights = np.maximum(weights, 0)
        weights /= weights.sum(axis=1, keepdims=True)
        end = start + len(batch)
        face_indices[start:end] = selected_faces
        barycentric[start:end] = weights
        distances[start:end] = np.sqrt(squared[np.arange(len(batch)), chosen])
    triangle_vertices = faces[face_indices]
    skinning = (vertex_skinning_weights[triangle_vertices] * barycentric[:, :, None]).sum(axis=1)
    skinning /= skinning.sum(axis=1, keepdims=True)
    vertex_indices = triangle_vertices[np.arange(len(points)), barycentric.argmax(axis=1)]
    return dict(face_indices=face_indices, barycentric=barycentric,
                skinning_weights=skinning, vertex_indices=vertex_indices,
                distances=distances, **semantics)
