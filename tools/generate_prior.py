#!/usr/bin/env python3
"""Generate a coarse Gaussian prior with the local official LGM inference CLI."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prior(path):
    """Check the binary float32 Gaussian PLY written by LGM's save_ply."""
    with path.open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('LGM output is not a PLY file')
        header = []
        for line in stream:
            if line.strip() == b'end_header':
                break
            header.append(line.decode('ascii').strip())
        else:
            raise ValueError('LGM output has an incomplete PLY header')
        payload_size = path.stat().st_size - stream.tell()

    formats = {'format binary_little_endian 1.0', 'format binary_big_endian 1.0'}
    required = {'x', 'y', 'z', 'opacity'}
    required.update(f'f_dc_{i}' for i in range(3))
    required.update(f'scale_{i}' for i in range(3))
    required.update(f'rot_{i}' for i in range(4))
    properties = [line.split() for line in header if line.startswith('property ')]
    elements = [line.split() for line in header if line.startswith('element ')]
    if (not formats.intersection(header) or len(elements) != 1
            or len(elements[0]) != 3 or elements[0][1] != 'vertex'):
        raise ValueError('Expected LGM binary vertex PLY output')
    if len(properties) != len(required) or {tuple(p[1:]) for p in properties} != {
        ('float', name) for name in required
    }:
        raise ValueError('LGM output is missing Gaussian float32 properties')
    vertex_count = int(elements[0][2])
    if vertex_count <= 0 or payload_size != vertex_count * len(required) * 4:
        raise ValueError('LGM output has empty or incomplete Gaussian data')
    return vertex_count


def publish_prior(generated, destination, metadata):
    """Atomically replace each output file, embedding provenance in the PLY."""
    destination = Path(destination).absolute()
    metadata = dict(metadata)
    metadata['point_count'] = validate_prior(generated)
    comments = [
        'comment e3avatar_encoding splat',
        'comment e3avatar_color_encoding sh',
        'comment e3avatar_metadata ' + json.dumps(metadata, sort_keys=True),
    ]
    with tempfile.TemporaryDirectory(prefix='.publish-prior-', dir=destination.parent) as workspace:
        annotated = Path(workspace) / 'prior.ply'
        with generated.open('rb') as source, annotated.open('wb') as output:
            for line in source:
                if line.strip() == b'end_header':
                    output.write(b'end_header\n')
                    shutil.copyfileobj(source, output)
                    break
                output.write(line)
                if line.startswith(b'format '):
                    # Before the first element, provenance is a global PLY comment.
                    for comment in comments:
                        output.write(comment.encode('ascii') + b'\n')
            output.flush()
            os.fsync(output.fileno())
        validate_prior(annotated)
        metadata['ply_sha256'] = file_sha256(annotated)
        sidecar = Path(workspace) / 'prior.ply.json'
        with sidecar.open('w', encoding='utf-8') as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        # os.replace replaces a destination symlink itself, preserving its source.
        os.replace(annotated, destination)
        os.replace(sidecar, destination.with_suffix(destination.suffix + '.json'))


def publish_generation_report(generated_report, destination):
    """Associate runtime statistics with the published PLY, not its temporary path."""
    destination = Path(destination).absolute()
    metadata = json.loads(Path(generated_report).read_text())
    if not isinstance(metadata, dict):
        raise ValueError('LGM generation report must contain a JSON object')
    metadata.setdefault('generated_ply_at_inference', metadata.get('ply'))
    metadata['ply'] = str(destination)
    metadata['ply_sha256'] = file_sha256(destination)
    metadata['exported_point_count'] = validate_prior(destination)
    with tempfile.TemporaryDirectory(prefix='.publish-generation-', dir=destination.parent) as workspace:
        report = Path(workspace) / 'generation.json'
        with report.open('w', encoding='utf-8') as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(report, destination.with_suffix('.generation.json'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject_id', '--subject-id', required=True)
    parser.add_argument('--image', type=Path, required=True, help='Single input image.')
    parser.add_argument('--output', type=Path, help='Defaults to output/priors/SUBJECT/coarse.ply.')
    parser.add_argument('--lgm-root', type=Path, default=PROJECT_ROOT / 'LGM')
    parser.add_argument('--checkpoint', type=Path, help='Defaults to LGM/pretrained/model_fp16.safetensors.')
    parser.add_argument('--config', choices=('big', 'small', 'tiny', 'lrm'), default='big')
    parser.add_argument('--python', default=sys.executable, help='Python executable with LGM dependencies installed.')
    parser.add_argument('--low-vram', action='store_true', help='Offload ImageDream to CPU and load LGM in a separate phase.')
    parser.add_argument('--seed', type=int, help='Seed for --low-vram generation (default 42).')
    args = parser.parse_args(argv)
    if args.seed is not None and not args.low_vram:
        parser.error('--seed is currently supported with --low-vram')

    if not args.subject_id or args.subject_id in ('.', '..') or Path(args.subject_id).name != args.subject_id:
        parser.error('--subject_id must be a single directory name')
    image = args.image.expanduser().resolve()
    lgm_root = args.lgm_root.expanduser().resolve()
    checkpoint = (args.checkpoint or lgm_root / 'pretrained/model_fp16.safetensors').expanduser().resolve()
    for path in (image, lgm_root / 'infer.py', checkpoint):
        if not path.is_file():
            parser.error(f'Required file is missing ({path})')
    python = shutil.which(args.python)
    if python is None:
        parser.error(f'Python executable was not found ({args.python})')
    python = str(Path(python).resolve())

    default_output = PROJECT_ROOT / 'output/priors' / args.subject_id / 'coarse.ply'
    destination = (args.output or default_output).expanduser().absolute()
    env = os.environ.copy()
    # ImageDream's model_index.json names the local custom model as "mv_unet".
    # Diffusers imports that name independently of mvdream.pipeline_mvdream.
    import_path = str(lgm_root / 'mvdream')
    env['PYTHONPATH'] = import_path + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    if (lgm_root / 'pretrained/u2net.onnx').is_file():
        env.setdefault('U2NET_HOME', str(lgm_root / 'pretrained'))
    metadata = {
        'encoding': 'splat', 'color_encoding': 'sh',
        'subject_id': args.subject_id, 'lgm_config': args.config,
        'source_image': {'path': str(image), 'sha256': file_sha256(image)},
        'source_checkpoint': {'path': str(checkpoint), 'sha256': file_sha256(checkpoint)},
        'inference': {'mode': 'cpu_offload' if args.low_vram else 'official_cli',
                      'seed': (42 if args.seed is None else args.seed) if args.low_vram else None,
                      'num_inference_steps': 30, 'guidance_scale': 5.0,
                      'elevation': 0, 'view_order': [1, 2, 3, 0]},
    }

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.lgm-prior-', dir=destination.parent) as workspace:
            if args.low_vram:
                command = [python, str(PROJECT_ROOT / 'tools/infer_lgm_offload.py'),
                           '--lgm-root', str(lgm_root), '--image', str(image),
                           '--checkpoint', str(checkpoint), '--config', args.config,
                           '--seed', str(metadata['inference']['seed']), '--workspace', workspace]
            else:
                command = [python, str(lgm_root / 'infer.py'), args.config,
                           '--resume', str(checkpoint), '--test_path', str(image),
                           '--lambda_lpips', '0', '--workspace', workspace]
            subprocess.run(
                command,
                cwd=lgm_root, env=env, check=True,
            )
            publish_prior(Path(workspace) / (image.stem + '.ply'), destination, metadata)
            preview = Path(workspace) / 'multiview.png'
            if preview.is_file():
                shutil.copyfile(preview, destination.with_suffix('.multiview.png'))
            generation_report = Path(workspace) / 'generation.json'
            if generation_report.is_file():
                publish_generation_report(generation_report, destination)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Prior generation failed ({exc})\n')
    print(f'Coarse Gaussian prior saved to {destination}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
