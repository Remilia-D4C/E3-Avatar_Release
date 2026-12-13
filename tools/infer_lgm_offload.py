#!/usr/bin/env python3
"""Run the local ImageDream and LGM models in separate GPU memory stages."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from types import MethodType


PIPELINE_SOURCE = 'ashawkey/imagedream-ipmv-diffusers'
VIEW_ORDER = (1, 2, 3, 0)


@contextmanager
def offload_managed_transfers(models, device):
    """Let Accelerate handle upstream pipeline device-only .to() calls.

    The local MVDream pipeline explicitly moves four whole models to CUDA in
    __call__. Sequential offload already manages those models, including meta
    parameters, so those calls must leave device transfers to their hooks.
    Other .to() operations retain their normal behavior. Methods are restored
    before the models are released.
    """
    originals = []
    try:
        for model in models:
            original = model.to
            had_override = 'to' in model.__dict__
            previous_override = model.__dict__.get('to')

            def managed_to(instance, *args, _original=original, **kwargs):
                target = kwargs.get('device')
                if target is None and len(args) == 1:
                    target = args[0]
                device_only = (not args and set(kwargs) == {'device'}) or (len(args) == 1 and not kwargs)
                if device_only and str(target) == str(device):
                    return instance
                return _original(*args, **kwargs)

            originals.append((model, had_override, previous_override))
            model.to = MethodType(managed_to, model)
        yield
    finally:
        for model, had_override, previous_override in originals:
            if had_override:
                model.to = previous_override
            else:
                del model.to


def generate_multiview(image, device):
    import numpy as np
    import torch
    from accelerate import cpu_offload
    from mvdream.pipeline_mvdream import MVDreamPipeline

    pipeline = MVDreamPipeline.from_pretrained(
        PIPELINE_SOURCE, torch_dtype=torch.float16, trust_remote_code=True)
    models = [pipeline.text_encoder, pipeline.image_encoder, pipeline.unet, pipeline.vae]
    for model in models:
        model.eval()
        cpu_offload(model, execution_device=device)
    with offload_managed_transfers(models, device), torch.inference_mode():
        generated = pipeline('', image, guidance_scale=5.0, num_inference_steps=30,
                             elevation=0, device=device)
    multiview = np.stack([generated[index] for index in VIEW_ORDER], axis=0)
    # Hook-held CPU state and model references end here before LGM is constructed.
    del generated, pipeline, models, model
    gc.collect()
    torch.cuda.empty_cache()
    return multiview


def reconstruct_gaussians(multiview, checkpoint, config, device, output):
    import torch
    from torch.nn import functional as F
    import torchvision.transforms.functional as TF
    from safetensors.torch import load_file
    from core.models import LGM
    from core.options import config_defaults

    options = replace(config_defaults[config], lambda_lpips=0.0)
    model = LGM(options)
    if checkpoint.suffix == '.safetensors':
        state = load_file(str(checkpoint), device='cpu')
    else:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    loaded = model.load_state_dict(state, strict=False)
    if loaded.missing_keys:
        raise ValueError('LGM checkpoint is missing model parameters ' + ', '.join(loaded.missing_keys))
    del state
    model = model.half().to(device)
    model.eval()
    with torch.inference_mode():
        rays = model.prepare_default_rays(device)
        image = torch.from_numpy(multiview).permute(0, 3, 1, 2).float().to(device)
        image = F.interpolate(image, size=(options.input_size, options.input_size),
                              mode='bilinear', align_corners=False)
        image = TF.normalize(image, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        model_input = torch.cat([image, rays], dim=1).unsqueeze(0)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            gaussians = model.forward_gaussians(model_input)
        if not torch.isfinite(gaussians).all().item():
            raise FloatingPointError('LGM produced non-finite Gaussian parameters')
        model.gs.save_ply(gaussians, str(output))
        predicted_count = int(gaussians.shape[1])
    del gaussians, model_input, image, rays, model
    gc.collect()
    torch.cuda.empty_cache()
    return predicted_count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lgm-root', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', choices=('big', 'small', 'tiny', 'lrm'), default='big')
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    lgm_root = args.lgm_root.expanduser().resolve()
    image_path = args.image.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    workspace = args.workspace.expanduser().resolve()
    for path in (lgm_root / 'core/models.py', lgm_root / 'mvdream/pipeline_mvdream.py', image_path, checkpoint):
        if not path.is_file():
            parser.error(f'Required file is missing ({path})')
    sys.path.insert(0, str(lgm_root / 'mvdream'))
    sys.path.insert(0, str(lgm_root))
    os.environ.setdefault('U2NET_HOME', str(lgm_root / 'pretrained'))

    import numpy as np
    from PIL import Image
    import rembg
    import torch
    import kiui
    from kiui.op import recenter

    if not torch.cuda.is_available():
        parser.error('LGM inference requires an available CUDA device')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.init()
    free_memory, total_memory = torch.cuda.mem_get_info(device)
    print(f'CUDA device {torch.cuda.get_device_name(device)}, '
          f'free {free_memory / (1024 ** 3):.2f} GiB / {total_memory / (1024 ** 3):.2f} GiB',
          flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    workspace.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    input_image = kiui.read_image(str(image_path), mode='uint8')
    remover = rembg.new_session(providers=['CPUExecutionProvider'])
    carved = rembg.remove(input_image, session=remover)
    mask = carved[..., -1] > 0
    if not mask.any():
        raise ValueError('Background removal produced an empty foreground mask')
    image = recenter(carved, mask, border_ratio=0.2).astype(np.float32) / 255.0
    if image.shape[-1] == 4:
        image = image[..., :3] * image[..., 3:4] + (1 - image[..., 3:4])
    del remover, carved, input_image, mask
    gc.collect()

    torch.cuda.reset_peak_memory_stats(device)
    print('Generating ImageDream views with sequential CPU offload', flush=True)
    multiview = generate_multiview(image, device)
    multiview_peak = torch.cuda.max_memory_allocated(device)
    preview = np.concatenate(list(multiview), axis=1)
    Image.fromarray((preview * 255).clip(0, 255).astype(np.uint8)).save(workspace / 'multiview.png')

    torch.cuda.reset_peak_memory_stats(device)
    print('Reconstructing Gaussians with the local LGM checkpoint', flush=True)
    output = workspace / (image_path.stem + '.ply')
    predicted_count = reconstruct_gaussians(multiview, checkpoint, args.config, device, output)
    reconstruction_peak = torch.cuda.max_memory_allocated(device)
    metadata = {
        'pipeline_source': PIPELINE_SOURCE, 'lgm_source': str(lgm_root),
        'source_image': str(image_path), 'source_checkpoint': str(checkpoint),
        'config': args.config, 'seed': args.seed, 'torch_version': torch.__version__,
        'device': str(device), 'device_name': torch.cuda.get_device_name(device),
        'dtype': 'float16', 'num_inference_steps': 30, 'guidance_scale': 5.0,
        'elevation': 0, 'view_order': list(VIEW_ORDER),
        'offload': 'accelerate.cpu_offload on text_encoder, image_encoder, unet, vae',
        'execution': 'ImageDream released before LGM construction',
        'image_preprocessing': 'rembg u2net, recenter border_ratio=0.2, white alpha composite',
        'predicted_gaussian_count': predicted_count,
        'multiview_peak_allocated_bytes': multiview_peak,
        'lgm_peak_allocated_bytes': reconstruction_peak,
        'peak_allocated_bytes': max(multiview_peak, reconstruction_peak),
        'elapsed_seconds': time.perf_counter() - started,
        'ply': str(output),
    }
    (workspace / 'generation.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Coarse Gaussian prior saved to {output}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
