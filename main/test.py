import argparse
import os
import os.path as osp

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--test_epoch', type=str, dest='test_epoch')
    parser.add_argument('--max_frames', type=int, help='Maximum number of frames to render.')
    parser.add_argument('--output_dir', help='Output root containing checkpoints and results.')
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error('--max_frames must be a positive integer')

    assert args.subject_id, "Please set subject ID"
    assert args.test_epoch, 'Test epoch is required.'
    return args

def main():
    # argument parse and create log
    args = parse_args()
    import torch
    import cv2
    from tqdm import tqdm
    from config import cfg
    cfg.set_args(args.subject_id, output_dir=args.output_dir)
    from base import Tester

    tester = Tester(args.test_epoch)
    tester._make_batch_generator()
    tester._make_model()
 
    rendered_frames = 0
    for itr, data in enumerate(tqdm(tester.batch_generator)):
        if args.max_frames is not None:
            remaining = args.max_frames - rendered_frames
            if remaining <= 0:
                break
            if remaining < data['img'].shape[0]:
                for key, value in data.items():
                    if isinstance(value, dict):
                        data[key] = {name: tensor[:remaining] for name, tensor in value.items()}
                    else:
                        data[key] = value[:remaining]
        # forward
        with torch.no_grad():
            out = tester.model(data, 'test', tester.model_epoch)

        human_img = out['human_img'].cpu().numpy()
        pri_lgm = out['human_asset']
        batch_size = human_img.shape[0]
        for i in range(batch_size):
            capture_id = str(data['capture_id'][i])
            frame_idx = int(data['frame_idx'][i])
            save_root_path = osp.join(cfg.result_dir, 'test', capture_id)
            os.makedirs(save_root_path, exist_ok=True)
            cv2.imwrite(osp.join(save_root_path, str(frame_idx) + '_human.png'), human_img[i].transpose(1,2,0)[:,:,::-1]*255)
        rendered_frames += batch_size

if __name__ == "__main__":
    main()
