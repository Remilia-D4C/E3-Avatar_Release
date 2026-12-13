import argparse

def training_batches(loader, steps):
    completed = 0
    while completed < steps:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
            completed += 1
            if completed >= steps:
                return
        if not yielded:
            raise ValueError('Training loader is empty')

def apply_point_budget(model, requested_limit):
    if requested_limit is None:
        return
    gaussian = model.module.human_gaussian
    if requested_limit > 0 and int(gaussian.point_num) > requested_limit:
        raise ValueError('Requested Gaussian cap is below the loaded checkpoint point count. '
                         'Choose a larger cap or use --max_gaussians 0.')
    gaussian.rdc.max_points.fill_(requested_limit)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--continue', dest='continue_train', action='store_true')
    parser.add_argument('--steps_per_epoch', type=int, help='Training steps per stage (default 1500; repeat loader if necessary).')
    parser.add_argument('--output_dir', help='Output root for checkpoints, logs, and results.')
    parser.add_argument('--max_gaussians', type=int, nargs='?', const=60000,
                        help='Enable point cap (60000 when value omitted); 0 disables. New runs default to disabled; resume preserves saved mode unless specified.')
    parser.add_argument('--prior_path', help='Gaussian PLY for feature-based initialization.')
    parser.add_argument('--prior_encoding', choices=('auto', 'splat', 'activated'), default='auto')
    parser.add_argument('--prior_color_encoding', choices=('auto', 'sh', 'rgb'), default='auto')
    parser.add_argument('--reference_capture', help='Training capture matching the prior image.')
    parser.add_argument('--reference_frame', type=int, help='Training frame matching the prior image.')
    parser.add_argument('--fi_masks_dir', help='Four clothing masks named azimuth_000/090/180/270.png.')
    parser.add_argument('--fi_parser_model', help='Local path or model ID of the clothing parser.')

    args = parser.parse_args()
    if args.steps_per_epoch is not None and args.steps_per_epoch <= 0:
        parser.error('--steps_per_epoch must be a positive integer')
    if args.max_gaussians is not None and args.max_gaussians < 0:
        parser.error('--max_gaussians must be nonnegative (0 disables the cap)')
    assert args.subject_id, "Please set subject ID"
    return args
   
def main():
    args = parse_args()

    import torch
    from config import cfg
    cfg.set_args(args.subject_id, args.continue_train, output_dir=args.output_dir)
    cfg.fi_prior_path = args.prior_path
    cfg.fi_prior_encoding = args.prior_encoding
    cfg.fi_color_encoding = args.prior_color_encoding
    cfg.fi_reference_capture = args.reference_capture
    cfg.fi_reference_frame = args.reference_frame
    cfg.fi_masks_dir = args.fi_masks_dir
    if args.max_gaussians is not None:
        cfg.rdc_max_points = args.max_gaussians
    if args.fi_parser_model is not None:
        cfg.fi_parser_model = args.fi_parser_model
    from base import Trainer
    trainer = Trainer()
    trainer._make_batch_generator()
    steps_per_epoch = args.steps_per_epoch or cfg.stage_iterations
    trainer.itr_per_epoch = steps_per_epoch
    trainer._make_model()
    apply_point_budget(trainer.model, args.max_gaussians)

    for epoch in range(trainer.start_epoch, cfg.end_epoch):
        if epoch == 1 and trainer.start_epoch == 0:
            cfg.set_continue(True)
            trainer._make_model(epoch)

        trainer.tot_timer.tic()
        trainer.read_timer.tic()
        torch.cuda.reset_peak_memory_stats()
        completed_steps = 0
        for itr, data in enumerate(training_batches(trainer.batch_generator, steps_per_epoch)):
            trainer.read_timer.toc()
            trainer.gpu_timer.tic()

            cur_itr = epoch * steps_per_epoch + itr
            cfg.set_stage(cur_itr)

            tot_itr = cfg.end_epoch * steps_per_epoch
            trainer.set_lr(cur_itr, tot_itr)

            trainer.optimizer.zero_grad()  
            loss , stats , out= trainer.model(data,'train',epoch)  
            loss = {k: loss[k].mean() for k in loss}
            total_loss = sum(loss.values())
            if not torch.isfinite(total_loss).item():
                raise FloatingPointError('Non-finite loss at epoch %d, step %d: %s' %
                                         (epoch, itr, {key: value.detach().item() for key, value in loss.items()}))
            total_loss.backward()
            for group in trainer.optimizer.param_groups:
                for parameter in group['params']:
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                        raise FloatingPointError('Non-finite gradient in %s, epoch %d step %d' % (group.get('name'), epoch, itr))
            trainer.optimizer.step()

            if epoch == 0 and cur_itr <= int(trainer.model.module.human_gaussian.rdc.end_step):
                with torch.no_grad():
                    stats['mean_2d_grad'] = torch.stack([x.grad.detach() for x in stats['mean_2d']])
                    stats.pop('mean_2d', None)
                    stats = {k: v for k, v in stats.items()}
                    trainer.model.module.adjust_gaussians(stats, trainer.model.module.human_gaussian, cur_itr,
                                                          trainer.optimizer , epoch)

            completed_steps += 1

            trainer.gpu_timer.toc()
            screen = [
                'Epoch %d/%d itr %d/%d:' % (epoch, cfg.end_epoch, itr, trainer.itr_per_epoch),
                'speed: %.2f(%.2fs r%.2f)s/itr' % (
                    trainer.tot_timer.average_time, trainer.gpu_timer.average_time, trainer.read_timer.average_time),
                '%.2fh/epoch' % (trainer.tot_timer.average_time / 3600. * trainer.itr_per_epoch),
            ]
            screen += ['%s: %.4f' % ('loss_' + k, v.detach()) for k, v in loss.items()]  
            trainer.logger.info(' '.join(screen))  
            print(cfg.model_dir)

            trainer.tot_timer.toc()
            trainer.tot_timer.tic()
            trainer.read_timer.tic()
            cur_itr += 1
        trainer.logger.info('Epoch %d finished with %d/%d steps, %d Gaussians, peak GPU memory %.1f MiB' %
                            (epoch, completed_steps, steps_per_epoch,
                             int(trainer.model.module.human_gaussian.point_num.item()),
                             torch.cuda.max_memory_allocated() / (1024 ** 2)))
        if epoch in [0,1]:
            trainer.save_model({
                'epoch': epoch,
                'network': trainer.model.module.state_dict(),  
                'optimizer': trainer.optimizer.state_dict(),  
                'training_config': {
                    'steps_per_stage': steps_per_epoch,
                    'rdc': trainer.model.module.human_gaussian.rdc.configuration(),
                    'image_loss_weights': {'huber': cfg.rgb_loss_weight, 'ssim': cfg.ssim_loss_weight, 'lpips': cfg.lpips_weight},
                    'msr_regularization': {'mean': cfg.msr_mean_reg_weight, 'log_scale': cfg.msr_scale_reg_weight,
                                           'rotation_quaternion_residual': cfg.msr_rotation_reg_weight},
                    'joint_regularization': cfg.joint_reg_weight,
                    'position_lr': cfg.position_lr_init, 'msr_lr': cfg.msr_lr,
                    'msr': trainer.model.module.human_gaussian.msr.configuration(),
                    'refinement_space': 'canonical offsets before LBS',
                    'stage2_frozen': ['rgb', 'opacity', 'shape_param', 'joint_offset'],
                },
            }, epoch)

if __name__ == "__main__":
    main()
