#!/usr/bin/env python
from tqdm import tqdm
import argparse
from datetime import datetime
import builtins
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import sys
sys.path.append('./')
from sklearn.metrics import accuracy_score, f1_score, roc_curve, auc
import video_dataset
import checkpoint
from VitaCLIP_model_adapter1 import VitaCLIP

from collections import OrderedDict

def setup_print(is_master: bool):
    """
    This function disables printing when not in master process
    """
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            now = datetime.now().time()
            builtin_print('[{}] '.format(now), end='')  # print with time stamp
            builtin_print(*args, **kwargs)

    builtins.print = print


def main():
    # torch.autograd.set_detect_anomaly(True)
    parser = argparse.ArgumentParser()

    video_dataset.setup_arg_parser(parser)
    checkpoint.setup_arg_parser(parser)

    # train settings
    parser.add_argument('--eval_only', action='store_true',
                        help='run evaluation only')
    parser.add_argument('--save_freq', type=int, default=10,
                        help='save a checkpoint every N steps')
    parser.add_argument('--eval_freq', type=int, default=1,
                        help='evaluate every N steps')
    parser.add_argument('--print_freq', type=int, default=10,
                        help='print log message every N steps')
    parser.add_argument('--lr', type=float, default=4e-4,
                        help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='optimizer weight decay')
    parser.add_argument('--batch_split', type=int, default=1,
                        help='optionally split the batch into smaller shards and forward/backward one shard '
                             'at a time to avoid out-of-memory error.')

    # backbone and checkpoint paths
    parser.add_argument('--backbone_path', type=str,
                        help='path to pretrained backbone weights', default='./pretrained/clip_pretrained.pth')
    parser.add_argument('--checkpoint_path', type=str,
                        help='path to pretrained checkpoint weights', default=None)
    
    # model params
    parser.add_argument('--patch_size', type=int, default=16,
                        help='patch size of patch embedding')
    parser.add_argument('--num_heads', type=int, default=12,
                        help='number of transformer heads')
    parser.add_argument('--num_layers', type=int, default=12,
                        help='number of transformer layers')
    parser.add_argument('--feature_dim', type=int, default=768,
                        help='transformer feature dimension')
    parser.add_argument('--embed_dim', type=int, default=512,
                        help='clip projection embedding size')
    parser.add_argument('--mlp_factor', type=float, default=4.0,
                        help='transformer mlp factor')
    parser.add_argument('--cls_dropout', type=float, default=0.5,
                        help='dropout rate applied before the final classification linear projection')
    parser.add_argument('--epochs', type=int, default=100, help='number of training epochs')
    parser.add_argument('--device', type=str, default='cuda',
                        help='training device, e.g. cuda, cuda:1, or cpu')
    # zeroshot evaluation
    parser.add_argument('--zeroshot_evaluation', action='store_true', dest='zeroshot_evaluation',
                        help='set into zeroshot evaluation mode')
    parser.add_argument('--zeroshot_text_features_path', type=str, default='./ucf101_text_features_B16/class-only.pth',
                        help='path to saved clip text features to be used for zeroshot evaluation')

    #fp16
    parser.add_argument('--use_fp16', action='store_true', dest='fp16',
                        help='disable fp16 during training or inference')
    parser.set_defaults(fp16=True)



    # use summary token attn
    parser.add_argument('--use_summary_token', action='store_true', dest='use_summary_token',
                        help='use summary token')
    parser.add_argument('--use_micro_difference_token', action='store_true', dest='use_micro_difference_token',
                        help='use the micro-difference-aware prompt')
    # use local prompts
    parser.add_argument('--use_local_prompts', action='store_true', dest='use_local_prompts',
                        help='use local (frame-level conditioned) prompts')
    # use global prompts
    parser.add_argument('--use_global_prompts', action='store_true', dest='use_global_prompts',
                        help='use global (video-level unconditioned) prompts')
    parser.add_argument('--num_global_prompts', type=int, default=8,
                        help='number of global prompts')
    # set defaults
    parser.set_defaults(use_summary_token=True, use_local_prompts=True, use_global_prompts=True,use_micro_difference_token=True)

    # text prompt learning
    parser.add_argument('--use_text_prompt_learning', action='store_true', dest='use_text_prompt_learning',
                        help='use coop text prompt learning',default=True)
    parser.add_argument('--text_context_length', type=int, default=77,
                        help='text model context length')
    parser.add_argument('--text_vocab_size', type=int, default=49408,
                        help='text model vocab size')
    parser.add_argument('--text_transformer_width', type=int, default=512,
                        help='text transformer width')
    parser.add_argument('--text_transformer_heads', type=int, default=8,
                        help='text transformer heads')
    parser.add_argument('--text_transformer_layers', type=int, default=12,
                        help='text transformer layers')
    parser.add_argument('--text_num_prompts', type=int, default=8,
                        help='number of text prompts')
    parser.add_argument('--text_prompt_pos', type=str, default='end',
                        help='postion of text prompt')
    parser.add_argument('--text_prompt_init', type=str, default='',
                        help='initialization to be used for text prompt. Leave empty for random')
    parser.add_argument('--use_text_prompt_CSC', action='store_true', dest='text_prompt_CSC',
                        help='use Class Specific Context in text prompt')
    parser.add_argument('--text_prompt_classes_local_path', type=str, default='classes/deception_truth_local.txt',
                        help='path of classnames txt file')
    parser.add_argument('--text_prompt_classes_global_path', type=str,
                        default='classes/deception_truth_global.txt',
                        help='path of classnames txt file')
    args = parser.parse_args()

    # os.environ['MASTER_ADDR'] = 'localhost'
    # os.environ['MASTER_PORT'] = '5678'
    # dist.init_process_group(backend='gloo',init_method='env://',rank=0,world_size=int(os.environ['WORLD_SIZE']) if 'WORLD_SIZE' in os.environ else 1)


    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available; pass --device cpu for a CPU smoke test.')

    model = VitaCLIP(
        # load weights
        backbone_path=args.backbone_path,
        # data shape
        input_size=(args.spatial_size, args.spatial_size),
        num_frames=args.num_frames,
        # model def
        feature_dim=args.feature_dim,
        patch_size=(args.patch_size, args.patch_size),
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        mlp_factor=args.mlp_factor,
        embed_dim=args.embed_dim,
        # use summary token
        use_summary_token=args.use_summary_token,
        use_micro_difference_token=args.use_micro_difference_token,
        # use local prompts
        use_local_prompts=args.use_local_prompts,
        # use global prompts
        use_global_prompts=args.use_global_prompts,
        num_global_prompts=args.num_global_prompts,
        # use text prompt learning
        use_text_prompt_learning=args.use_text_prompt_learning,
        text_context_length=args.text_context_length,
        text_vocab_size=args.text_vocab_size,
        text_transformer_width=args.text_transformer_width,
        text_transformer_heads=args.text_transformer_heads,
        text_transformer_layers=args.text_transformer_layers,
        text_num_prompts=args.text_num_prompts,
        text_prompt_pos=args.text_prompt_pos,
        text_prompt_init=args.text_prompt_init,
        text_prompt_CSC=args.text_prompt_CSC,
        text_prompt_classes_global_path=args.text_prompt_classes_global_path,
        text_prompt_classes_local_path=args.text_prompt_classes_local_path,
        # zeroshot eval
        zeroshot_evaluation=args.zeroshot_evaluation,
        zeroshot_text_features_path=args.zeroshot_text_features_path,
    )

    if args.checkpoint_path:
        print('loading checkpoint')
        ckpt = torch.load(args.checkpoint_path, map_location='cpu')
        state_dict = ckpt.get('model', ckpt)
        state_dict = OrderedDict(
            (k[len('module.'):] if k.startswith('module.') else k, v)
            for k, v in state_dict.items()
        )
        model.load_state_dict(state_dict, strict=True)
    
    
    print(model)

    print('----------------------------------------------------')
    print('Trainable Parameters')
    for name, param in model.named_parameters():
        if "micro_difference_attn_layer" in name:
            param.requires_grad = True
    for name, param in model.named_parameters():
        if param.requires_grad == True:
            print(name)
    print('----------------------------------------------------')
    model.to(device)


    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * args.batch_size)
    use_amp = args.fp16 and device.type == 'cuda'
    loss_scaler = torch.cuda.amp.grad_scaler.GradScaler(enabled=use_amp)
    criterion = torch.nn.CrossEntropyLoss()

    resume_step = checkpoint.resume_from_checkpoint(model, optimizer, lr_sched, loss_scaler, args)

    val_loader = video_dataset.create_val_loader(args)
    if args.eval_only:
        print('Running in eval_only mode.')
        model.eval()
        evaluate(model, val_loader)
        return
    else:
        assert args.train_list_path is not None, 'Train list path must be specified if not in eval_only mode.'
        train_loader = video_dataset.create_train_loader(args, resume_step=resume_step)

    batch_st, train_st = datetime.now(), datetime.now()
    best_metrics = {'epoch': -1, 'acc': 0, 'f1': 0, 'auc': 0}
    for epoch in range(args.epochs):
        print(f'---------------------epoch:{epoch}-----------------------')
        model.train()
        hit1, loss_value = 0, 0
        total_loss = 0
        for i, (data, labels) in enumerate(train_loader, resume_step):
            data, labels = data.to(device), labels.to(device)
            data_ed = datetime.now()
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(data)
                loss = criterion(logits, labels)

            if labels.dtype == torch.long: # no mixup, can calculate accuracy
                hit1 = (logits.topk(1, dim=1)[1] == labels.view(-1, 1)).sum().item()/args.batch_size
            loss_value = loss.item()

            loss_scaler.scale(loss).backward()
            loss_scaler.step(optimizer)  # ✅ 先更新优化器
            loss_scaler.update()  # ✅ 再更新 loss_scaler
            lr_sched.step()
            # loss_scaler.step(optimizer)
            # loss_scaler.update()
            # lr_sched.step()
            total_loss += loss.item()
            batch_ed = datetime.now()

            if i % args.print_freq == 0:
                print(
                    f'batch_time: {(batch_ed - batch_st).total_seconds():.3f}  '
                    f'data_time: {(data_ed - batch_st).total_seconds():.3f}  '
                    f'lr: {optimizer.param_groups[0]["lr"]:.6f}  '
                    f'loss: {loss_value:.6f}' + (
                        f'  acc1: {hit1 * 100:.2f}%' if labels.dtype == torch.long else ''
                    )
                )
            batch_st = datetime.now()
        average_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch}: Average Loss = {average_loss:.4f}")

        if (epoch + 1 ) % args.save_freq == 0:
            checkpoint.save_checkpoint(model, optimizer, lr_sched, loss_scaler, epoch + 1, args)
        if (epoch + 1 ) % args.eval_freq == 0:
            print('Start model evaluation at epoch', epoch)
            model.eval()
            acc, f1, auc_score = evaluate(model, val_loader)
            if acc > best_metrics['acc']:
                best_metrics = {'epoch': epoch, 'acc': acc, 'f1': f1, 'auc': auc_score}
            model.train()
    print(
        f"Best Epoch: {best_metrics['epoch']}, ACC: {best_metrics['acc']:.4f}, "f"F1: {best_metrics['f1']:.4f}, AUC: {best_metrics['auc']:.4f}")


def evaluation(labels, preds, scores):
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro')
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    auc_score = auc(fpr, tpr)
    return acc, f1, auc_score

def evaluate(model: torch.nn.Module, loader: torch.utils.data.DataLoader):
    tot, hit1, hit5 = 0, 0, 0
    all_preds, all_labels, all_scores = [], [], []
    device = next(model.parameters()).device
    eval_st = datetime.now()
    for data, labels in loader:
        data, labels = data.to(device), labels.to(device)
        assert data.size(0) == 1
        if data.ndim == 6:
            data = data[0] # now the first dimension is number of views

        with torch.no_grad():
            logits = model(data)
            scores = logits.softmax(dim=-1).mean(dim=0)

        tot += 1
        hit1 += (scores.topk(1)[1] == labels).sum().item()
        #hit5 += (scores.topk(5)[1] == labels).sum().item()
        all_preds.extend(scores.topk(1)[1].cpu().numpy())
        all_scores.extend(scores[1].view(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        # if tot % 20 == 0:
        #     print(f'[Evaluation] num_samples: {tot}  '
        #           f'ETA: {(datetime.now() - eval_st) / tot * (len(loader) - tot)}  '
        #           f'cumulative_acc1: {hit1 / tot * 100.:.2f}%')

    # sync_tensor = torch.LongTensor([tot, hit1]).cuda()
    # dist.all_reduce(sync_tensor)
    # tot, hit1 = sync_tensor.cpu().tolist()
    acc, f1, auc_score = evaluation(all_labels, all_preds, all_scores)

    print(f'Accuracy on validation set: acc={acc}%, f1={f1}%, auc={auc_score}%')
    return acc, f1, auc_score
if __name__ == '__main__': main()
