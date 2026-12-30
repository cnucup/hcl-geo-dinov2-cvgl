import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import time
import math
import shutil
import sys
import torch
import pickle
import argparse
from dataclasses import dataclass
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from transformers import get_constant_schedule_with_warmup, get_polynomial_decay_schedule_with_warmup, get_cosine_schedule_with_warmup

from HCL_Geo.dataset.cvusa_fov_360_180_70 import CVUSADatasetEval, CVUSADatasetTrain
from HCL_Geo.transforms import get_transforms_train, get_transforms_val
from HCL_Geo.utils import setup_system, Logger, save_checkpoint_atomic, load_resume_checkpoint, append_metrics_csv, resolve_gps_dict_path
from HCL_Geo.trainer_class import train
from HCL_Geo.evaluate.cvusa_and_cvact_class import evaluate, calc_sim
from HCL_Geo.loss import InfoNCE_class
from HCL_Geo.model_expert_share_360_180_70 import TimmModel_Review_Share, TimmModel_Review_Share_3G1S

parser = argparse.ArgumentParser(description="PyTorch ImageNet Training")
parser.add_argument('--model',default='vit_base_patch14_dinov2.lvd142m',type=str,
                    help="the backbone for net (e.g. vit_base_patch14_dinov2.lvd142m or convnext_base.fb_in22k_ft_in1k_384)")
parser.add_argument('--img_size',default=378, type=int, 
                    help='the image_size for sat (multiple of 14 for DINOv2 ViT-B/14, e.g. 378)')
parser.add_argument('--mixed_precision',action='store_true',
                    help='use mixed_precision to trianing')
parser.add_argument('--seed', default=42, type=int,
                    help='choose seed for random')
parser.add_argument('--epochs', default=80, type=int,
                    help='the epoch for trainingf')
parser.add_argument('--batch_size',default=16, type=int,
                    help='batchsize for trian')
parser.add_argument('--verbose', action='store_true', 
                    help='the process for train and test')
parser.add_argument('--gpu_id', default=1, type=int,
                    help='the gpu_id for train')
parser.add_argument('--gpu_ids', default=1, type=int,
                    help='the gpu_ids for train')
# using data mining
parser.add_argument('--custom_sampling',action='store_true',
                    help='using data mining instead for random')
parser.add_argument('--gps_sample',action='store_true',
                    help='using gps for data mining in early training, same as sample4_geo')
parser.add_argument('--sim_sample',action='store_true',
                    help='using simility for data mining in early training, same as sample4_geo')
parser.add_argument('--neighbour_select',default=16,type=int,
                    help='the number of hard sample in one batch')
parser.add_argument('--neighbour_range',default=128,type=int,
                    help='the size of pool for selecting hard samples')
parser.add_argument('--gps_dict_path',default='',type=str,
                    help='the path for gps file using for gps_sample')
parser.add_argument('--eval_epoch',default=4,type=int,
                    help='eval every n Epoch')
parser.add_argument('--normalize_features',action='store_true',
                    help='normalize final features')
parser.add_argument('--clip_grad',default=100.,type=float,
                    help='clip gradient')
parser.add_argument('--label_smoothing',default=0.1,type=float)
parser.add_argument('--lr',default=0.0001,type=float,
                    help='learning rate')
parser.add_argument('--scheduler',default='cosine',type=str,
                    help='polynomial, cosine, constant, None')
parser.add_argument('--warmup_epochs',default=1 ,type=int,
                    help='the epoch for warmup')
parser.add_argument('--lr_end',default=0.00001 ,type=float,
                    help='the lr for learning end')
parser.add_argument('--data_folder',default='' ,type=str,
                    help='the dataset path')
parser.add_argument('--prob_rotate',default=0.75 ,type=float,
                    help='the probability of rotate for image')
parser.add_argument('--prob_flip',default=0.5 ,type=float,
                    help='the probability of flip for image')
parser.add_argument('--model_path',default='' ,type=str,
                    help='the path for saving model')
parser.add_argument('--zero_shot',action='store_true',
                    help='Eval before training')  
parser.add_argument('--checkpoint_start',default='' ,type=str,
                    help='Checkpoint to start from')  
parser.add_argument('--num_workers',default=4,type=int,
                    help='set num_workers to 4')  
parser.add_argument('--device',default='cuda',type=str,
                    help='train on GPU if available, cuda or cpu')  
parser.add_argument('--cudnn_benchmark',action='store_true',
                    help='for better performance')       
parser.add_argument('--limit_Fov', default=360, type=int,
                    help='the fov of grd image, 360, 180, 90, 70')
parser.add_argument('--Fov_Mix', default=0, type=int,
                    help='0,1,2')
parser.add_argument('--continue_learn', default=None, type=str, help='continue learning for eary to hard data flow')
parser.add_argument('--num_expert_blocks', default=1, type=int,
                    help='number of last k transformer blocks per expert in Stage II Review')
parser.add_argument('--use_lora', action='store_true',
                    help='enable LoRA parameter-efficient fine-tuning on ViT attention projections')
parser.add_argument('--lora_r', default=16, type=int,
                    help='LoRA rank r')
parser.add_argument('--lora_alpha', default=32.0, type=float,
                    help='LoRA scaling alpha')
parser.add_argument('--grad_checkpointing', action='store_true')
parser.add_argument('--backbone_lr', default=-1.0, type=float)
parser.add_argument('--layer_decay', default=1.0, type=float)
parser.add_argument('--heads_only', action='store_true')
parser.add_argument('--arch_mode', default='4g4s', choices=['4g4s', '3g1s'])




if __name__ == '__main__':

    args = parser.parse_args() 
    model_path = "{}/review".format(args.model_path)

    if not os.path.exists(model_path):
        os.makedirs(model_path)
    shutil.copyfile(__file__, "{}/train.py".format(model_path))


    # Redirect print to both console and log file
    sys.stdout = Logger(os.path.join(model_path, 'log.txt'))

    setup_system(seed=args.seed,
                 cudnn_benchmark=args.cudnn_benchmark,
                 cudnn_deterministic=False)

    #-----------------------------------------------------------------------------#
    # Model                                                                       #
    #-----------------------------------------------------------------------------#
        
    print("\nModel: {} | num_expert_blocks: {} | use_lora: {} (r={}, alpha={})".format(
        args.model, args.num_expert_blocks, args.use_lora, args.lora_r, args.lora_alpha
    ))


    model_cls = TimmModel_Review_Share_3G1S if args.arch_mode == '3g1s' else TimmModel_Review_Share
    model = model_cls(args.model,
                      pretrained=True,
                      img_size=args.img_size,
                      continue_learn=args.continue_learn,
                      num_expert_blocks=args.num_expert_blocks,
                      use_lora=args.use_lora,
                      lora_r=args.lora_r,
                      lora_alpha=args.lora_alpha)
    
    data_config = model.get_config()
    print(data_config)
    mean = data_config["mean"]
    std = data_config["std"]
    if "vit" in args.model or "dinov2" in args.model:
        img_size = (args.img_size // 14) * 14
        image_size_sat = (img_size, img_size)
        new_width = 756    # 54 * 14 -> 54 patch columns (~6.67 deg/column)
        new_hight = 140    # 10 * 14 -> 10 patch rows
        img_size_ground = (new_hight, new_width)
    else:
        img_size = args.img_size
        image_size_sat = (img_size, img_size)
        new_width = 768
        new_hight = round((224 / 1232) * new_width)
        img_size_ground = (new_hight, new_width)

    # Load pretrained Checkpoint    
    if args.checkpoint_start:  
        print("Start from:", args.checkpoint_start)
        model_state_dict = torch.load(args.checkpoint_start, map_location='cpu', weights_only=False)  
        model.load_state_dict(model_state_dict, strict=False)     
      
    # Data parallel
    print("GPUs available:", torch.cuda.device_count())  
    if torch.cuda.device_count() > 1 and args.gpu_ids > 1:
        model = torch.nn.DataParallel(model, device_ids=(0,1))
            
    # Model to device   
    model = model.to(args.device)
    model.set_grad_checkpointing(True)
    print('Gradient checkpointing enabled!')

    print("\nImage Size Sat:", image_size_sat)
    print("Image Size Ground:", img_size_ground)
    print("Mean: {}".format(mean))
    print("Std:  {}\n".format(std)) 


    # choose expert for train
    if args.heads_only:
        base_m = model.module if hasattr(model, 'module') else model
        for p in base_m.model.parameters():
            p.requires_grad = False
        print('Heads-only mode enabled: shared trunk (model.model) frozen.')

    for name, params in model.named_parameters():
        if params.requires_grad:
            print(name)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'{trainable_params:,} training parameters / {total_params:,} total parameters ({100.0 * trainable_params / max(total_params, 1):.2f}%).')

    #-----------------------------------------------------------------------------#
    # DataLoader                                                                  #
    #-----------------------------------------------------------------------------#

    # Transforms
    sat_transforms_train, ground_transforms_train = get_transforms_train(image_size_sat,
                                                                   img_size_ground,
                                                                   mean=mean,
                                                                   std=std,
                                                                   )
                                                                   
                                                                   
    # Train
    train_dataset = CVUSADatasetTrain(data_folder=args.data_folder ,
                                      transforms_query=ground_transforms_train,
                                      transforms_reference=sat_transforms_train,
                                      prob_flip=args.prob_flip,
                                      prob_rotate=args.prob_rotate,
                                      shuffle_batch_size=args.batch_size,
                                      )
    
    
    use_pw = args.num_workers > 0
    eval_bs = args.batch_size * 2

    train_dataloader = DataLoader(train_dataset,
                                  batch_size=args.batch_size,
                                  num_workers=args.num_workers,
                                  shuffle=not args.custom_sampling,
                                  pin_memory=True,
                                  persistent_workers=use_pw)
    
    
    # Eval
    sat_transforms_val, ground_transforms_val = get_transforms_val(image_size_sat,
                                                               img_size_ground,
                                                               mean=mean,
                                                               std=std,
                                                               )


    # Reference Satellite Images
    reference_dataset_test = CVUSADatasetEval(data_folder=args.data_folder ,
                                              split="test",
                                              img_type="reference",
                                              transforms=sat_transforms_val,
                                              )
    
    reference_dataloader_test = DataLoader(reference_dataset_test,
                                           batch_size=eval_bs,
                                           num_workers=args.num_workers,
                                           shuffle=False,
                                           pin_memory=True,
                                           persistent_workers=use_pw)
    
    
    
    # Query Ground Images Test
    query_dataset_test_360_know = CVUSADatasetEval(data_folder=args.data_folder ,
                                          split="test",
                                          img_type="query",    
                                          transforms=ground_transforms_val,
                                          limit_fov=360
                                          )
    
    query_dataloader_test_360_know = DataLoader(query_dataset_test_360_know,
                                       batch_size=eval_bs,
                                       num_workers=args.num_workers,
                                       shuffle=False,
                                       pin_memory=True,
                                       persistent_workers=use_pw)
    
    query_dataset_test_360 = CVUSADatasetEval(data_folder=args.data_folder ,
                                          split="test",
                                          img_type="query",    
                                          transforms=ground_transforms_val,
                                          limit_fov=360,
                                          noise = 360
                                          )
        
    query_dataloader_test_360 = DataLoader(query_dataset_test_360,
                                       batch_size=eval_bs,
                                       num_workers=args.num_workers,
                                       shuffle=False,
                                       pin_memory=True,
                                       persistent_workers=use_pw)
    query_dataset_test_270 = CVUSADatasetEval(data_folder=args.data_folder ,
                                          split="test",
                                          img_type="query",    
                                          transforms=ground_transforms_val,
                                          limit_fov=270,
                                          noise = 360
                                          )
        
    query_dataloader_test_270 = DataLoader(query_dataset_test_270,
                                       batch_size=eval_bs,
                                       num_workers=args.num_workers,
                                       shuffle=False,
                                       pin_memory=True,
                                       persistent_workers=use_pw)
    
    query_dataset_test_180 = CVUSADatasetEval(data_folder=args.data_folder ,
                                          split="test",
                                          img_type="query",    
                                          transforms=ground_transforms_val,
                                          limit_fov=180
                                          )
    
    query_dataloader_test_180 = DataLoader(query_dataset_test_180,
                                       batch_size=eval_bs,
                                       num_workers=args.num_workers,
                                       shuffle=False,
                                       pin_memory=True,
                                       persistent_workers=use_pw)    
    query_dataset_test_90 = CVUSADatasetEval(data_folder=args.data_folder ,
                                          split="test",
                                          img_type="query",    
                                          transforms=ground_transforms_val,
                                          limit_fov=90
                                          )
    
    query_dataloader_test_90 = DataLoader(query_dataset_test_90,
                                       batch_size=eval_bs,
                                       num_workers=args.num_workers,
                                       shuffle=False,
                                       pin_memory=True,
                                       persistent_workers=use_pw)
    query_dataset_test_70 = CVUSADatasetEval(data_folder=args.data_folder ,
                                          split="test",
                                          img_type="query",    
                                          transforms=ground_transforms_val,
                                          limit_fov=70
                                          )
    
    query_dataloader_test_70 = DataLoader(query_dataset_test_70,
                                       batch_size=eval_bs,
                                       num_workers=args.num_workers,
                                       shuffle=False,
                                       pin_memory=True,
                                       persistent_workers=use_pw)        
    print("Reference Images Test:", len(reference_dataset_test))
    print("Query Images Test:", len(query_dataset_test_360))
    
    
    #-----------------------------------------------------------------------------#
    # GPS Sample                                                                  #
    #-----------------------------------------------------------------------------#
    resolved_gps_path = resolve_gps_dict_path(args.gps_dict_path, args.data_folder, args.model_path)
    if args.gps_sample and resolved_gps_path and os.path.exists(resolved_gps_path):
        print(f"Loading GPS hard-negative dictionary from: {resolved_gps_path}")
        with open(resolved_gps_path, "rb") as f:
            sim_dict = pickle.load(f, encoding='iso-8859-1')
    else:
        if args.gps_sample:
            print("[Warning] --gps_sample enabled but valid --gps_dict_path not provided; starting with sim_dict=None.")
        sim_dict = None

    #-----------------------------------------------------------------------------#
    # Sim Sample                                                                  #
    #-----------------------------------------------------------------------------#
    
    if args.sim_sample:
    
        # Query Ground Images Train for simsampling
        query_dataset_train = CVUSADatasetEval(data_folder=args.data_folder ,
                                               split="train",
                                               img_type="query",   
                                               transforms=ground_transforms_val,                                           
                                               )
            
        query_dataloader_train = DataLoader(query_dataset_train,
                                            batch_size=eval_bs,
                                            num_workers=args.num_workers,
                                            shuffle=False,
                                            pin_memory=True,
                                            persistent_workers=use_pw)
        
        
        reference_dataset_train = CVUSADatasetEval(data_folder=args.data_folder ,
                                                   split="train",
                                                   img_type="reference", 
                                                   transforms=sat_transforms_val,
                                                   )
        
        reference_dataloader_train = DataLoader(reference_dataset_train,
                                                batch_size=eval_bs,
                                                num_workers=args.num_workers,
                                                shuffle=False,
                                                pin_memory=True,
                                                persistent_workers=use_pw)


        print("\nReference Images Train:", len(reference_dataset_train))
        print("Query Images Train:", len(query_dataset_train))        

    
    #-----------------------------------------------------------------------------#
    # Loss                                                                        #
    #-----------------------------------------------------------------------------#

    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    loss_function = InfoNCE_class(loss_function=loss_fn,
                            device=args.device,
                            )

    if args.mixed_precision:
        scaler = GradScaler(init_scale=2.**10)
    else:
        scaler = None
        
    #-----------------------------------------------------------------------------#
    # optimizer                                                                   #
    #-----------------------------------------------------------------------------#


    if args.backbone_lr >= 0 or args.layer_decay < 1.0:
        import re
        from collections import defaultdict
        base_bb_lr = args.backbone_lr if args.backbone_lr >= 0 else args.lr
        lr_buckets = defaultdict(list)
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            clean_name = pname[len('module.'):] if pname.startswith('module.') else pname
            m = re.match(r'^model\.blocks\.(\d+)\.', clean_name)
            if m:
                p_lr = base_bb_lr * (args.layer_decay ** (11 - int(m.group(1))))
            elif clean_name.startswith('model.'):
                p_lr = base_bb_lr * (args.layer_decay ** 12)
            else:
                p_lr = args.lr
            lr_buckets[p_lr].append(p)
        param_groups = [{'params': lr_buckets[v], 'lr': v} for v in sorted(lr_buckets.keys(), reverse=True)]
        print(f'Layer-wise param groups (heads={args.lr:.2e}, bb_base={base_bb_lr:.2e}, decay={args.layer_decay}):')
        for ig, g in enumerate(param_groups):
            print(f'  group {ig}: lr={g["lr"]:.6e}, params={sum(x.numel() for x in g["params"]):,}')
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)


    #-----------------------------------------------------------------------------#
    # Scheduler                                                                   #
    #-----------------------------------------------------------------------------#

    train_steps = len(train_dataloader) * args.epochs
    warmup_steps = len(train_dataloader) * args.warmup_epochs
       
    if args.scheduler == "polynomial":
        print("\nScheduler: polynomial - max LR: {} - end LR: {}".format(args.lr, args.lr_end))  
        scheduler = get_polynomial_decay_schedule_with_warmup(optimizer,
                                                              num_training_steps=train_steps,
                                                              lr_end = args.lr_end,
                                                              power=1.5,
                                                              num_warmup_steps=warmup_steps)
        
    elif args.scheduler == "cosine":
        print("\nScheduler: cosine - max LR: {}".format(args.lr))   
        scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                    num_training_steps=train_steps,
                                                    num_warmup_steps=warmup_steps)
        
    elif args.scheduler == "constant":
        print("\nScheduler: constant - max LR: {}".format(args.lr))   
        scheduler =  get_constant_schedule_with_warmup(optimizer,
                                                       num_warmup_steps=warmup_steps)
           
    else:
        scheduler = None
        
    print("Warmup Epochs: {} - Warmup Steps: {}".format(str(args.warmup_epochs).ljust(2), warmup_steps))
    print("Train Epochs:  {} - Train Steps:  {}".format(args.epochs, train_steps))
        
        
    #-----------------------------------------------------------------------------#
    # Zero Shot                                                                   #
    #-----------------------------------------------------------------------------#
    if args.zero_shot:
        print("\n{}[{}]{}".format(30*"-", "Zero Shot", 30*"-"))  

      
        r1_test_fov360_know = evaluate(config=args,
                            model=model,
                            reference_dataloader=reference_dataloader_test,
                            query_dataloader=query_dataloader_test_360_know, 
                            ranks=[1, 5, 10],
                            step_size=1000,
                            cleanup=True,
                            limit_fov=360)
        
        r1_test_fov360 = evaluate(config=args,
                            model=model,
                            reference_dataloader=reference_dataloader_test,
                            query_dataloader=query_dataloader_test_360, 
                            ranks=[1, 5, 10],
                            step_size=1000,
                            cleanup=True,
                            limit_fov=360)
        r1_test_fov270 = evaluate(config=args,
                            model=model,
                            reference_dataloader=reference_dataloader_test,
                            query_dataloader=query_dataloader_test_270, 
                            ranks=[1, 5, 10],
                            step_size=1000,
                            cleanup=True,
                            limit_fov=270)
        r1_test_fov180 = evaluate(config=args,
                            model=model,
                            reference_dataloader=reference_dataloader_test,
                            query_dataloader=query_dataloader_test_180, 
                            ranks=[1, 5, 10],
                            step_size=1000,
                            cleanup=True,
                            limit_fov=180)
        r1_test_fov90 = evaluate(config=args,
                            model=model,
                            reference_dataloader=reference_dataloader_test,
                            query_dataloader=query_dataloader_test_90, 
                            ranks=[1, 5, 10],
                            step_size=1000,
                            cleanup=True,
                            limit_fov=90)
        r1_test_fov70 = evaluate(config=args,
                            model=model,
                            reference_dataloader=reference_dataloader_test,
                            query_dataloader=query_dataloader_test_70, 
                            ranks=[1, 5, 10],
                            step_size=1000,
                            cleanup=True,
                            limit_fov=70)
        
        if args.sim_sample:
            r1_train, sim_dict = calc_sim(config=args,
                                          model=model,
                                          reference_dataloader=reference_dataloader_train,
                                          query_dataloader=query_dataloader_train, 
                                          ranks=[1, 5, 10],
                                          step_size=1000,
                                          cleanup=True)
                
    #-----------------------------------------------------------------------------#
    # Auto-Resume & Shuffle                                                       #
    #-----------------------------------------------------------------------------#
    start_epoch, best_score, sim_dict = load_resume_checkpoint(
        model_path, model, optimizer, scheduler=scheduler, scaler=scaler, sim_dict=sim_dict, device=args.device,
        steps_per_epoch=len(train_dataloader)
    )
    if start_epoch >= args.epochs:
        print(f"\n[Auto-Resume] Review stage already completed ({start_epoch}/{args.epochs} epochs). Skipping!")
        sys.exit(0)

    if args.custom_sampling:
        train_dataloader.dataset.shuffle(sim_dict,
                                         neighbour_select=args.neighbour_select,
                                         neighbour_range=args.neighbour_range)

    #-----------------------------------------------------------------------------#
    # Train                                                                       #
    #-----------------------------------------------------------------------------#
    for epoch in range(start_epoch + 1, args.epochs + 1):

        print("\n{}[Epoch: {}]{}".format(30*"-", epoch, 30*"-"))

        train_loss = train(args,
                           model,
                           dataloader=train_dataloader,
                           loss_function=loss_function,
                           optimizer=optimizer,
                           scheduler=scheduler,
                           scaler=scaler)

        current_lr = optimizer.param_groups[0]['lr']
        print("Epoch: {}, Train Loss = {:.4f}, Lr = {:.6f}".format(epoch,
                                                                   train_loss,
                                                                   current_lr))

        row_metrics = {
            'epoch': epoch,
            'train_loss': round(float(train_loss), 4),
            'lr': round(float(current_lr), 8),
            'r1_360_know': '',
            'r1_360': '',
            'r1_270': '',
            'r1_180': '',
            'r1_90': '',
            'r1_70': '',
            'avg_r1': '',
            'best_avg_r1': round(float(best_score), 4),
        }

        # evaluate
        if (epoch % args.eval_epoch == 0 and epoch != 0) or epoch == args.epochs:

            print("\n{}[{}]{}".format(30*"-", "Evaluate", 30*"-"))

            r1_test_fov360_know = evaluate(config=args,
                               model=model,
                               reference_dataloader=reference_dataloader_test,
                               query_dataloader=query_dataloader_test_360_know,
                               ranks=[1, 5, 10],
                               step_size=1000,
                               cleanup=True,
                               limit_fov=360)

            r1_test_fov360 = evaluate(config=args,
                               model=model,
                               reference_dataloader=reference_dataloader_test,
                               query_dataloader=query_dataloader_test_360,
                               ranks=[1, 5, 10],
                               step_size=1000,
                               cleanup=True,
                               limit_fov=360)
            r1_test_fov270 = evaluate(config=args,
                               model=model,
                               reference_dataloader=reference_dataloader_test,
                               query_dataloader=query_dataloader_test_270,
                               ranks=[1, 5, 10],
                               step_size=1000,
                               cleanup=True,
                               limit_fov=270)
            r1_test_fov180 = evaluate(config=args,
                               model=model,
                               reference_dataloader=reference_dataloader_test,
                               query_dataloader=query_dataloader_test_180,
                               ranks=[1, 5, 10],
                               step_size=1000,
                               cleanup=True,
                               limit_fov=180)
            r1_test_fov90 = evaluate(config=args,
                               model=model,
                               reference_dataloader=reference_dataloader_test,
                               query_dataloader=query_dataloader_test_90,
                               ranks=[1, 5, 10],
                               step_size=1000,
                               cleanup=True,
                               limit_fov=90)
            r1_test_fov70 = evaluate(config=args,
                               model=model,
                               reference_dataloader=reference_dataloader_test,
                               query_dataloader=query_dataloader_test_70,
                               ranks=[1, 5, 10],
                               step_size=1000,
                               cleanup=True,
                               limit_fov=70)
            if args.sim_sample:
                r1_train, sim_dict = calc_sim(config=args,
                                              model=model,
                                              reference_dataloader=reference_dataloader_train,
                                              query_dataloader=query_dataloader_train,
                                              ranks=[1, 5, 10],
                                              step_size=1000,
                                              cleanup=True)

            avg_r1 = (r1_test_fov360_know + r1_test_fov360 + r1_test_fov270 + r1_test_fov180 + r1_test_fov90 + r1_test_fov70) / 6.0
            state_to_save = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            torch.save(
                state_to_save,
                '{}/weights_e{}_360know_{:.4f}_360_{:.4f}_270_{:.4f}_180_{:.4f}_90_{:.4f}_70_{:.4f}.pth'.format(
                    model_path, epoch, r1_test_fov360_know, r1_test_fov360, r1_test_fov270, r1_test_fov180, r1_test_fov90, r1_test_fov70
                )
            )
            if avg_r1 > best_score:
                best_score = avg_r1
                torch.save(state_to_save, '{}/best_model.pth'.format(model_path))
                print(f"[Best Model Updated] New best Avg R@1: {best_score:.4f} saved to {model_path}/best_model.pth")

            row_metrics.update({
                'r1_360_know': round(float(r1_test_fov360_know), 4),
                'r1_360': round(float(r1_test_fov360), 4),
                'r1_270': round(float(r1_test_fov270), 4),
                'r1_180': round(float(r1_test_fov180), 4),
                'r1_90': round(float(r1_test_fov90), 4),
                'r1_70': round(float(r1_test_fov70), 4),
                'avg_r1': round(float(avg_r1), 4),
                'best_avg_r1': round(float(best_score), 4),
            })

        append_metrics_csv(model_path, row_metrics)

        # Save atomic resume checkpoint after every epoch (never overwrites best_model.pth)
        save_checkpoint_atomic(model_path, epoch, model, optimizer, scheduler, scaler, best_score, sim_dict)

        if args.custom_sampling:
            train_dataloader.dataset.shuffle(sim_dict,
                                             neighbour_select=args.neighbour_select,
                                             neighbour_range=args.neighbour_range)

    final_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    torch.save(final_state, '{}/weights_end.pth'.format(model_path))
    
