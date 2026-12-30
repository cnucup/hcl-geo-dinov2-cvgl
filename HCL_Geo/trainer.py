import time
import torch
from tqdm import tqdm
from .utils import AverageMeter
from torch.cuda.amp import autocast
import torch.nn.functional as F
def train_fig(train_config, model, dataloader, loss_function, optimizer, scheduler=None, scaler=None):

    # set model train mode
    model.train()
    
    losses = AverageMeter()
    
    # wait before starting progress bar
    time.sleep(0.1)
    
    # Zero gradients for first step
    optimizer.zero_grad(set_to_none=True)
    
    step = 1
    
    if train_config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader
    
    # for loop over one epoch
    for query, query_fov, reference, ids, noise_label in bar:
        
        if scaler:
            with autocast():
            
                # data (batches) to device   
                query = query.to(train_config.device)
                reference = reference.to(train_config.device)
                query_fov = query_fov.to(train_config.device)
                noise_label = noise_label.to(train_config.device)
            
                # Forward pass
                features1, features2 = model(img1=query_fov, img2=reference)
                if hasattr(model, 'module'): 
                    loss = loss_function(features1, features2, model.module.logit_scale.exp())
                else:
                    loss = loss_function(features1, features2, model.logit_scale.exp()) 
                losses.update(loss.item())
                
                  
            scaler.scale(loss).backward()
            
            # Gradient clipping 
            if train_config.clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_value_(model.parameters(), train_config.clip_grad) 
            
            # Update model parameters (weights)
            scaler.step(optimizer)
            scaler.update()

            # Zero gradients for next step
            optimizer.zero_grad()
            
            # Scheduler
            if train_config.scheduler == "polynomial" or train_config.scheduler == "cosine" or train_config.scheduler ==  "constant":
                scheduler.step()
   
        else:
        
            # data (batches) to device   
            query = query.to(train_config.device)
            reference = reference.to(train_config.device)

            # Forward pass
            features1, features2 = model(query_fov, reference)
            if hasattr(model, 'module'): 
                loss = loss_function(features1, features2, model.module.logit_scale.exp())
            else:
                loss = loss_function(features1, features2, model.logit_scale.exp()) 
            losses.update(loss.item())

            # Calculate gradient using backward pass
            loss.backward()
            
            # Gradient clipping 
            if train_config.clip_grad:
                torch.nn.utils.clip_grad_value_(model.parameters(), train_config.clip_grad)                  
            
            # Update model parameters (weights)
            optimizer.step()
            # Zero gradients for next step
            optimizer.zero_grad()
            
            # Scheduler
            if train_config.scheduler == "polynomial" or train_config.scheduler == "cosine" or train_config.scheduler ==  "constant":
                scheduler.step()
        
        
        
        if train_config.verbose:
            
            monitor = {"loss": "{:.4f}".format(loss.item()),
                       "loss_avg": "{:.4f}".format(losses.avg),
                       "lr" : "{:.6f}".format(optimizer.param_groups[0]['lr'])}
            
            bar.set_postfix(ordered_dict=monitor)
        
        step += 1

    if train_config.verbose:
        bar.close()

    return losses.avg

def train(train_config, model, dataloader, loss_function, optimizer, scheduler=None, scaler=None,model_teacher=None, noise = 0):

    # set model train mode
    model.train()
    if model_teacher:
        model_teacher.eval()

    losses = AverageMeter()
    
    # wait before starting progress bar
    time.sleep(0.1)
    
    # Zero gradients for first step
    optimizer.zero_grad(set_to_none=True)
    
    step = 1
    
    if train_config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader
    
    # for loop over one epoch
    for query, query_fov, reference, ids, noise_label in bar:
        if scaler:
            with autocast():
            
                # data (batches) to device   
                query = query.to(train_config.device)
                reference = reference.to(train_config.device)
                query_fov = query_fov.to(train_config.device)
                noise_label = noise_label.to(train_config.device)
            
                # Forward pass (single-pass teacher extraction: 4x faster than original 4-pass teacher call)
                teacher_full, features1_fov, features2_fov = None, None, None
                if model_teacher:
                    with torch.no_grad():
                        if hasattr(model_teacher, 'forward_query_and_fov'):
                            teacher_full, features1_fov = model_teacher.forward_query_and_fov(
                                img1=query, noise_pred=noise_label, limit_FoV=train_config.limit_Fov
                            )
                        else:
                            teacher_full, _ = model_teacher(img1=query, img2=reference)
                            features1_fov, features2_fov = model_teacher(
                                img1=query, img2=reference, noise_pred=noise_label, limit_FoV=train_config.limit_Fov
                            )

                if train_config.noise == 360:
                    features1, features2, noise_pred = model(img1=query_fov, img2=reference, teacher=teacher_full)
                else:
                    out = model(img1=query_fov, img2=reference)
                    features1, features2 = out[0], out[1]
                logit_scale = model.module.logit_scale.exp() if hasattr(model, 'module') else model.logit_scale.exp()
                if train_config.noise == 360 and model_teacher is None:
                    loss = loss_function(features1, features2, noise_pred=noise_pred, noise_gt=noise_label, logit_scale=logit_scale)
                elif train_config.noise == 360 and model_teacher is not None:
                    loss = loss_function(features1, features2, noise_pred, noise_label, features1_fov, features2_fov, logit_scale)
                elif train_config.noise == 0:
                    loss = loss_function(features1, features2, logit_scale=logit_scale)
                else:
                    print("ERROR")
                losses.update(loss.item())
                
                  
            scaler.scale(loss).backward()
            
            # Gradient clipping 
            if train_config.clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_value_(model.parameters(), train_config.clip_grad) 
            
            # Update model parameters (weights)
            scaler.step(optimizer)
            scaler.update()

            # Zero gradients for next step
            optimizer.zero_grad()
            
            # Scheduler
            if train_config.scheduler == "polynomial" or train_config.scheduler == "cosine" or train_config.scheduler ==  "constant":
                scheduler.step()
   
        if train_config.verbose:
            monitor = {"loss": "{:.4f}".format(loss.item()),
                       "loss_avg": "{:.4f}".format(losses.avg),
                       "lr" : "{:.6f}".format(optimizer.param_groups[0]['lr'])}
            bar.set_postfix(ordered_dict=monitor)
        
        step += 1

    if train_config.verbose:
        bar.close()

    return losses.avg


def predict(train_config, model, dataloader,mode = False):
    
    model.eval()
    
    # wait before starting progress bar
    time.sleep(0.1)
    
    if train_config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader
        
    img_features_list = None

    #if vigor:
    if mode:
        ids_list = torch.empty([len(dataloader.dataset),4])
    else:
        ids_list = torch.empty([len(dataloader.dataset)])
  
    
    with torch.no_grad():
        offset = 0
        for img, ids in bar:
            bs = len(ids)
            if mode:
                ids_list[offset:offset + bs, :] = ids
            else:
                ids_list[offset:offset + bs] = ids
            with autocast():
                img = img.to(train_config.device)
                img_feature = model(img, mode=mode)
                if train_config.normalize_features:
                    img_feature = F.normalize(img_feature, dim=-1)
            
            if img_features_list is None:
                img_features_list = torch.empty([len(dataloader.dataset), img_feature.shape[-1]])
            img_features_list[offset:offset + bs, :] = img_feature.to(torch.float32)
            offset += bs
      
        # keep Features on GPU
        #img_features = torch.cat(img_features_list, dim=0) 
        #ids_list = torch.cat(ids_list, dim=0).to(train_config.device)
        
    if train_config.verbose:
        bar.close()
        
    return img_features_list, ids_list