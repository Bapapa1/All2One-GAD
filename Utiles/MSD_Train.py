import torch
import torch.optim as optim
from Utiles.unKnn import preprocess_data, up_data
import copy
from Models.MSD.MSDGNN import MSDGNN


def Train_MSD_single(args, Teachers, Dataset):
    device = args.device

    g = Dataset.dataset
    num_feature = g.ndata['feature'].shape[1]
    MSD = MSDGNN(args, Teachers, Dataset, num_feature)
    MSD = MSD.to(device)

    if args.student_name == 'UA2':
        gg, newg = preprocess_data(g)
        gg = gg.to(device)
        newg = newg.to(device)
    else:
        gg, newg = None, None

    optimizer = optim.AdamW(MSD.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_metric = 0.0 if args.metric == 'AUROC' else float('inf')
    best_model = None
    patience_counter = 0

    for epoch in range(args.epochs):
        torch.cuda.empty_cache()
        MSD.train()

        g = Dataset.dataset.to(device)
        train_T_guaid, log_T_guaid, T_pred_logist, S_pred_logist, T_pred_score, S_pred_score, _ = MSD(g, gg=gg, newg=newg)

        loss = MSD.get_loss(T_pred_logist, S_pred_logist, T_pred_score, S_pred_score)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            for param in MSD.score_weight.values():
                param.clamp_(0, 1)

        MSD.eval()
        with torch.no_grad():
            _, _, _, _, _, S_pred_score, student_map = MSD(g, gg=gg, newg=newg)
            val_metric = MSD.evalution(S_pred_score, 'val')
            test_metric = MSD.evalution(S_pred_score, 'test')

            val_aurocs = {task: metrics['AUROC'] for task, metrics in val_metric.items()}
            val_loss = {task: metrics['loss'] for task, metrics in val_metric.items()}
            test_aurocs = {task: metrics['AUROC'] for task, metrics in test_metric.items()}

            avg_val_auroc = sum(val_aurocs.values()) / len(val_aurocs)
            avg_test_auroc = sum(test_aurocs.values()) / len(test_aurocs)
            avg_val_loss = sum(val_loss.values()) / len(val_loss)

            print(f'Epoch {epoch}, Train Loss: {loss.item():.4f}')
            for task in val_aurocs.keys():
                print(f'  {task} - Val Loss: {val_loss[task]:.4f}, Val AUROC: {val_aurocs[task]:.4f},  Test AUROC: {test_aurocs[task]:.4f}')
            print(f'  Average - Val Loss :{avg_val_loss:.4f} Val AUROC: {avg_val_auroc:.4f}, Test AUROC: {avg_test_auroc:.4f}')
            print('-----------------------------------------------------------------------------------------')
            current_val_metric = avg_val_auroc if args.metric == 'AUROC' else avg_val_loss
            is_better = (current_val_metric > best_val_metric) if args.metric == 'AUROC' else (current_val_metric < best_val_metric)

            if is_better:
                best_val_metric = current_val_metric
                best_val_aur = avg_val_auroc
                best_test_full = test_aurocs
                best_val_full = val_aurocs
                best_epoch = epoch
                best_val_loss = avg_val_loss
                best_model = copy.deepcopy(MSD)
                patience_counter = 0
                if args.student_name == 'UA2':
                    gg, newg = up_data(g, emb=student_map)
                    gg = gg.to(device)
                    newg = newg.to(device)
                    MSD.gg = gg
                    MSD.newg = newg
            else:
                patience_counter += 1

        if hasattr(args, 'patience') and patience_counter >= args.patience:
            print(f'Early stopping at epoch {epoch+1}')
            break

    if best_model is not None:
        print(f'best epoch : {best_epoch}, best val AUROC:{best_val_aur:.4f} best val loss :{best_val_loss:.4f}')
        for task in best_val_full.keys():
            print(
                f'  {task} - Val Loss: {best_val_loss:.4f}, Val AUROC: {best_val_full[task]:.4f},  Test AUROC: {best_test_full[task]:.4f}')

    return best_model


def Test_MSD(args, MSD, Dataset, vis=False):
    g = Dataset.dataset.to(args.device)
    MSD.eval()
    if args.student_name == 'UA2':
        gg, newg = MSD.gg, MSD.newg
    else:
        gg, newg = None, None
    with torch.no_grad():
        _, _, T_pred_logist, S_pred_logist, T_pred_score, S_pred_score, test_student_hidden = MSD(g, gg=gg, newg=newg)
        test_metric = MSD.evalution(S_pred_score, 'test')

    test_aurocs = {task: metrics['AUROC'] for task, metrics in test_metric.items()}
    if vis:
        return test_aurocs, test_student_hidden, S_pred_logist, S_pred_score
    else:
        return test_aurocs
