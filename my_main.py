import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from sklearn import metrics
from datetime import datetime
from tensorboardX import SummaryWriter

import utils as utils
from data_loader import DATA_ENHANCED
from new_model import DKVMNTransformer


def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def train_enhanced(epoch_num, model, params, optimizer,
                   q_data, qa_data, time_data, diff_data, disc_data):
    N = int(np.floor(len(q_data) / params.batch_size))
    pred_list = []
    target_list = []
    epoch_loss = 0
    model.train()

    for idx in range(N):
        # Get batch data
        q_batch = q_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]
        qa_batch = qa_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]
        time_batch = time_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]
        diff_batch = diff_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]
        disc_batch = disc_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]

        target = (qa_batch - 1) // params.n_question
        target = target.astype(np.float32)

        # Convert to tensors
        input_q = utils.varible(torch.LongTensor(q_batch), params.gpu)
        input_qa = utils.varible(torch.LongTensor(qa_batch), params.gpu)
        input_target = utils.varible(torch.FloatTensor(target), params.gpu)

        # Prepare target for model
        target_to_1d = torch.chunk(input_target, params.batch_size, 0)
        target_1d = torch.cat([target_to_1d[i] for i in range(params.batch_size)], 1)
        target_1d = target_1d.permute(1, 0)

        # Get time and IRT features
        input_time = utils.varible(torch.FloatTensor(time_batch), params.gpu)
        input_diff = utils.varible(torch.FloatTensor(diff_batch), params.gpu)
        input_disc = utils.varible(torch.FloatTensor(disc_batch), params.gpu)

        # Forward pass
        model.zero_grad()
        loss, filtered_pred, filtered_target = model.forward(
            input_q, input_qa, target_1d,
            time_data=input_time if params.use_time_intervals else None,
            diff_data=input_diff if params.use_irt_features else None,
            disc_data=input_disc if params.use_irt_features else None
        )

        # Backward pass
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), params.maxgradnorm)
        optimizer.step()
        epoch_loss += utils.to_scalar(loss)

        # Collect predictions and targets
        right_pred = filtered_pred.cpu().detach().numpy()
        right_target = filtered_target.cpu().detach().numpy()
        pred_list.append(right_pred)
        target_list.append(right_target)

    all_pred = np.concatenate(pred_list, axis=0)
    all_target = np.concatenate(target_list, axis=0)

    auc = metrics.roc_auc_score(all_target, all_pred)
    all_pred_binary = (all_pred >= 0.5).astype(float)
    accuracy = metrics.accuracy_score(all_target, all_pred_binary)

    return epoch_loss / N, accuracy, auc


def test_enhanced(model, params, q_data, qa_data, time_data, diff_data, disc_data):
    N = int(np.floor(len(q_data) / params.batch_size))
    pred_list = []
    target_list = []
    epoch_loss = 0
    model.eval()

    with torch.no_grad():
        for idx in range(N):
            q_batch = q_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]
            qa_batch = qa_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]
            time_batch = time_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]
            diff_batch = diff_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]
            disc_batch = disc_data[idx * params.batch_size:(idx + 1) * params.batch_size, :]

            target = (qa_batch - 1) // params.n_question
            target = target.astype(np.float32)

            input_q = utils.varible(torch.LongTensor(q_batch), params.gpu)
            input_qa = utils.varible(torch.LongTensor(qa_batch), params.gpu)
            input_target = utils.varible(torch.FloatTensor(target), params.gpu)

            target_to_1d = torch.chunk(input_target, params.batch_size, 0)
            target_1d = torch.cat([target_to_1d[i] for i in range(params.batch_size)], 1)
            target_1d = target_1d.permute(1, 0)

            input_time = utils.varible(torch.FloatTensor(time_batch), params.gpu)
            input_diff = utils.varible(torch.FloatTensor(diff_batch), params.gpu)
            input_disc = utils.varible(torch.FloatTensor(disc_batch), params.gpu)

            loss, filtered_pred, filtered_target = model.forward(
                input_q, input_qa, target_1d,
                time_data=input_time if params.use_time_intervals else None,
                diff_data=input_diff if params.use_irt_features else None,
                disc_data=input_disc if params.use_irt_features else None
            )

            epoch_loss += utils.to_scalar(loss)
            right_pred = filtered_pred.cpu().detach().numpy()
            right_target = filtered_target.cpu().detach().numpy()
            pred_list.append(right_pred)
            target_list.append(right_target)

    all_pred = np.concatenate(pred_list, axis=0)
    all_target = np.concatenate(target_list, axis=0)

    auc = metrics.roc_auc_score(all_target, all_pred)
    all_pred_binary = (all_pred >= 0.5).astype(float)
    accuracy = metrics.accuracy_score(all_target, all_pred_binary)

    return epoch_loss / N, accuracy, auc


def main():
    parser = argparse.ArgumentParser()
    # Basic parameters
    parser.add_argument('--gpu', type=int, default=0, help='GPU to use')
    parser.add_argument('--max_iter', type=int, default=100, help='Number of iterations')
    parser.add_argument('--decay_epoch', type=int, default=20, help='Decay learning rate every X epochs')
    parser.add_argument('--test', type=bool, default=False, help='Enable testing')
    parser.add_argument('--train_test', type=bool, default=True, help='Enable train-test split')
    parser.add_argument('--show', type=bool, default=True, help='Print progress')

    # Training parameters
    parser.add_argument('--init_std', type=float, default=0.1, help='Weight initialization std')
    parser.add_argument('--init_lr', type=float, default=0.001, help='Initial learning rate')
    parser.add_argument('--lr_decay', type=float, default=0.75, help='Learning rate decay')
    parser.add_argument('--final_lr', type=float, default=1E-5, help='Minimum learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum rate')
    parser.add_argument('--maxgradnorm', type=float, default=50.0, help='Maximum gradient norm')

    # Model architecture parameters
    parser.add_argument('--final_fc_dim', type=int, default=50, help='Final FC layer dimension')
    parser.add_argument('--transformer_dim', type=int, default=128, help='Transformer hidden dimension')
    parser.add_argument('--nhead', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=1, help='Number of transformer layers')

    # Feature usage flags
    parser.add_argument('--use_irt_features', type=bool, default=False, help='Use IRT features')
    parser.add_argument('--use_time_intervals', type=bool, default=True, help='Use time interval features')

    dataset = 'assist2009_enhanced'
    if dataset == 'assist2009_enhanced':
        parser.add_argument('--q_embed_dim', type=int, default=64, help='Question embedding dimensions')
        parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
        parser.add_argument('--qa_embed_dim', type=int, default=128, help='QA embedding dimensions')
        parser.add_argument('--memory_size', type=int, default=20, help='Memory size')
        parser.add_argument('--n_question', type=int, default=124, help='Number of unique questions')
        parser.add_argument('--seqlen', type=int, default=200, help='Maximum sequence length')
        parser.add_argument('--data_dir', type=str, default='./data/assist2009_updated', help='Data directory')
        parser.add_argument('--data_name', type=str, default='assist2009_enhanced', help='Dataset name')
        parser.add_argument('--load', type=str, default='assist2009_enhanced', help='Model to load')
        parser.add_argument('--save', type=str, default='assist2009_enhanced', help='Model save path')
        parser.add_argument('--irt_params_path', type=str, default='irt_params.csv', help='IRT parameters path')
        parser.add_argument('--force_reprocess', type=bool, default=False, help='Force reprocess data')

    params = parser.parse_args()
    params.lr = params.init_lr
    params.memory_key_state_dim = params.transformer_dim
    params.memory_value_state_dim = params.qa_embed_dim

    for key, value in vars(params).items():
        print(f"  {key}: {value}")

    data_path = './data/assist2009_raw/skill_builder_data_corrected.csv'
    data_loader = DATA_ENHANCED(
        n_question=params.n_question,
        seqlen=params.seqlen,
        separate_char=',',
        irt_params_path=params.irt_params_path,
        data_cache_dir="./processed_data"
    )

    all_data = data_loader.get_processed_data_with_student_kfold(
        data_path,
        n_splits=5,
        force_reprocess=params.force_reprocess
    )

    if not all_data:
        print("Error loading data!")
        return

    fold_results = []
    for fold_idx, (train_data, test_data) in enumerate(all_data):
        print(f"\nStarting Fold {fold_idx + 1}/5")
        train_q, train_qa, train_time, train_diff, train_disc = train_data
        test_q, test_qa, test_time, test_diff, test_disc = test_data

        print(f"Training data shapes:")
        print(f"  Questions: {train_q.shape}, Q&A: {train_qa.shape}")
        print(f"  Time: {train_time.shape}, Difficulty: {train_diff.shape}, Discrimination: {train_disc.shape}")
        print(f"Test data shapes:")
        print(f"  Questions: {test_q.shape}, Q&A: {test_qa.shape}")

        # 计算实际数据量（非零部分）
        train_non_zero = np.sum(train_q > 0)
        test_non_zero = np.sum(test_q > 0)
        print(f"Non-zero interactions - Train: {train_non_zero}, Test: {test_non_zero}")

        model = DKVMNTransformer(
            n_question=params.n_question,
            batch_size=params.batch_size,
            q_embed_dim=params.q_embed_dim,
            qa_embed_dim=params.qa_embed_dim,
            memory_size=params.memory_size,
            memory_key_state_dim=params.memory_key_state_dim,
            memory_value_state_dim=params.memory_value_state_dim,
            final_fc_dim=params.final_fc_dim,
            transformer_dim=params.transformer_dim,
            n_head=params.nhead,
            num_layers=params.num_layers,
            use_irt_features=params.use_irt_features,
            use_time_intervals=params.use_time_intervals
        )

        model.init_embeddings()
        model.init_params()

        # Optimizer
        optimizer = Adam(
            params=model.parameters(),
            lr=params.lr,
            betas=(0.9, 0.98),
            eps=1e-9,
            weight_decay=0.01
        )

        # GPU setup
        if params.gpu >= 0:
            print(f'Using GPU: {params.gpu}')
            torch.cuda.set_device(params.gpu)
            model.cuda()

        # Logging setup
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_result_dir = os.path.join('results', f"Fold_{fold_idx}_{current_time}")
        ensure_dir(run_result_dir)
        writer = SummaryWriter(os.path.join(run_result_dir, 'logs'))

        # Training tracking
        best_valid_auc = 0
        patience_counter = 0
        patience = 10

        for epoch in range(params.max_iter):
            train_loss, train_acc, train_auc = train_enhanced(
                epoch, model, params, optimizer,
                train_q, train_qa, train_time, train_diff, train_disc
            )

            test_loss, test_acc, test_auc = test_enhanced(
                model, params,
                test_q, test_qa, test_time, test_diff, test_disc
            )

            # Log metrics
            writer.add_scalar('train/loss', train_loss, epoch)
            writer.add_scalar('train/accuracy', train_acc, epoch)
            writer.add_scalar('train/auc', train_auc, epoch)
            writer.add_scalar('test/loss', test_loss, epoch)
            writer.add_scalar('test/accuracy', test_acc, epoch)
            writer.add_scalar('test/auc', test_auc, epoch)

            if params.show and (epoch + 1) % 1 == 0:
                print(f"Epoch {epoch + 1}:")
                print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, AUC: {train_auc:.4f}")
                print(f"  Test  - Loss: {test_loss:.4f}, Acc: {test_acc:.4f}, AUC: {test_auc:.4f}")

            # Learning rate decay
            if (epoch + 1) % params.decay_epoch == 0 and params.lr > params.final_lr:
                params.lr *= params.lr_decay
                utils.adjust_learning_rate(optimizer, params.lr)
                print(f"Adjusted learning rate to {params.lr}")

            # Early stopping
            if test_auc > best_valid_auc:
                best_valid_auc = test_auc
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(run_result_dir, 'best_model.pt'))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        # Save fold results
        fold_results.append({
            'fold': fold_idx,
            'best_auc': best_valid_auc,
            'final_test_acc': test_acc,
            'final_test_loss': test_loss
        })
        writer.close()

    # Print cross-validation summary
    print("\nCross-Validation Results:")
    for res in fold_results:
        print(f"Fold {res['fold']}: Best AUC = {res['best_auc']:.4f}")
    if fold_results:
        avg_auc = np.mean([res['best_auc'] for res in fold_results])
        print(f"Average Best AUC across folds: {avg_auc:.4f}")


if __name__ == '__main__':
    main()
