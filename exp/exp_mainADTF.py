from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import Informer, Autoformer, Transformer, DLinear, Linear, NLinear, PatchTST, SegRNN, CycleNet, \
    iTransformer, TimeXer, TQNet, TQDLinear, TQPatchTST, TQiTransformer
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim import lr_scheduler

import os
import time
import math

import warnings
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings('ignore')


class ADTFLoss(nn.Module):
    def __init__(
        self,
        mse_weight=0.7,
        diff_weight=0.05,
        freq_weight=0.02,
        adaptive_min=0.5,
        adaptive_max=1.5,
        freq_top_k=5
    ):
        super(ADTFLoss, self).__init__()

        self.mse_weight = mse_weight
        self.diff_weight = diff_weight
        self.freq_weight = freq_weight
        self.adaptive_min = adaptive_min
        self.adaptive_max = adaptive_max
        self.freq_top_k = freq_top_k

        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()

        self.current_epoch = 0
        self.total_epochs = 1

    def set_epoch(self, epoch, total_epochs):
        self.current_epoch = epoch
        self.total_epochs = max(total_epochs, 1)

    def _ramp_weight(self):
        k = self.current_epoch / self.total_epochs
        k = max(0.0, min(1.0, k))
        return 0.5 * (1.0 - math.cos(math.pi * k))

    def _diff_loss(self, pred, true):
        if pred.size(1) <= 1:
            return pred.new_tensor(0.0)

        pred_diff = pred[:, 1:, :] - pred[:, :-1, :]
        true_diff = true[:, 1:, :] - true[:, :-1, :]

        return F.l1_loss(pred_diff, true_diff)

    def _freq_loss(self, pred, true):
        pred_fft = torch.fft.rfft(pred.float(), dim=1, norm="ortho")
        true_fft = torch.fft.rfft(true.float(), dim=1, norm="ortho")

        pred_amp = torch.abs(pred_fft)
        true_amp = torch.abs(true_fft)

        if pred_amp.size(1) > 1:
            pred_amp = pred_amp[:, 1:, :]
            true_amp = true_amp[:, 1:, :]

        pred_energy = pred_amp.pow(2)
        true_energy = true_amp.pow(2)

        pred_prob = pred_energy / (pred_energy.sum(dim=1, keepdim=True) + 1e-8)
        true_prob = true_energy / (true_energy.sum(dim=1, keepdim=True) + 1e-8)

        return F.l1_loss(pred_prob, true_prob)

    def _adaptive_diff_scale(self, true):
        if true.size(1) <= 1:
            return true.new_tensor(1.0)

        true_diff = true[:, 1:, :] - true[:, :-1, :]

        diff_strength = true_diff.abs().mean()
        value_strength = true.abs().mean() + 1e-6

        ratio = diff_strength / value_strength

        scale = 1.0 + torch.tanh(ratio)

        scale = torch.clamp(
            scale,
            min=self.adaptive_min,
            max=self.adaptive_max
        )

        return scale.detach()

    def _adaptive_freq_scale(self, true):
        true_fft = torch.fft.rfft(true.float(), dim=1, norm="ortho")
        true_amp = torch.abs(true_fft)

        if true_amp.size(1) > 1:
            true_amp = true_amp[:, 1:, :]

        if true_amp.size(1) == 0:
            return true.new_tensor(1.0)

        true_energy = true_amp.pow(2)

        total_energy = true_energy.sum(dim=1, keepdim=True) + 1e-8

        k = min(self.freq_top_k, true_energy.size(1))

        topk_energy = torch.topk(
            true_energy,
            k=k,
            dim=1
        ).values.sum(dim=1, keepdim=True)

        concentration = topk_energy / total_energy

        concentration = concentration.mean()

        scale = self.adaptive_min + \
                (self.adaptive_max - self.adaptive_min) * concentration

        scale = torch.clamp(
            scale,
            min=self.adaptive_min,
            max=self.adaptive_max
        )

        return scale.detach()

    def forward(self, pred, true):
        pred = pred.float()
        true = true.float()

        mse_loss = self.mse(pred, true)
        mae_loss = self.mae(pred, true)

        point_loss = self.mse_weight * mse_loss + \
                     (1.0 - self.mse_weight) * mae_loss

        ramp = self._ramp_weight()

        diff_loss = self._diff_loss(pred, true)
        freq_loss = self._freq_loss(pred, true)

        diff_scale = self._adaptive_diff_scale(true)
        freq_scale = self._adaptive_freq_scale(true)

        loss = point_loss + \
               ramp * self.diff_weight * diff_scale * diff_loss + \
               ramp * self.freq_weight * freq_scale * freq_loss

        return loss


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        model_dict = {
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Informer': Informer,
            'DLinear': DLinear,
            'NLinear': NLinear,
            'Linear': Linear,
            'PatchTST': PatchTST,
            'SegRNN': SegRNN,
            'CycleNet': CycleNet,
            'iTransformer': iTransformer,
            'TimeXer': TimeXer,
            'TQNet': TQNet,
            'TQDLinear': TQDLinear,
            'TQPatchTST': TQPatchTST,
            'TQiTransformer': TQiTransformer
        }

        model = model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(
            self.model.parameters(),
            lr=self.args.learning_rate
        )
        return model_optim

    def _select_criterion(self):
        criterion = ADTFLoss(
            mse_weight=getattr(self.args, "mse_weight", 0.7),
            diff_weight=getattr(self.args, "diff_loss_weight", 0.05),
            freq_weight=getattr(self.args, "freq_loss_weight", 0.02),
            adaptive_min=getattr(self.args, "adaptive_loss_min", 0.5),
            adaptive_max=getattr(self.args, "adaptive_loss_max", 1.5),
            freq_top_k=getattr(self.args, "loss_freq_top_k", 5)
        )
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                batch_cycle = batch_cycle.int().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp],
                    dim=1
                ).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'CycleNet', 'TQ'}):
                            outputs = self.model(batch_x, batch_cycle)
                        elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'CycleNet', 'TQ'}):
                        outputs = self.model(batch_x, batch_cycle)
                    elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0

                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)

        total_loss = np.average(total_loss)
        self.model.train()

        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(
            patience=self.args.patience,
            verbose=True
        )

        model_optim = self._select_optimizer()

        criterion = self._select_criterion()

        vali_criterion = nn.MSELoss()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        scheduler = lr_scheduler.OneCycleLR(
            optimizer=model_optim,
            steps_per_epoch=train_steps,
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=self.args.learning_rate
        )

        for epoch in range(self.args.train_epochs):
            if hasattr(criterion, "set_epoch"):
                criterion.set_epoch(epoch, self.args.train_epochs)

            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                batch_cycle = batch_cycle.int().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp],
                    dim=1
                ).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'CycleNet', 'TQ'}):
                            outputs = self.model(batch_x, batch_cycle)
                        elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0

                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())

                else:
                    if any(substr in self.args.model for substr in {'CycleNet', 'TQ'}):
                        outputs = self.model(batch_x, batch_cycle)
                    elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)

                    f_dim = -1 if self.args.features == 'MS' else 0

                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(
                        i + 1,
                        epoch + 1,
                        loss.item()
                    ))

                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)

                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(
                        speed,
                        left_time
                    ))

                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                if self.args.lradj == 'TST':
                    adjust_learning_rate(
                        model_optim,
                        scheduler,
                        epoch + 1,
                        self.args,
                        printout=False
                    )
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(
                epoch + 1,
                time.time() - epoch_time
            ))

            train_loss = np.average(train_loss)

            vali_loss = self.vali(
                vali_data,
                vali_loader,
                vali_criterion
            )

            test_loss = self.vali(
                test_data,
                test_loader,
                vali_criterion
            )

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1,
                train_steps,
                train_loss,
                vali_loss,
                test_loss
            ))

            early_stopping(
                vali_loss,
                self.model,
                path
            )

            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':
                adjust_learning_rate(
                    model_optim,
                    scheduler,
                    epoch + 1,
                    self.args
                )
            else:
                print('Updating learning rate to {}'.format(
                    scheduler.get_last_lr()[0]
                ))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        if test:
            print('loading model')
            self.model.load_state_dict(
                torch.load(
                    os.path.join('./checkpoints/' + setting, 'checkpoint.pth')
                )
            )

        preds = []
        trues = []
        inputx = []

        folder_path = './test_results/' + setting + '/'

        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                batch_cycle = batch_cycle.int().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp],
                    dim=1
                ).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'CycleNet', 'TQ'}):
                            outputs = self.model(batch_x, batch_cycle)
                        elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'CycleNet', 'TQ'}):
                        outputs = self.model(batch_x, batch_cycle)
                    elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0

                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)

                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()

                    gt = np.concatenate(
                        (input[0, :, -1], true[0, :, -1]),
                        axis=0
                    )

                    pd = np.concatenate(
                        (input[0, :, -1], pred[0, :, -1]),
                        axis=0
                    )

                    visual(
                        gt,
                        pd,
                        os.path.join(folder_path, str(i) + '.pdf')
                    )

        if self.args.test_flop:
            test_params_flop(
                self.model,
                (batch_x.shape[1], batch_x.shape[2])
            )
            exit()

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        folder_path = './results/' + setting + '/'

        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)

        print('mse:{}, mae:{}'.format(mse, mae))

        def get_clean_dataset_name(args):
            data_path = getattr(args, 'data_path', '')
            data_name = getattr(args, 'data', '')

            base = os.path.basename(data_path)
            base = os.path.splitext(base)[0]

            name_map = {
                'ETTh1': 'ETTh1',
                'ETTh2': 'ETTh2',
                'ETTm1': 'ETTm1',
                'ETTm2': 'ETTm2',
                'weather': 'Weather',
                'electricity': 'Electricity',
                'traffic': 'Traffic',
                'solar_AL': 'Solar',
                'PEMS03': 'PEMS03',
                'PEMS04': 'PEMS04',
                'PEMS07': 'PEMS07',
                'PEMS08': 'PEMS08',
            }

            if base in name_map:
                return name_map[base]

            if data_name in name_map:
                return name_map[data_name]

            return data_name if data_name else base

        result_file = "result.txt"

        if not os.path.exists(result_file) or os.path.getsize(result_file) == 0:
            with open(result_file, "w") as f:
                f.write(f"{'Dataset':<12} {'Pred_len':<8} {'MSE':<12} {'MAE':<12}\n")
                f.write(f"{'------------':<12} {'--------':<8} {'------------':<12} {'------------':<12}\n")

        dataset_name = get_clean_dataset_name(self.args)
        pred_len = self.args.pred_len

        with open(result_file, "a") as f:
            f.write(f"{dataset_name:<12} {pred_len:<8} {mse:<12.6f} {mae:<12.6f}\n")

        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(
                torch.load(best_model_path)
            )

        preds = []

        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                batch_cycle = batch_cycle.int().to(self.device)

                dec_inp = torch.zeros(
                    [
                        batch_y.shape[0],
                        self.args.pred_len,
                        batch_y.shape[2]
                    ]
                ).float().to(batch_y.device)

                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp],
                    dim=1
                ).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'CycleNet', 'TQ'}):
                            outputs = self.model(batch_x, batch_cycle)
                        elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'CycleNet', 'TQ'}):
                        outputs = self.model(batch_x, batch_cycle)
                    elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                pred = outputs.detach().cpu().numpy()
                preds.append(pred)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        folder_path = './results/' + setting + '/'

        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return