from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import Informer, Autoformer, Transformer, DLinear, Linear, NLinear, PatchTST, SegRNN, CycleNet, \
    iTransformer, TimeXer, TQNet, TQNet_Original, TFAICM, TimeTK, TimeKAN, TQDLinear, TQPatchTST, TQiTransformer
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
       point_loss_type='mix',
        point_smooth_beta=0.5,
        point_mse_weight=0.0,
        mse_weight=0.7,
        diff_weight=0.05,
        freq_weight=0.02,
        adaptive_min=0.5,
        adaptive_max=1.5,
        freq_top_k=5,
        freq_loss_type='l1',
        freq_smooth_beta=0.5,
        ramp_epochs=8,
        aux_loss_ratio=0.2
    ):
        super(ADTFLoss, self).__init__()
        self.point_loss_type = point_loss_type
        self.point_smooth_beta = point_smooth_beta
        self.point_mse_weight = point_mse_weight
        self.mse_weight = mse_weight
        self.diff_weight = diff_weight
        self.freq_weight = freq_weight
        self.adaptive_min = adaptive_min
        self.adaptive_max = adaptive_max
        self.freq_top_k = freq_top_k
        self.freq_loss_type = freq_loss_type
        self.freq_smooth_beta = freq_smooth_beta
        self.ramp_epochs = ramp_epochs
        self.aux_loss_ratio = aux_loss_ratio
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()
        self.current_epoch = 0
        self.total_epochs = 1
    def set_epoch(self, epoch, total_epochs):
        self.current_epoch = epoch
        self.total_epochs = max(total_epochs, 1)
    def _point_loss(self, pred, true):
        if self.point_loss_type == 'smooth_l1':
            return F.smooth_l1_loss(
                pred,
                true,
                beta=self.point_smooth_beta
            )
        elif self.point_loss_type == 'mse':
            return self.mse(pred, true)
        elif self.point_loss_type == 'mae':
            return self.mae(pred, true)
        else:
            mse_loss = self.mse(pred, true)
            mae_loss = self.mae(pred, true)
            return self.mse_weight * mse_loss + \
                   (1.0 - self.mse_weight) * mae_loss
    def _mse_compensation_loss(self, pred, true):
        """
        Lightweight MSE compensation for SmoothL1.
        SmoothL1 provides robust point-wise supervision,
        while this small MSE term strengthens the penalty on large deviations.
        """
        if self.point_mse_weight <= 0:
            return pred.new_tensor(0.0)
        return F.mse_loss(pred, true)               
    def _ramp_weight(self):
        # 原来的 ramp 是按照 total_epochs=30 慢慢增加，
        # 但很多实验 patience=5，会导致结构损失还没生效就 early stop。
        # 这里改成前 8 个 epoch 内完成 ramp，使 diff/freq 约束更早参与训练。
        ramp_epochs = min(self.ramp_epochs, self.total_epochs)
        k = (self.current_epoch + 1) / ramp_epochs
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
        # 可选频域损失：
        # l1        : 对频谱分布偏差更敏感，Solar / Electricity / Traffic 更稳；
        # smooth_l1 : 对噪声更鲁棒，Weather / 部分 PEMS 更稳。
        if self.freq_loss_type == 'smooth_l1':
            return F.smooth_l1_loss(
                pred_prob,
                true_prob,
                beta=self.freq_smooth_beta
            )
        else:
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
        base_point_loss = self._point_loss(pred, true)
        mse_comp_loss = self._mse_compensation_loss(pred, true)
        point_loss = base_point_loss + self.point_mse_weight * mse_comp_loss
        ramp = self._ramp_weight()
        diff_loss = self._diff_loss(pred, true)
        freq_loss = self._freq_loss(pred, true)
        diff_scale = self._adaptive_diff_scale(true)
        freq_scale = self._adaptive_freq_scale(true)
        aux_loss = ramp * self.diff_weight * diff_scale * diff_loss + \
           ramp * self.freq_weight * freq_scale * freq_loss
        max_aux_loss = self.aux_loss_ratio * base_point_loss.detach()
        aux_loss = torch.minimum(
            aux_loss,
            max_aux_loss
        )
        loss = point_loss + aux_loss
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
            # -----------------------------------------------------
        # TQNet family
        # -----------------------------------------------------
            'TQNet': TQNet,
        # Original TQNet baseline for efficiency comparison
            'TQNet_Original': TQNet_Original,
        # Our improved model.
        # Keep "TQNet" in the runtime model name so that the
        # existing forward-dispatch logic passes batch_cycle.
            'TQNet_TFAICM': TFAICM,
            'TimeTK': TimeTK,
            'TimeKAN': TimeKAN,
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
            point_loss_type=getattr(self.args, "point_loss_type", "mix"),
            point_smooth_beta=getattr(self.args, "point_smooth_beta", 0.5),
            point_mse_weight=getattr(self.args, "point_mse_weight", 0.0),
            mse_weight=getattr(self.args, "mse_weight", 0.7),
            diff_weight=getattr(self.args, "diff_loss_weight", 0.05),
            freq_weight=getattr(self.args, "freq_loss_weight", 0.02),
            adaptive_min=getattr(self.args, "adaptive_loss_min", 0.5),
            adaptive_max=getattr(self.args, "adaptive_loss_max", 1.5),
            freq_top_k=getattr(self.args, "loss_freq_top_k", 5),
            freq_loss_type=getattr(self.args, "freq_loss_type", "l1"),
            freq_smooth_beta=getattr(self.args, "freq_smooth_beta", 0.5),
            ramp_epochs=getattr(self.args, "loss_ramp_epochs", 8),
            aux_loss_ratio=getattr(self.args, "aux_loss_ratio", 0.2)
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
                        if any(substr in self.args.model for substr in {'CycleNet', 'TQ', 'TimeTK'}):
                            outputs = self.model(batch_x, batch_cycle)
                        elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'CycleNet', 'TQ', 'TimeTK'}):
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
                        if any(substr in self.args.model for substr in {'CycleNet', 'TQ', 'TimeTK'}):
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
                    if any(substr in self.args.model for substr in {'CycleNet', 'TQ', 'TimeTK'}):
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

        # =========================================================
        # Optional theory-validation statistics.
        #
        # IMPORTANT:
        # - Disabled by default.
        # - Controlled only through environment variables.
        # - Normal/main experiments therefore preserve the original
        #   behavior and incur no statistics-export overhead.
        # =========================================================
        export_theory_stats = (
            os.environ.get('TF_AICM_EXPORT_STATS', '0').strip() == '1'
        )
        theory_stats = {}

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
                        if any(substr in self.args.model for substr in {'CycleNet', 'TQ', 'TimeTK'}):
                            outputs = self.model(batch_x, batch_cycle)
                        elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'CycleNet', 'TQ', 'TimeTK'}):
                        outputs = self.model(batch_x, batch_cycle)
                    elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                # =====================================================
                # Collect model-internal theory statistics.
                #
                # The model will expose `last_theory_stats` only when
                # the second-stage model instrumentation is enabled.
                # If the attribute does not exist, normal prediction
                # behavior is unchanged and nothing is collected.
                # =====================================================
                if export_theory_stats:
                    model_ref = (
                        self.model.module
                        if isinstance(self.model, nn.DataParallel)
                        else self.model
                    )

                    batch_stats = getattr(
                        model_ref,
                        'last_theory_stats',
                        None
                    )

                    if batch_stats is not None:
                        for key, value in batch_stats.items():
                            if torch.is_tensor(value):
                                value = value.detach().cpu().numpy()

                            value = np.asarray(value)

                            theory_stats.setdefault(
                                key,
                                []
                            ).append(value)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                # Keep the historical input aligned with the same feature slice
                # used by prediction/ground truth. For the paper experiments
                # (features='M'), this retains all variables.
                batch_x_export = batch_x[:, :, f_dim:]
                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()
                history = batch_x_export.detach().cpu().numpy()
                preds.append(pred)
                trues.append(true)
                inputx.append(history)
                # Preserve the project's original quick-look visualization.
                if i % 20 == 0:
                    input_vis = batch_x.detach().cpu().numpy()
                    gt = np.concatenate(
                        (input_vis[0, :, -1], true[0, :, -1]),
                        axis=0
                    )
                    pd = np.concatenate(
                        (input_vis[0, :, -1], pred[0, :, -1]),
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
        inputs = np.concatenate(inputx, axis=0)
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputs = inputs.reshape(-1, inputs.shape[-2], inputs.shape[-1])
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print()
        print('=' * 90)
        print('Test-array shapes')
        print('=' * 90)
        print('history :', inputs.shape)
        print('truth   :', trues.shape)
        print('pred    :', preds.shape)
        print('=' * 90)
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        # =========================================================
        # Optional qualitative-forecasting export.
        #
        # It is enabled only when the test command is prefixed by:
        #
        #     EXPORT_QUALITATIVE=1
        #
        # Normal experiments therefore keep their original behavior.
        # =========================================================
        if os.environ.get('EXPORT_QUALITATIVE', '0') == '1':
            data_path_name = os.path.splitext(
                os.path.basename(str(self.args.data_path))
            )[0].lower()
            pred_len = int(self.args.pred_len)
            qualitative_key_map = {
                ('electricity', 192): 'electricity_192',
                ('electricity', 336): 'electricity_336',
                ('ettm1', 192): 'ettm1_192',
                ('ettm1', 336): 'ettm1_336',
                ('pems08', 48): 'pems08_48',
                ('solar_al', 96): 'solar_96',
                ('solar_al', 192): 'solar_192',
                ('pems07', 48): 'pems07_48',
                ('pems04', 48): 'pems04_48',
            }
            qualitative_key = qualitative_key_map.get(
                (data_path_name, pred_len)
            )
            if qualitative_key is None:
                print()
                print('[Qualitative export skipped]')
                print('Current dataset/prediction-length pair is not one of the selected paper cases.')
                print('data_path =', self.args.data_path)
                print('pred_len  =', pred_len)
            else:
                def inverse_3d(array_3d):
                    array_3d = np.asarray(array_3d)
                    original_shape = array_3d.shape
                    if array_3d.ndim != 3:
                        raise ValueError(
                            f'inverse_3d expects [N,T,C], got {original_shape}'
                        )
                    flattened = array_3d.reshape(-1, original_shape[-1])
                    restored = test_data.inverse_transform(flattened)
                    restored = np.asarray(restored).reshape(original_shape)
                    return restored
                raw_scale_available = True
                try:
                    history_raw = inverse_3d(inputs)
                    truth_raw = inverse_3d(trues)
                    pred_raw = inverse_3d(preds)
                except Exception as exc:
                    # Keep the export usable even if a particular dataset's
                    # scaler does not support this generic inverse-transform
                    # path. The standardized arrays remain exact and aligned.
                    raw_scale_available = False
                    print()
                    print('[WARNING] inverse_transform failed during qualitative export.')
                    print('Reason:', repr(exc))
                    print('Scaled arrays will still be saved and copied into history/truth/pred.')
                    history_raw = inputs.copy()
                    truth_raw = trues.copy()
                    pred_raw = preds.copy()
                qualitative_dir = os.path.join(
                    '.',
                    'qualitative_forecasting',
                    'raw',
                    qualitative_key
                )
                os.makedirs(qualitative_dir, exist_ok=True)
                # Select which model owns the qualitative export.
                # Default keeps the existing TF-AICM behavior.
                qual_model_tag = os.environ.get(
                    "QUAL_MODEL_TAG",
                    "tfaicm"
                ).strip().lower()
                if qual_model_tag not in {
                    "tfaicm",
                    "tqnet"
                }:
                    raise ValueError(
                        f"Unsupported QUAL_MODEL_TAG: {qual_model_tag}"
                    )
                qualitative_file = os.path.join(
                    qualitative_dir,
                    f"{qual_model_tag}_test_arrays.npz"
                )
                np.savez_compressed(
                    qualitative_file,
                    # Arrays used by the final visualization. They are in the
                    # original dataset scale when raw_scale_available=True.
                    history=history_raw,
                    truth=truth_raw,
                    pred=pred_raw,
                    # Exact arrays seen/evaluated in model/dataset-standardized
                    # space, retained for verification and reproducibility.
                    history_scaled=inputs,
                    truth_scaled=trues,
                    pred_scaled=preds,
                    # Stable indices used by the later case-selection script.
                    sample_index=np.arange(preds.shape[0], dtype=np.int64),
                    channel_index=np.arange(preds.shape[-1], dtype=np.int64),
                    # Metadata.
                    seq_len=np.int64(self.args.seq_len),
                    pred_len=np.int64(self.args.pred_len),
                    n_samples=np.int64(preds.shape[0]),
                    n_channels=np.int64(preds.shape[-1]),
                    raw_scale_available=np.array(raw_scale_available),
                    dataset_key=np.array(qualitative_key),
                    data_path=np.array(str(self.args.data_path)),
                    model_name=np.array(str(self.args.model)),
                    setting=np.array(str(setting))
                )
                print()
                print('=' * 90)
                print('Qualitative forecasting arrays exported')
                print('=' * 90)
                print('dataset    :', qualitative_key)
                print('history    :', history_raw.shape)
                print('truth      :', truth_raw.shape)
                print('prediction :', pred_raw.shape)
                print('raw scale  :', raw_scale_available)
                print('saved to   :', qualitative_file)
                print('=' * 90)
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
        # =========================================================
        # Lookback analysis result export
        # Separate models for paper comparison
        # =========================================================
        def get_model_name(args):
            model_name = str(args.model)
            if model_name == 'TQNet_TFAICM':
                return 'TF-AICM(Ours)'
            elif model_name == 'TQNet_Original':
                return 'TQNet'
            else:
                return model_name
        save_model_name = get_model_name(self.args)
        save_dir = os.path.join(
            './lookback_analysis/results',
            save_model_name
        )
        os.makedirs(save_dir, exist_ok=True)
        dataset_name = get_clean_dataset_name(self.args)

        # =========================================================
        # Theory-validation result/statistics export.
        #
        # A run is treated as a theory-validation run only when
        # TF_AICM_UTIL_MODE is explicitly present in the environment.
        # Normal historical experiments do not set this variable and
        # therefore keep the original behavior.
        # =========================================================
        theory_util_mode_env = os.environ.get(
            'TF_AICM_UTIL_MODE',
            None
        )

        is_theory_validation_run = (
            theory_util_mode_env is not None
        )

        if is_theory_validation_run:
            theory_util_mode = (
                theory_util_mode_env
                .strip()
                .lower()
            )

            fixed_multiplier = float(
                os.environ.get(
                    'TF_AICM_FIXED_MULTIPLIER',
                    '1.0'
                )
            )

            theory_result_dir = os.path.join(
                '.',
                'theory_validation',
                'results'
            )
            os.makedirs(
                theory_result_dir,
                exist_ok=True
            )

            theory_result_file = os.path.join(
                theory_result_dir,
                'fixed_vs_adaptive.csv'
            )

            import csv

            theory_result_exists = os.path.exists(
                theory_result_file
            )

            with open(
                theory_result_file,
                'a',
                newline=''
            ) as f:
                writer = csv.writer(f)

                if not theory_result_exists:
                    writer.writerow(
                        [
                            'Model_ID',
                            'Model',
                            'Dataset',
                            'Seq_len',
                            'Pred_len',
                            'Seed',
                            'Mode',
                            'Fixed_multiplier',
                            'Max_utility_scale',
                            'MSE',
                            'MAE',
                            'RMSE'
                        ]
                    )

                writer.writerow(
                    [
                        self.args.model_id,
                        self.args.model,
                        dataset_name,
                        self.args.seq_len,
                        self.args.pred_len,
                        self.args.random_seed,
                        theory_util_mode,
                        fixed_multiplier,
                        getattr(
                            self.args,
                            'max_utility_scale',
                            np.nan
                        ),
                        mse,
                        mae,
                        rmse
                    ]
                )

            print(
                'Saved theory comparison result:',
                theory_result_file
            )

            # -----------------------------------------------------
            # Optional internal-state statistics export.
            #
            # This requires the model to expose `last_theory_stats`.
            # If that instrumentation has not yet been added, an
            # informative warning is printed instead of failing.
            # -----------------------------------------------------
            if export_theory_stats:
                if theory_stats:
                    stats_dir = os.environ.get(
                        'TF_AICM_STATS_DIR',
                        './theory_validation/stats'
                    )

                    os.makedirs(
                        stats_dir,
                        exist_ok=True
                    )

                    packed_stats = {}

                    for key, values in theory_stats.items():
                        if len(values) == 0:
                            continue

                        if key == 'utility_scale':
                            packed_stats[key] = np.asarray(
                                values[-1]
                            ).reshape(-1)
                        else:
                            try:
                                packed_stats[key] = np.concatenate(
                                    values,
                                    axis=0
                                )
                            except ValueError:
                                packed_stats[key] = np.asarray(
                                    values
                                )

                    packed_stats['model_id'] = np.array(
                        str(self.args.model_id)
                    )
                    packed_stats['model'] = np.array(
                        str(self.args.model)
                    )
                    packed_stats['dataset'] = np.array(
                        str(dataset_name)
                    )
                    packed_stats['seq_len'] = np.int64(
                        self.args.seq_len
                    )
                    packed_stats['pred_len'] = np.int64(
                        self.args.pred_len
                    )
                    packed_stats['seed'] = np.int64(
                        self.args.random_seed
                    )
                    packed_stats['mode'] = np.array(
                        theory_util_mode
                    )
                    packed_stats['fixed_multiplier'] = np.float64(
                        fixed_multiplier
                    )
                    packed_stats['mse'] = np.float64(
                        mse
                    )
                    packed_stats['mae'] = np.float64(
                        mae
                    )

                    if theory_util_mode == 'fixed':
                        multiplier_tag = (
                            f'_m{fixed_multiplier:.6f}'
                            .replace('.', 'p')
                        )
                    else:
                        multiplier_tag = ''

                    stats_file = os.path.join(
                        stats_dir,
                        (
                            f'{dataset_name}'
                            f'_sl{self.args.seq_len}'
                            f'_pl{self.args.pred_len}'
                            f'_seed{self.args.random_seed}'
                            f'_{theory_util_mode}'
                            f'{multiplier_tag}.npz'
                        )
                    )

                    np.savez_compressed(
                        stats_file,
                        **packed_stats
                    )

                    print(
                        'Saved theory statistics:',
                        stats_file
                    )

                else:
                    print(
                        '[TF-AICM Theory Validation] '
                        'TF_AICM_EXPORT_STATS=1, but no '
                        '`last_theory_stats` were provided by '
                        'the model. Add the second-stage model '
                        'statistics instrumentation before running '
                        'compatibility analysis.'
                    )

            # -----------------------------------------------------
            # Do not append theory-validation runs to the historical
            # lookback-analysis CSV. This prevents contamination of
            # previously collected lookback results.
            # -----------------------------------------------------
            print(
                '[TF-AICM Theory Validation] '
                'Skipping lookback-analysis CSV export.'
            )

            return

        save_file = os.path.join(
            save_dir,
            f'{dataset_name}_lookback.csv'
        )
        import csv
        file_exist = os.path.exists(save_file)
        with open(save_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exist:
                writer.writerow(
                    [
                        'Model',
                        'Dataset',
                        'Seq_len',
                        'Pred_len',
                        'MSE',
                        'MAE'
                    ]
                )
            writer.writerow(
                [
                    save_model_name,
                    dataset_name,
                    self.args.seq_len,
                    self.args.pred_len,
                    mse,
                    mae
                ]
            )
        print('Saved lookback result:', save_file)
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
                        if any(substr in self.args.model for substr in {'CycleNet', 'TQ', 'TimeTK'}):
                            outputs = self.model(batch_x, batch_cycle)
                        elif any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'CycleNet', 'TQ', 'TimeTK'}):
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
