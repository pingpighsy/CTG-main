"""Evaluate the supplied LSTT checkpoints using the project's long-term test."""
import argparse
import os
from pathlib import Path

import torch

import random
from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import  iTransformer, NLinear, PatchTST, LSTM, RNN, LSTT
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import metric
import utils.metrics as metrics
from torch.utils.tensorboard import SummaryWriter

import numpy as np
import pandas as pandas
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import seaborn as sns
import torch.nn.functional as F

class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        model_dict = {
            'NLinear': NLinear,
            'iTransformer': iTransformer,
            'PatchTST': PatchTST,
            'LSTM': LSTM,
            'RNN': RNN,
            'LSTT': LSTT,
        }
        model = model_dict[self.args.model].Model(self.args).float()

        return model
    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def test(self, setting, test=1):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join(self.args.checkpoints_root, self.args.checkpoints, setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputx = []
        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(test_loader):

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                outputs = self.model(batch_x)
                  
                f_dim = -1 if self.args.features == 'M' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                
                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()
                preds.append(pred)
                trues.append(true)
                inputx.append(batch_x)

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputx = torch.concat(inputx, axis=0)
        index_dict = test_data.index_d
        print("------------------long term prediction --------------------")
        old_csv = './dataset/{}_test_weight.csv'.format(self.args.seq_len + self.args.pred_len)
        longterm_preds = self.longterm_predict(test_data, inputx)
        result_path = self.metric_pred(old_csv, "weight_longterm", longterm_preds, trues, index_dict)
        # print("longterm",longterm_preds.shape)
        return


    def metric_pred(self, old_csv, tar_col, preds, trues, index_dict, strategy="mean"):# mean/max/min/first/last
        if not os.path.exists('./result'):
            os.makedirs('./result')

        f_dim = -1 if self.args.features == 'M' else 0
        real_PD = preds[:, -self.args.pred_len:, f_dim:]   
        real_GT = trues[:, -self.args.pred_len:, f_dim:] 

        assert strategy in ['mean', 'max', 'min', 'first', 'last']

        temp_d = dict()#record prediction results for each day, so then computing max/min/mean conveniently
        for i in range(real_PD.shape[0]):
            pred = real_PD[i]
            test_fi_index = index_dict[str(i)] + self.args.seq_len
            for j in range(self.args.pred_len):
                if str(test_fi_index + j) not in temp_d:
                    temp_d[str(test_fi_index + j)] = np.array([], dtype = np.float32)
                temp_d[str(test_fi_index + j)] = np.append(temp_d[str(test_fi_index + j)], pred[j][0])

        df = pandas.read_csv(old_csv)
        final_preds = np.zeros([df.shape[0]], dtype = np.float32) 

        for i in range(df.shape[0]):
            if str(i) in temp_d:
                pred_list = temp_d[str(i)]
                if strategy == 'mean':
                    final_pred =np.mean(pred_list)
                elif strategy == 'max':
                    final_pred = max(pred_list)
                elif strategy =='min':
                    final_pred = min(pred_list)
                elif strategy == 'first':
                    final_pred = pred_list[0]
                else:
                    final_pred = pred_list[-1]
                final_preds[i] = final_pred

        df[tar_col] = final_preds

        r_path =  "result/{}-{}".format(str(self.args.seq_len), str(self.args.pred_len))
        if self.args.features == "S":
            modal = "S"
        if self.args.image:
            modal = "img"
        if self.args.text and self.args.text_from_img:
            modal = "lmm"
            if self.args.fusion == "early":
                modal = "img_lmm_early"
        if self.args.text and not self.args.text_from_img:
            modal = "txt" 
            if self.args.fusion == "early":
                modal = "img_txt_early"
        os.makedirs(r_path, exist_ok=True)
        result_path = os.path.join(r_path, self.args.model + "_" + modal + "_"
                                     + strategy + '_food_' + str(self.args.breakfast) + str(self.args.lunch) + str(self.args.supper)+"_l_"+ str(self.args.Lambda) + '.csv')
        if modal == "S":
            result_path = os.path.join(r_path, self.args.model + "_" + modal + "_" + strategy + '.csv')   


        print("result_path", result_path)
        if 'date' in df.columns:
            df = df.drop(columns=['date', 'breakfast', 'lunch', 'supper', 'variation'])
        df.to_csv(result_path, index=0)

        real_mae, real_mse = metric(real_PD, real_GT) 
        print('rmse:{}, rmae:{}'.format(real_mse, real_mae))  
        print('rmse / rmae:  {:.3f} / {:.3f}'.format(real_mse, real_mae))  

        return result_path
         


    """
    Long term forecast
    Food information follows a cycle of seq_1en 
    eg setting 3-3
    first 3 days food are ground-truth, food of 4-6 / 7-10 /... days are same as 1-3 days
    """
    def longterm_predict(self, test_data, inputx):
        i=0
        k=0
        outputs = []
        sample_len = self.args.seq_len + self.args.pred_len
        df_test = pandas.read_csv(os.path.join(test_data.root_path,
                    str(self.args.seq_len + self.args.pred_len) +'_test_weight.csv'))
        while i<df_test.shape[0]:
            current_ID = df_test.iloc[i][0]
            temp_df = df_test[df_test['ID']==current_ID]
            input = inputx[k].unsqueeze(0) 
            history_GT_food = inputx[k, :, :-2].unsqueeze(0)
            user_dict = dict()
            for j in range(input.shape[1]):
                if str(j + 1) not in user_dict:
                    user_dict[str(j + 1)] = []
                user_dict[str(j + 1)].append(input[0, j:j+1, -1])
            with torch.no_grad():
                food = history_GT_food
                for item in range(temp_df.shape[0] + 1 - sample_len):
                    # print("input",input.shape)
                    torch.set_printoptions(profile="full")
                    np.set_printoptions(threshold=np.inf)
                    # print("input",input[0][0])
                    if 'Linear' in self.args.model or 'TST' in self.args.model or self.args.model == "LSTT":
                        output = self.model(input)
                    elif self.args.model == "iTransformer" or self.args.model == "LSTM" or self.args.model == "RNN":#itransformer
                        output = self.model(input, x_mark_enc=None)

                    f_dim = -1 if self.args.features == 'M' else 0
                    output = output[:, -self.args.pred_len:, f_dim:]
                    outputs.append(output.detach().cpu().numpy())
                    for j in range(output.shape[1]):
                        if str(input.shape[1] + item + 1 + j) not in user_dict:
                            user_dict[str(input.shape[1] + item + 1 + j)] = []
                        user_dict[str(input.shape[1] + item + 1 + j)].append(output[0, j:j+1, -1])
                    new_input = []
                    for j in range(item+2, item + 2 + input.shape[1]):
                        pred_value = sum(user_dict[str(j)])/len(user_dict[str(j)])
                        new_input.append(pred_value)
                    input = torch.stack(new_input, axis=0).unsqueeze(0)

                    if (self.args.features=='M' and self.args.image) or (self.args.features=='M' and self.args.text):
                        if k + item + 1 < inputx.shape[0]:
                            food = torch.cat((food[:, 1:, :], food[:, :1, :]), axis = 1)
                            input = torch.cat((food, input), axis=2)
                k += temp_df.shape[0] + 1 - sample_len
                i = i+temp_df.shape[0]

        outputs = np.concatenate(outputs, axis=0)

        return outputs

def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    # The older attention projections have different names but matching shapes.
    for old, new in (("meal_f1", "query"), ("weight_f", "key"), ("meal_f2", "value")):
        for attr in ("weight", "bias"):
            src = f"layers.m2w.{old}.{attr}"
            dst = f"layers.m2w.{new}.{attr}"
            if src in state and dst not in state:
                state[dst] = state.pop(src)
    model.load_state_dict(state, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["lmm", "text", "image"], default="lmm")
    parser.add_argument("--pred_len", nargs="+", type=int, choices=range(1, 8),
                        default=list(range(1, 8)))
    parser.add_argument("--weight_dir", type=Path, default=Path(__file__).resolve().parent / "weight")
    opts = parser.parse_args()
    weight_dir = opts.weight_dir.resolve()
    os.chdir(Path(__file__).resolve().parent)
    for horizon in opts.pred_len:
        setting = f"LSTT_fM_s1_p{horizon}_food_111_l_0.5_seed_2021"
        path = weight_dir / setting / "checkpoint.pth"
        print(f"Testing {path} with {opts.mode}", flush=True)
        if not path.is_file():
            raise FileNotFoundError(path)
        torch.manual_seed(2021)
        args = argparse.Namespace(
            model="LSTT", features="M", seq_len=1, pred_len=horizon,
            image=int(opts.mode == "image"), text=int(opts.mode != "image"),
            text_from_img=opts.mode == "lmm", fusion="NO", food_individual=False,
            breakfast=1, lunch=1, supper=1, Lambda=0.5, batch_size=32,
            root_path="./dataset/", image_root="./dataset/", feature_path="./features",
            data_path="data.csv", target="weight", train_only=False,
            use_gpu=torch.cuda.is_available(), gpu=0,
        )
        exp = Exp_Main(args)
        load_weights(exp.model, path)
        # Already loaded above. Skip the default checkpoint lookup in test().
        exp.test(setting, test=0)
        del exp


if __name__ == "__main__":
    main()
