import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.optim import Adam
import numpy as np
from modules import * #导入预训练所需的层和模块
from utils.train_utils import EarlyStopping, act_fn#导入早停机制和激活函数
from utils.logger import create_logger #创建日志
from data import load_data, input_dim_dict, ExtractNodeLoader, get_eigen_tokens
import os 
from tqdm import tqdm


class Pretrain:
    def __init__(self, configs):
        super(Pretrain, self).__init__()
        self.configs = configs
        self.logger = create_logger(self.configs.log_dir + self.configs.log_name)
        if self.configs.use_gpu and torch.cuda.is_available():
            torch.cuda.set_device(self.configs.gpu)
            self.device = torch.device(f'cuda:{self.configs.gpu}')
        else:
            self.device = torch.device('cpu')
        self.build_model()
        self.build_decoder()

    def load_data(self, task_level, data_name):
        if task_level == 'node':
            dataset = load_data(root=self.configs.root_path, data_name=data_name)
            data = dataset[0]
            data.tokens = get_eigen_tokens(data, self.configs.embed_dim, self.device)
            dataloader = ExtractNodeLoader(data, batch_size=self.configs.batch_size,
                                           num_neighbors=self.configs.num_neighbors,
                                           capacity=self.configs.capacity)
           
        else:
            raise NotImplementedError
        return data, dataloader

    def build_model(self):
        model = GeoGFM(configs=self.configs, n_layers=self.configs.n_layers, in_dim=self.configs.embed_dim,
                      hidden_dim=self.configs.hidden_dim, embed_dim=self.configs.embed_dim,
                      bias=self.configs.bias,
                      dropout=self.configs.dropout,
                       activation=act_fn(self.configs.activation)).to(self.device)
        self.model = model
    def build_decoder(self):
        # decoder = nn.Linear(self.configs.hidden_dim, self.configs.input_dim)
        decoder = nn.Sequential(nn.Linear(3 * self.configs.embed_dim, self.configs.hidden_dim),
                                  nn.ReLU(),
                                  nn.Linear(self.configs.hidden_dim, self.configs.embed_dim)).to(self.device)
        self.decoder = decoder
    # 训练模型
    def _train(self, load=False, data_name=None):
        if load:
            load_path = os.path.join(self.configs.checkpoints, self.configs.pretrained_model_path) + f".pt"
            self.logger.info(f"---------------Loading pretrained models from {load_path}-------------")
            pretrained_dict = torch.load(load_path)
            model_dict = self.model.state_dict()
            model_dict.update(pretrained_dict)
            self.model.load_state_dict(model_dict)

        path = os.path.join(self.configs.checkpoints, self.configs.pretrained_model_path)
        data, dataloader = self.load_data(self.configs.pretrain_level, data_name)

        #parameters函数的作用是告诉需要优化器优化的model的参数都有什么
        optimizer = Adam(self.model.parameters(), lr=self.configs.lr, weight_decay=self.configs.weight_decay)
        for epoch in range(self.configs.pretrain_epochs):
            epoch_loss = []
            for data in tqdm(dataloader):
                optimizer.zero_grad()
                data = data.to(self.device)
                output = self.model(data)
                loss, E = self.model.loss(output)
                # loss, E = self.model.loss(self.configs,output)
                #解码重构
                x_hat = self.decoder(E)
                loss_recon = F.mse_loss(x_hat, data.tokens(data.n_id))
                loss = loss+self.configs.weight_rec*loss_recon
                # print(loss.item())
                if torch.isnan(loss).item():
                    continue
                loss.backward()
                optimizer.step()
                epoch_loss.append(loss.item())            
                train_loss = np.mean(epoch_loss)
            self.logger.info(f"Epoch {epoch}: train_loss={train_loss}")
            self.logger.info(f"---------------Saving pretrained models to {path}_{epoch}.pt-------------")
            torch.save(self.model.state_dict(), path + f"_{epoch}.pt")  # save epoch every
            self.logger.info(f"---------------Saving pretrained models to {path}_{epoch}.pt-------------")
            torch.save(self.model.state_dict(), path + f".pt")  # save for next training
#下面的pretrain函数的作用是什么
#
    def pretrain(self, first_load=False, start_data=None):  #预训练模型，判断是否是首次load，false表示不加载预训练好的模型，而是进行从头开始训练
        if not isinstance(self.configs.pretrain_dataset, list):
            self.configs.pretrain_dataset = [self.configs.pretrain_dataset]
        for e in range(self.configs.pretrain_iters):
            for i, data_name in enumerate(self.configs.pretrain_dataset):#跳过部分数据集（如果 start_data 不为 None）：仅在第一轮 e == 0 时生效。只从 start_data 对应的数据集开始预训练，前面的数据集跳过。
                if start_data is not None and e == 0:
                    if data_name != start_data:
                        continue
                load = True
                self.logger.info(f"----------Pretraining on {data_name}--------------")
                if i == 0 and e == 0:#为什么首个数据集要重新加载数据？
                    load = first_load
                self._train(load, data_name)
                torch.cuda.empty_cache()