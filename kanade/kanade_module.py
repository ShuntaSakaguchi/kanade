import itertools

import numpy as np
from scipy.sparse import issparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Distribution,Poisson, Gamma
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from anndata import AnnData

from .functions import *
from . import kanade_config

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dropout_rate = 0.1

class NegativeBinomial(Distribution):

    def __init__(self, mu, theta):

        super().__init__()
        self._eps = 1e-8
        self.theta = theta
        self.mu = mu
        self.gamma_dist = Gamma(theta, theta/(mu+self._eps))



    def sample(self, sample_shape=torch.Size()):

        lambda_ = self.gamma_dist.sample(sample_shape)
        return Poisson(lambda_).sample()

    def log_prob(self, value):

        return nb_log_prob(value, mu=self.mu, theta=self.theta, eps = self._eps)

    @property
    def mean(self):
        return self.mu

    @property
    def variance(self):
        return self.mean + (self.mean**2) / self.theta


class ZINB(NegativeBinomial):

        def __init__(self, mu, theta, pi):
            super().__init__(mu = mu, theta = theta)
            self.pi = pi

        def sample(self, sample_shape=torch.Size()):
            sample_nb = super().sample(sample_shape=sample_shape)
            is_zero = torch.rand_like(sample_nb) <= self.pi
            sample = torch.where(is_zero, torch.zeros_like(sample_nb), sample_nb)

            return sample


        def log_prob(self, value):
            return zinb_log_prob(value, mu = self.mu, theta = self.theta, pi = self.pi, eps = self._eps)


        @property
        def mean(self):
            return (1-self.pi) * self.mu

        @property
        def variance(self):
            raise NotImplementedError



class Encoder(nn.Module):

    def __init__(self, input_dim, latent_dim, filter_sizes):
        super(Encoder, self).__init__()
        layers = []
        prev_dim = input_dim

        for size in filter_sizes:
            layers.append(nn.Linear(prev_dim, size))
            layers.append(nn.BatchNorm1d(size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = size

        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_log_var = nn.Linear(prev_dim, latent_dim)
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = self.model(x)
        mu = self.fc_mu(x)
        log_var = self.fc_log_var(x)
        return mu, log_var


def reparameterize(mu, log_var):
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + eps * std


class Decoder(nn.Module):

    def __init__(self, latent_dim, output_dim, filter_sizes):
        super(Decoder, self).__init__()
        layers = []
        prev_dim = latent_dim

        for size in list(reversed(filter_sizes)):
            layers.append(nn.Linear(prev_dim, size))
            layers.append(nn.BatchNorm1d(size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = size

        layers.append(nn.Linear(prev_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)


class Decoder_ZINB(Decoder):

    def __init__(self, latent_dim, output_dim, filter_sizes, scale_max=1e6, scale_min=0):
        self.latent_dim = latent_dim
        super(Decoder_ZINB, self).__init__(latent_dim-1, output_dim, filter_sizes)
        # self.scale_decoder = nn.Linear(latent_dim, 1)
        self.theta_decoder = nn.Linear(latent_dim-1, 1)
        self._eps = 1e-8
        self.scale_logmax = np.log(scale_max)
        self.scale_logmin = np.log(scale_min)

    def forward(self, z):

        z_scale, z_main = z.split([1, self.latent_dim-1],dim=1)

        nn_output = self.model(z_main)
        batchsize = nn_output.shape[0]

        #出力をスケールファクター、NBの平均、NBの逆分散パラメータ、zero_inflated_probに分割
        _mu, _pi = nn_output.chunk(2, dim=1)
        mu = F.softmax(_mu, dim =1)

        pi = torch.sigmoid(_pi) #確率なので、0-1に制限

        z_scale_clamp = torch.clamp(z_scale, min=self.scale_logmin, max=self.scale_logmax)
        scale = z_scale_clamp.exp()

        _theta = self.theta_decoder(z_main)
        theta_pos = F.softplus(_theta) + self._eps #正の値に制限
        theta = torch.broadcast_to(theta_pos.view(batchsize, 1), (batchsize, mu.shape[1]))

        return mu, theta, pi, scale


class Predictor(nn.Module):

    def __init__(self, latent_dim, output_dim, predictor_type = 'classifier', legacy=False):

        super(Predictor, self).__init__()
        self.fc = nn.Linear(latent_dim, output_dim)

        self.legacy = legacy

        if predictor_type.upper() == 'REGRESSOR' or predictor_type.upper() == 'R':
            self.classifier = False

        elif predictor_type.upper() == 'CLASSIFIER' or predictor_type.upper() == 'C':
            self.classifier = True

        else:
            raise ValueError('Choose "predictor_type" from "classifier" or "regressor"')

    def forward(self, z):
        z = self.fc(z)
        #Previously, if it's classifier z was converted by Softmax.
        #But because input of F.cross_entropy is logit, we skip the softmax function.
        #Legacy method, which use softmax function, can be used by choosing 'legacy == True'.
        if self.legacy and self.classifier: z = F.softmax(z, dim=1)
        return z


class VAE_kanade(nn.Module):

    def __init__(self, input_dim, supervised_dim, unsupervised_dim, batch_dim, filter_sizes, dim_supervised_target, num_batch, predictor_type = 'classifier', scale_max=1e6, legacy=True):

        super(VAE_kanade, self).__init__()

        #check input types and shapes
        #check input_dim
        if not isinstance(input_dim, int):
            raise ValueError('"input_dim" must be int.')


        #check supervised_dim
        if isinstance(supervised_dim, int):
            supervised_dim = [supervised_dim]

        elif isinstance(supervised_dim, list):
            for d in supervised_dim:
                if not isinstance(d, int):
                    raise ValueError('"supervised_dim" must be int or list of ints.')

        else:
            raise ValueError('"supervised_dim" must be int or list of ints.')

        self.supervised_dim = supervised_dim


        #check unsupervised_dim
        if not isinstance(unsupervised_dim, int):
            raise ValueError('"unsupervised_dim" must be int.')

        self.unsupervised_dim = unsupervised_dim


        #check batch_dim
        if not isinstance(batch_dim, int):
            raise ValueError('"batch_dim" must be int.')

        self.batch_dim = batch_dim

        #check filter_sizes
        if not isinstance(filter_sizes, list):
            raise ValueError('"filter_sizes" must be list of ints.')

        else:
            for d in filter_sizes:
                if not isinstance(d, int):
                    raise ValueError('"supervised_dim" must be int or list of ints.')

        #check dim_supervised_target
        if isinstance(dim_supervised_target, int):

            dim_supervised_target = [dim_supervised_target] * len(self.supervised_dim)


        elif isinstance(dim_supervised_target, list):
            if len(self.supervised_dim)!=len(dim_supervised_target):
                raise ValueError('"supervised_dim" and "dim_supervised_target" must be the same length.')
            else:
                for d in dim_supervised_target:
                    if not isinstance(d, int):
                        raise ValueError('"dim_supervised_target" must be int or list of ints.')

        #check num_batch
        if not isinstance(num_batch, int):
            raise ValueError('"num_batch" must be int.')

        #check predictor_type
        if isinstance(predictor_type, str):
            if predictor_type.upper() in ['CLASSIFIER','REGRESSOR','C',"R"]:
                predictor_type = [predictor_type] * len(dim_supervised_target)
            else:
                raise ValueError('Choose predictor_type from "classifier" or "regressor".')

        elif isinstance(predictor_type, list):
            if len(self.supervised_dim)!=len(predictor_type):
                raise ValueError('"supervised_dim" and "predictor_type" must be the same length.')
            else:
                for t in predictor_type:
                    if not t.upper() in ['CLASSIFIER','REGRESSOR','C',"R"]:
                        raise ValueError('Choose predictor_type from "classifier" or "regressor".')


        #calculate the number of total dims
        total_dim = 1 + sum(supervised_dim) + unsupervised_dim + batch_dim

        self.encoder = Encoder(input_dim, total_dim, filter_sizes)
        self.decoder = Decoder_ZINB(total_dim, input_dim * 2, filter_sizes, scale_max=scale_max)

        self.supervised_predictors = []
        self.legacy = legacy # See comment in Predictor class
        for i,(d,n,t) in enumerate(zip(supervised_dim, dim_supervised_target, predictor_type)):
            p = Predictor(d, n, t, legacy=legacy)
            self.supervised_predictors.append(p)
            setattr(self,'predictor_{}'.format(i),p)


        self.batch_predictor = Predictor(batch_dim, num_batch, legacy=legacy)

    def forward(self, x):

        mu, log_var = self.encoder(x)

        split_length = [1, sum(self.supervised_dim), self.unsupervised_dim, self.batch_dim]

        mu_scale, mu_supervised, mu_unsupervised, mu_batch = mu.split(split_length, dim=1)
        log_var_scale, log_var_supervised, log_var_unsupervised, log_var_batch = log_var.split(split_length, dim=1)

        z_scale = reparameterize(mu_scale, log_var_scale)
        z_supervised = reparameterize(mu_supervised, log_var_supervised)
        if self.unsupervised_dim > 0:
            z_unsupervised = reparameterize(mu_unsupervised, log_var_unsupervised)
        z_batch = reparameterize(mu_batch, log_var_batch)


        supervised_pred = []
        for z_supervised_i, predictor in zip(z_supervised.split(self.supervised_dim, dim=1), self.supervised_predictors):
            pred_i = predictor(z_supervised_i)
            supervised_pred.append(pred_i)

        batch_pred = self.batch_predictor(z_batch)

        if self.unsupervised_dim > 0:
            z_concat = torch.cat((z_scale, z_supervised, z_unsupervised, z_batch), dim=1)

        else:
            z_concat = torch.cat((z_scale, z_supervised,z_batch), dim=1)

        mu_nb, theta, pi, scale = self.decoder(z_concat)

        return mu_nb, theta, pi, scale, supervised_pred, batch_pred, mu, log_var


    # def to(self, device):

    #     self = super(VAE_kanade, self).to(device)
    #     self.supervised_predictors = [p.to(device) for p in self.supervised_predictors]

    #     return self

class NBReconstructionLoss(nn.Module):

    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = weight

    def forward(self, input, mu_nb, theta):
        dist = NegativeBinomial(mu=mu_nb, theta=theta)
        return self.weight * (-dist.log_prob(input).sum())


class ZINBReconstructionLoss(nn.Module):

    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = weight

    def forward(self, input, mu_nb, theta, pi):
        dist = ZINB(mu=mu_nb, theta=theta, pi=pi)
        return self.weight * (-dist.log_prob(input).sum())


class KLDivergenceLoss(nn.Module):

    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = weight

    def forward(self, mu, log_var):
        loss = -0.5 * torch.sum(
            1 + log_var - mu.pow(2) - log_var.exp()
        )
        return self.weight * loss


def _mean_squared_euclidean_distance(pred, target):
    if pred.ndim != 2 or pred.shape != target.shape or pred.shape[1] == 1:
        return F.mse_loss(pred, target)
    return (pred - target).square().sum(dim=1).mean()


class PredictorLoss(nn.Module):
    """Configure one supervised predictor per weight."""

    def __init__(
        self,
        predictor_loss_weight=10.0,
        batch_loss_weight=10.0,
        predictor_type='classifier',
        include_batch=False,
    ):
        super().__init__()

        self.include_batch = include_batch
        self.batch_loss_weight = batch_loss_weight

        # Predictor loss weights
        if isinstance(predictor_loss_weight, (int, float)):
            self.predictor_loss_weight = [predictor_loss_weight]

        elif isinstance(predictor_loss_weight, list):
            if not all(isinstance(w, (int, float))
                       for w in predictor_loss_weight):
                raise ValueError(
                    'predictor_loss_weight must be a number '
                    'or a list of numbers'
                )
            self.predictor_loss_weight = predictor_loss_weight.copy()

        else:
            raise ValueError(
                'predictor_loss_weight must be a number '
                'or a list of numbers'
            )

        # Predictor loss functions
        if isinstance(predictor_type, str):
            predictor_type = [predictor_type] * len(self.predictor_loss_weight)

        elif not isinstance(predictor_type, list):
            raise ValueError(
                'predictor_type must be a string or a list'
            )

        if len(predictor_type) != len(self.predictor_loss_weight):
            raise ValueError(
                'predictor_type must contain one entry '
                'per predictor_loss_weight.'
            )

        self.predictor_loss_func = []

        for t in predictor_type:
            if t.upper() in ['CLASSIFIER', 'C']:
                self.predictor_loss_func.append(F.cross_entropy)

            elif t.upper() in ['REGRESSOR', 'R']:
                self.predictor_loss_func.append(_mean_squared_euclidean_distance)

            else:
                raise ValueError(
                    'Choose predictor_type from '
                    '"classifier" or "regressor".'
                )

    def forward(
        self,
        supervised_pred,
        true_labels,
        batch_size,
        batch_pred=None,
        true_batch=None,
    ):

        # Check runtime inputs against the predictors configured by the weights.
        if (
            len(supervised_pred) != len(self.predictor_loss_weight)
            or len(true_labels) != len(self.predictor_loss_weight)
        ):
            raise ValueError(
                'supervised_pred and true_labels must each contain '
                'one entry per predictor_loss_weight.'
            )

        # Supervised predictor loss
        supervised_loss = 0

        for pred, label, func, weight in zip(
            supervised_pred, true_labels,
            self.predictor_loss_func, self.predictor_loss_weight
        ):
            supervised_loss += weight * func(pred, label)

        supervised_loss = supervised_loss * batch_size

        # Batch predictor loss
        if self.include_batch:
            batch_loss = F.cross_entropy(batch_pred, true_batch)
            batch_loss = self.batch_loss_weight * batch_loss * batch_size

            return supervised_loss, batch_loss

        return supervised_loss


class IndependenceLoss(nn.Module):

    def __init__(
        self,
        independence_pattern=None,
        weight=0,
        criteria='Pearson',
        sigma=1.0,
    ):
        super().__init__()

        self.independence_pattern = independence_pattern
        self.weight = weight
        self.criteria = criteria
        self.sigma = sigma

    def forward(self, mu):

        # No calculation needed when weight is zero
        if self.weight == 0:
            return mu.new_zeros(())

        loss = 0
        mu_independence = mu.split(
            self.independence_pattern, dim=1
        )

        for mu_comb in itertools.combinations(mu_independence, 2):

            if self.criteria.upper() == 'PEARSON':
                mu_tmp = torch.cat(mu_comb, dim=1)
                corr = torch.corrcoef(torch.t(mu_tmp)).pow(2)
                corr = corr[
                    :mu_comb[0].shape[1],
                    mu_comb[0].shape[1]:
                ]
                loss += corr.sum()

            elif self.criteria.upper() == 'HSIC':
                loss += hsic(mu_comb[0], mu_comb[1])

            else:
                raise ValueError(
                    'Choose independence_criteria from Pearson or HSIC.'
                )

        return self.weight * loss


class VAELoss_kanade(nn.Module):

    def __init__(
        self,
        independence_pattern=None,
        recon_loss_weight=1.0,
        kl_divergence_weight=1.0,
        predictor_loss_weight=10.0,
        batch_loss_weight=10.0,
        independence_loss_weight=0,
        independence_criteria='Pearson',
        sigma=1.0,
        predictor_type='classifier',
    ):
        super().__init__()

        # Keep original attributes
        self.recon_loss_weight = recon_loss_weight
        self.kl_divergence_weight = kl_divergence_weight
        self.batch_loss_weight = batch_loss_weight
        self.independence_loss_weight = independence_loss_weight
        self.independence_pattern = independence_pattern
        self.independence_criteria = independence_criteria

        # Individual loss modules
        self.reconstruction = ZINBReconstructionLoss(
            weight=recon_loss_weight
        )

        self.kl = KLDivergenceLoss(
            weight=kl_divergence_weight
        )

        # Expand shared weights before configuring PredictorLoss.
        if isinstance(predictor_type, list):
            if isinstance(predictor_loss_weight, (int, float)):
                predictor_loss_weight = [predictor_loss_weight] * len(predictor_type)
            elif (
                isinstance(predictor_loss_weight, list)
                and len(predictor_loss_weight) == 1
            ):
                predictor_loss_weight = predictor_loss_weight * len(predictor_type)

        self.predictor = PredictorLoss(
            predictor_loss_weight=predictor_loss_weight,
            batch_loss_weight=batch_loss_weight,
            predictor_type=predictor_type,
            include_batch=True,
        )

        self.independence = IndependenceLoss(
            independence_pattern=independence_pattern,
            weight=independence_loss_weight,
            criteria=independence_criteria,
            sigma=sigma,
        )

        # Keep original predictor attributes
        self.predictor_loss_weight = self.predictor.predictor_loss_weight
        self.predictor_loss_func = self.predictor.predictor_loss_func

    def forward(
        self,
        input,
        mu_nb,
        theta,
        pi,
        mu,
        log_var,
        supervised_pred,
        batch_pred,
        true_labels,
        true_batch,
    ):

        self.recon_loss = self.reconstruction(
            input, mu_nb, theta, pi
        )

        self.kl_divergence = self.kl(
            mu, log_var
        )

        (
            self.supervised_predictor_loss,
            self.batch_predictor_loss,
        ) = self.predictor(
            supervised_pred,
            true_labels,
            batch_size=input.shape[0],
            batch_pred=batch_pred,
            true_batch=true_batch,
        )

        self.independence_loss = self.independence(mu)

        total_loss = (
            self.recon_loss
            + self.kl_divergence
            + self.supervised_predictor_loss
            + self.batch_predictor_loss
            + self.independence_loss
        )

        return total_loss


class Trainer_kanade():

    def __init__(self, model, loss_func, optimizer, model_file_name, n_epochs = 100, logging =False, logfile_name_prefix = None):

        self.model = model
        self.loss_fn = loss_func
        self.optimizer = optimizer

        self.model_file_name = model_file_name

        self.n_epochs = n_epochs
        self.logging = logging

        if logfile_name_prefix is None:
            self.logfile_name_prefix = 'output_kanade'
        else:
            self.logfile_name_prefix = logfile_name_prefix


    def training(self, train_loader, test_loader = None, seed = None):


        if not seed is None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)


        logfile_name_train = self.logfile_name_prefix + '_train.log'

        if not test_loader is None:
            logfile_name_test = self.logfile_name_prefix + '_test.log'

        with open(logfile_name_train, "w") as f:
            pass

        if test_loader is not None:
            with open(logfile_name_test, "w") as f:
                pass

        for epoch in tqdm(range(1, self.n_epochs + 1)):

            self.model.train()
            train_loss = 0
            recon_loss = 0
            kl_loss = 0
            supervised_pred_loss = 0
            batch_pred_loss = 0
            independence_loss = 0

            # training loop
            for batch_idx, loaded in enumerate(train_loader):

                loss = self.calc_loss(loaded)

                train_loss += loss.item()
                recon_loss += self.loss_fn.recon_loss
                kl_loss += self.loss_fn.kl_divergence
                supervised_pred_loss += self.loss_fn.supervised_predictor_loss
                batch_pred_loss += self.loss_fn.batch_predictor_loss
                independence_loss += self.loss_fn.independence_loss

                loss.backward()
                self.optimizer.step()


            with open(logfile_name_train, "a") as f:
                f.write("{}\t{}\t{}\t{}\t{}\t{}\t{}\n".format(
                    epoch,
                    train_loss / len(train_loader.dataset),
                    recon_loss / len(train_loader.dataset),
                    kl_loss / len(train_loader.dataset),
                    supervised_pred_loss / len(train_loader.dataset),
                    batch_pred_loss / len(train_loader.dataset),
                    independence_loss / len(train_loader.dataset),
                    )
                )


            if not test_loader is None:

                self.model.eval()
                test_loss = 0
                recon_loss = 0
                kl_loss = 0
                supervised_pred_loss = 0
                batch_pred_loss = 0
                independence_loss = 0

                #test loop
                with torch.no_grad():
                    for batch_idx, loaded in enumerate(test_loader):

                        loss = self.calc_loss(loaded)

                        test_loss += loss.item()
                        recon_loss += self.loss_fn.recon_loss
                        kl_loss += self.loss_fn.kl_divergence
                        supervised_pred_loss += self.loss_fn.supervised_predictor_loss
                        batch_pred_loss += self.loss_fn.batch_predictor_loss
                        independence_loss += self.loss_fn.independence_loss

               	with open(logfile_name_test, "a") as f:
                    f.write("{}\t{}\t{}\t{}\t{}\t{}\t{}\n".format(
                    epoch,
                    test_loss / len(test_loader.dataset),
                    recon_loss / len(test_loader.dataset),
                    kl_loss / len(test_loader.dataset),
                    supervised_pred_loss / len(test_loader.dataset),
                    batch_pred_loss / len(test_loader.dataset),
                    independence_loss / len(test_loader.dataset),
                    )
                )

            torch.save(self.model.state_dict(), self.model_file_name)

    def calc_loss(self,loaded):

        data = loaded[0].to(kanade_config.device)
        target_list = [l.to(kanade_config.device) for l in loaded[1:-1]]
        target_batch = loaded[-1].to(kanade_config.device)


        self.optimizer.zero_grad()

        mu_prob, theta, pi, scale, supervised_pred, batch_pred, mu, log_var = self.model(data)
        mu_nb = mu_prob * scale

        loss = self.loss_fn(
            data,
            mu_nb,
            theta,
            pi,
            mu,
            log_var,
            supervised_pred,
            batch_pred,
            target_list,
            target_batch
        )

        return loss



def _is_obsm_target(adata, key):
    return key not in adata.obs.columns and key in adata.obsm


def _obsm_target_width(adata, key):
    shape = adata.obsm[key].shape
    if len(shape) != 2 or shape[1] == 0:
        raise ValueError(f"obsm target {key!r} must be a non-empty 2D matrix of targets.")
    return shape[1]


def _obsm_target_values(adata, key):
    _obsm_target_width(adata, key)
    values = adata.obsm[key]
    if issparse(values):
        values = values.toarray()
    try:
        return np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"obsm target {key!r} must contain numeric values.") from exc


class DataLoader_kanade(DataLoader):

    def __init__(self, adata, supervised_columns, batch_column, predictor_type='classifier', batch_size=128, shuffle=True, seed=None, y_map_dict=None, *args, **kwargs):

        if not isinstance(adata, AnnData):
            raise ValueError('"adata" must be AnnData object')


        if isinstance(supervised_columns, str):
            supervised_columns = [supervised_columns]

        if isinstance(predictor_type, str):

            if predictor_type.upper() in ['CLASSIFIER','C','REGRESSOR','R']:
               predictor_type = [predictor_type] * len(supervised_columns)

            else:
               raise ValueError('Choose predictor_type from "classifier" or "regressor".')

        elif isinstance(predictor_type, list):
            if len(predictor_type) != len(supervised_columns):
                raise ValueError('Length of "predictor_type" must be the same as that of "supervised_columns".')
            for ptype in predictor_type:
                if not isinstance(ptype, str) or ptype.upper() not in ['CLASSIFIER','C','REGRESSOR','R']:
                    raise ValueError('Choose predictor_type from "classifier" or "regressor".')

        else:
            raise ValueError('"predictor_type" must be a string or a list of strings.')

        X = adata.X.toarray() if issparse(adata.X) else np.asarray(adata.X)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        y_tensor_list = []
        self.y_map_dict = {}

        for l,t in zip(supervised_columns, predictor_type):
            if _is_obsm_target(adata, l):
                values = _obsm_target_values(adata, l)
                y_tensor_list.append(torch.tensor(values, dtype=torch.float32))

            elif t.upper() in ['REGRESSOR','R']:
                y_ = adata.obs[l].astype(np.float32)
                y_tensor_ = torch.tensor(y_.to_numpy(), dtype=torch.float32).reshape(-1,1)
                y_tensor_list.append(y_tensor_)

            else:
                y_map_, y_tensor_ = convert_category(adata,l,y_map_dict)
                self.y_map_dict[l] = y_map_
                y_tensor_list.append(y_tensor_)

        y_map_, y_tensor_ = convert_category(adata,batch_column,y_map_dict)
        self.y_map_dict[batch_column] = y_map_
        y_tensor_list.append(y_tensor_)

        dataset_list = [X_tensor] + y_tensor_list
        dataset = TensorDataset(*dataset_list)

        super(DataLoader_kanade, self).__init__(dataset, batch_size=batch_size, shuffle=shuffle, **kwargs)
