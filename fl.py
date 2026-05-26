from abc import ABC, abstractmethod
import time
import copy
import random
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data

from utils.util_sys import get_available_device, intersection_of_lists
from utils.util_data import get_client_data_loader
from utils.util_data import get_global_test_data_loader
from utils.util_model import get_client_model
from utils.util_model import (
    ipm_attack_craft_model,
    scaling_attack,
    alie_attack,
    poison_attack,
)

from utils.util_model import get_server_model
from utils.util_fusion import (
    fusion_avg,
    fusion_clipping_median,
    fusion_cos_defense,
    fusion_fedavg,
    fusion_krum,
    fusion_median,
    fusion_trimmed_mean,
    fusion_dual_defense,
)
from utils.util_logger import logger

# PaDiM imports
from utils.util_padim import (
    padim_extract_embeddings,
    padim_random_projection,
    apply_projection,
    padim_fit,
    padim_score,
    evaluate_padim,
)
from utils.models import MVTecADFeatureExtractor


class SimulationFL(ABC):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.device = config.get("device", None)

        self.num_clients = config.get("num_clients", 5)
        self.dataset = config.get("dataset", "mnist")
        self.fusion = config.get("fusion", "fedavg")
        self.partion_type = config.get("partition_type", "noniid")
        self.partion_dirichlet_beta = config.get("partition_dirichlet_beta", 0.25)
        self.dir_data = config.get("dir_data", "./data/")

        self.training_round = config.get("training_round", 10)
        self.local_epochs = config.get("local_epochs", 1)
        self.optimizer = config.get("optimizer", "sgd")
        self.learning_rate = config.get("learning_rate", 0.01)
        self.batch_size = config.get("batch_size", 64)
        self.regularization = config.get("regularization", 1e-5)

        self.attacker_ratio = config.get("attacker_ratio", 0.0)
        self.attacker_strategy = config.get("attacker_strategy", None)
        self.attacker_list = []
        self.attack_start_round = config.get("attack_start_round", -1)
        self.epsilon = config.get("epsilon", None)

        self.metrics = {}
        self.tensorboard = config.get("tensorboard", None)

        # setup random seed
        self.seed = config.get("seed", 1001)

        # MVTec AD specific
        self.is_mvtec = (self.dataset == "mvtec_ad")
        self.method = config.get("method", "bce")  # "bce" or "padim"
        self.mvtec_image_size = config.get("mvtec_image_size", 224)
        self.dir_model = config.get("dir_model", "./models/")
        self.best_auroc = 0.0
        self.best_round = 0
        self.eval_interval = config.get("eval_interval", 5)  # global AUROC every N rounds
        self.num_workers = config.get("num_workers", 2)      # DataLoader workers

        # PaDiM-specific settings
        self.padim_target_dim = config.get("padim_target_dim", 200)
        self.padim_eps = config.get("padim_eps", 1e-5)
        self.padim_client_stats: dict = {}  # {cid: (means, cov_inv, cov_logdet, n)}
        self.padim_projection_indices = None
        self.padim_layer_names = ("layer1", "layer2", "layer3")

        # Deep SVDD specific
        self.svdd_embedding_dim = config.get("svdd_embedding_dim", 128)
        self.svdd_center = None  # computed once before training

        # Auto-select category partition for MVTec AD unless user specifies otherwise
        if self.is_mvtec and self.partion_type == "noniid":
            self.partion_type = "category"
            logger.info(
                "MVTec AD: auto-switching partition_type from 'noniid' to 'category'"
            )

    def init_seed(self) -> None:
        if self.seed is not None and self.seed > 0:
            logger.info("setting up the seed as {}".format(self.seed))
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(self.seed)
            random.seed(self.seed)
        else:
            logger.info("no seed is set")

    def init_data(self) -> None:
        self.client_data_loader = get_client_data_loader(
            self.dataset,
            self.dir_data,
            self.num_clients,
            self.partion_type,
            self.partion_dirichlet_beta,
            self.batch_size,
            self.mvtec_image_size,
            self.num_workers,
            self.seed,
        )
        self.server_test_data_loader = get_global_test_data_loader(
            self.dataset, self.dir_data, self.batch_size,
            self.mvtec_image_size, self.num_workers
        )

    def init_model(self) -> None:
        self.client_model = get_client_model(
            self.dataset, self.num_clients, self.device, method=self.method,
            svdd_embedding_dim=self.svdd_embedding_dim
        )
        self.server_model = get_server_model(
            self.dataset, self.device, method=self.method,
            svdd_embedding_dim=self.svdd_embedding_dim
        )

    def init_client_per_round(self) -> None:
        num_client_per_round = min(self.num_clients, 10)
        client_list_all = [i for i in range(self.num_clients)]
        round_client_list = []
        if num_client_per_round != self.num_clients:
            for _ in range(self.training_round):
                _client_list = random.sample(client_list_all, num_client_per_round)
                _client_list.sort()
                round_client_list.append(_client_list)
        else:
            for _ in range(self.training_round):
                round_client_list.append(client_list_all)
        self.round_client_list = round_client_list

    def init_attacker(self) -> None:
        if (
            self.attacker_strategy is not None
            and self.attacker_strategy != "none"
            and self.attacker_ratio > 0
        ):
            logger.info(
                "attacker env is set  with strategy: {} and ratio: {}".format(
                    self.attacker_strategy, self.attacker_ratio
                )
            )
            size_attackers = int(self.attacker_ratio * self.num_clients)
            self.attacker_list = random.sample(range(self.num_clients), size_attackers)
            logger.info("attacker list: {}".format(self.attacker_list))

    def init_device(self) -> None:
        self.device = get_available_device()
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

    def _init_padim(self) -> None:
        """Pre-compute PaDiM statistics for all clients and generate shared
        random projection indices. Called once before the round loop."""
        total_dim = sum(self.server_model.layer_dims.values())

        # Shared random projection
        self.padim_projection_indices = padim_random_projection(
            total_dim, self.padim_target_dim, seed=self.seed
        )
        eff_dim = len(self.padim_projection_indices)
        logger.info(
            f"PaDiM: total_dim={total_dim}, target_dim={eff_dim}"
        )

        # Cache for originals (so attackers can be "recovered" after each round)
        self._padim_original_stats = {}

        for cid in range(self.num_clients):
            train_loader, _ = self.client_data_loader[cid]
            logger.info(f"PaDiM: extracting features for client {cid}...")
            embeddings = padim_extract_embeddings(
                self.client_model[cid], train_loader,
                self.padim_layer_names, self.device,
            )
            embeddings = apply_projection(embeddings, self.padim_projection_indices)
            logger.info(
                f"PaDiM: fitting Gaussians for client {cid} "
                f"({len(embeddings)} samples, {embeddings[0].shape[0]} patches, "
                f"dim={embeddings[0].shape[1]})"
            )
            means, _, _, cov_raw, n = padim_fit(embeddings, eps=self.padim_eps)
            # Free embeddings to save memory
            del embeddings
            # Only store means, cov_raw, n per client (~500 MB each).
            # cov_inv / cov_logdet are only needed for the aggregated result.
            self.padim_client_stats[cid] = (means, cov_raw, n)
            self._padim_original_stats[cid] = (
                means.clone(), cov_raw.clone(), n
            )
            logger.info(f"PaDiM: client {cid} done (n={n})")

    def _aggregate_padim(
        self, round_idx: int, client_ids: list
    ) -> tuple:
        """Aggregate PaDiM statistics from selected clients.

        Uses weighted average of means and covariances, with dual_defense
        benign selection when the fusion method requires it.

        Returns:
            (means, cov_inv, cov_logdet) aggregated statistics for scoring.
        """
        data_sizes = {
            cid: self.padim_client_stats[cid][2]  # n (last element)
            for cid in client_ids
        }
        total = sum(data_sizes.values())

        if self.fusion == "dual_defense":
            logger.info(
                "PaDiM dual_defense aggregation with epsilon {}".format(self.epsilon)
            )
            from utils.util_fusion import fusion_dual_defense_padim
            return fusion_dual_defense_padim(
                self.padim_client_stats,
                client_ids,
                data_sizes,
                epsilon=self.epsilon,
            )

        # Default: weighted average
        means_agg = None
        cov_sum = None
        for cid in client_ids:
            means_k, cov_k, n_k = self.padim_client_stats[cid]
            weight = n_k / total

            if means_agg is None:
                means_agg = means_k * weight
                cov_sum = cov_k * weight
            else:
                means_agg += means_k * weight
                cov_sum += cov_k * weight

        # Invert aggregated covariance
        P, D, _ = cov_sum.shape
        eye = torch.eye(D).unsqueeze(0)
        try:
            cov_agg = cov_sum + 1e-5 * torch.diagonal(cov_sum, dim1=-2, dim2=-1).mean(dim=-1)[:, None, None] * eye
            L = torch.linalg.cholesky(cov_agg)
            cov_inv_agg = torch.cholesky_inverse(L)
            cov_logdet_agg = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(dim=-1)
        except RuntimeError:
            # Fallback: regularize harder
            cov_agg = cov_sum + 1e-3 * eye
            L = torch.linalg.cholesky(cov_agg)
            cov_inv_agg = torch.cholesky_inverse(L)
            cov_logdet_agg = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(dim=-1)

        return means_agg, cov_inv_agg, cov_logdet_agg

    def _run_padim(self) -> None:
        """Run the PaDiM-based FL simulation.

        Flow:
        1. Pre-compute per-client statistics (feature extraction + Gaussian fit)
        2. For each round: select clients → attack → aggregate → evaluate
        """
        logger.info("start the FL simulation (PaDiM method)")

        # ---- Pre-compute all client statistics (once) ----
        logger.info("PaDiM: pre-computing client statistics...")
        self._init_padim()

        time_start = time.perf_counter()

        # ---- Round loop ----
        for _round_idx in range(self.training_round):
            logger.info(f"start training round {_round_idx}")
            self.metrics[_round_idx] = {"time": None, "parties": {}, "server": {}}

            round_client_list = self.round_client_list[_round_idx]

            # Determine attackers for this round
            if (
                self.attacker_strategy is not None
                and self.attacker_strategy != "none"
                and self.attacker_ratio > 0
                and self.attack_start_round <= _round_idx
            ):
                self.attacker_list = random.sample(
                    round_client_list,
                    int(self.attacker_ratio * len(round_client_list)),
                )
                logger.info(f"round {_round_idx} attackers: {self.attacker_list}")
            else:
                logger.info(f"no attack at the round {_round_idx}")

            # Apply attacks: poison stats of attacker clients
            for cid in round_client_list:
                if cid in self.attacker_list and _round_idx >= self.attack_start_round:
                    logger.info(
                        f"client {cid} is attacker, applying {self.attacker_strategy}"
                    )
                    means, cov_raw, n = self.padim_client_stats[cid]
                    poisoned_means = self._apply_attack_to_stats(
                        means, self.attacker_strategy
                    )
                    self.padim_client_stats[cid] = (poisoned_means, cov_raw, n)
                    self.metrics[_round_idx]["parties"][cid] = {"attacker": True}
                else:
                    self.metrics[_round_idx]["parties"][cid] = {"attacker": False}

            # Aggregate statistics
            logger.info("start statistics aggregation...")
            means_agg, cov_inv_agg, cov_logdet_agg = self._aggregate_padim(
                _round_idx, round_client_list
            )

            # Evaluate
            do_eval = (
                _round_idx % self.eval_interval == 0
                or _round_idx == self.training_round - 1
                or _round_idx == 0
            )
            if do_eval:
                scores = padim_score(
                    self.server_model,
                    self.server_test_data_loader,
                    self.padim_layer_names,
                    means_agg,
                    cov_inv_agg,
                    self.padim_projection_indices,
                    self.device,
                )
                test_labels = np.array(
                    self.server_test_data_loader.dataset.targets, dtype=np.int64
                )
                global_metrics = evaluate_padim(scores, test_labels)
                self.metrics[_round_idx]["server"] = global_metrics
                logger.info(
                    f"global side (round {_round_idx}) - "
                    f"AUROC: {global_metrics['auroc']:.4f}, "
                    f"AP: {global_metrics['ap']:.4f}, "
                    f"F1: {global_metrics['f1']:.4f}, "
                    f"Acc: {global_metrics['accuracy']:.4f}"
                )
                self.tensorboard.add_scalar(
                    f"{self.dataset}-{self.fusion} - Server AUROC",
                    global_metrics["auroc"],
                    _round_idx,
                )
                self.tensorboard.add_scalar(
                    f"{self.dataset}-{self.fusion} - Server F1",
                    global_metrics["f1"],
                    _round_idx,
                )
                if global_metrics["auroc"] > self.best_auroc:
                    self.best_auroc = global_metrics["auroc"]
                    self.best_round = _round_idx
                    self._save_checkpoint(_round_idx, global_metrics["auroc"])
            else:
                logger.info(
                    f"global side (round {_round_idx}) - skipping eval "
                    f"(next eval at round "
                    f"{_round_idx + self.eval_interval - (_round_idx % self.eval_interval)})"
                )

            # Restore original stats for attacker clients (clean slate for next round)
            for cid in round_client_list:
                if cid in self.attacker_list:
                    self.padim_client_stats[cid] = tuple(
                        t.clone() if isinstance(t, torch.Tensor) else t
                        for t in self._padim_original_stats[cid]
                    )

            time_round_end = time.perf_counter()
            self.metrics[_round_idx]["time"] = time_round_end - time_start

        logger.info("end the FL simulation")
        logger.info(
            f"MVTec AD best AUROC: {self.best_auroc:.4f} at round {self.best_round}"
        )
        logger.info("summarization - simulation metrics: {}".format(self.metrics))
        self.tensorboard.close()

    @staticmethod
    def _apply_attack_to_stats(
        means: torch.Tensor, attacker_strategy: str
    ) -> torch.Tensor:
        """Apply poisoning attack to PaDiM per-patch mean vectors.

        Only means are attacked (covariances are left unchanged since inverting
        them after random noise would be numerically unstable).
        """
        strategy = attacker_strategy.lower().strip()
        if strategy == "gaussian":
            noise = torch.randn_like(means) * 0.5
            return means + noise
        elif strategy == "sign_flip":
            return -means
        elif strategy == "random_model":
            return torch.randn_like(means)
        else:
            logger.warning(f"Unknown attack strategy for PaDiM: {strategy}, no attack applied")
            return means

    # ------------------------------------------------------------------
    # Deep SVDD methods
    # ------------------------------------------------------------------

    def _compute_svdd_center(self) -> torch.Tensor:
        """Compute Deep SVDD center c from all clients' normal training data.

        Each client passes its local normal samples through the initial
        encoder and computes the mean embedding. The server averages these
        per-client means (weighted by sample count) to get the global center.
        The center is fixed throughout training.

        Returns:
            center: [embedding_dim] tensor on self.device
        """
        logger.info("SVDD: computing global center from all client data...")
        total_samples = 0
        center_sum = None

        for cid in range(self.num_clients):
            model = self.client_model[cid]
            model.eval()
            model.to(self.device)
            train_loader, _ = self.client_data_loader[cid]

            client_sum = None
            client_n = 0
            with torch.no_grad():
                for batch_data in train_loader:
                    data = batch_data[0].to(self.device)
                    embeddings = model(data)
                    if client_sum is None:
                        client_sum = embeddings.sum(dim=0)
                    else:
                        client_sum += embeddings.sum(dim=0)
                    client_n += data.size(0)

            local_mean = client_sum / client_n
            if center_sum is None:
                center_sum = client_sum
            else:
                center_sum += client_sum
            total_samples += client_n
            logger.info(
                f"SVDD center: client {cid} contributed {client_n} samples, "
                f"local mean norm={torch.norm(local_mean).item():.4f}"
            )

        center = center_sum / total_samples
        logger.info(
            f"SVDD center computed: norm={torch.norm(center).item():.4f}, "
            f"total_samples={total_samples}"
        )

        if torch.norm(center).item() < 1e-6:
            logger.warning("SVDD center is near-zero — training may collapse.")

        return center

    @staticmethod
    def _svdd_loss(embeddings: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        """Deep SVDD loss: mean squared L2 distance from center."""
        return torch.mean(torch.sum((embeddings - center) ** 2, dim=1))

    def _client_local_train_svdd(
        self, round_idx: int, client_id: int, client_model: nn.Module
    ):
        """Local training step for Deep SVDD.

        Trains the projection head to minimize ||encoder(x) - c||^2
        on the client's normal-only training data.
        """
        train_data_loader, _ = self.client_data_loader[client_id]

        model = client_model.to(self.device)
        model.train()
        optimizer = self.get_optimizer(model)
        center = self.svdd_center.to(self.device)

        epoch_losses = []
        for _epoch in range(self.local_epochs):
            batch_losses = []
            for batch_data in train_data_loader:
                data = batch_data[0].to(self.device)
                optimizer.zero_grad()
                embeddings = model(data)
                loss = self._svdd_loss(embeddings, center)
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())
            epoch_losses.append(np.mean(batch_losses))

        train_loss = np.mean(epoch_losses) if epoch_losses else 0.0

        if (
            self.attacker_strategy != "none"
            and client_id in self.attacker_list
            and round_idx >= self.attack_start_round
        ):
            logger.info(
                f"client {client_id} is attacker, applying {self.attacker_strategy}"
            )
            crafted_model = self._apply_attack(model, round_idx, client_id)
            return crafted_model, {"train_loss": train_loss}

        return model, {"train_loss": train_loss}

    @torch.no_grad()
    def _evaluate_svdd(
        self, model: nn.Module, data_loader: data.DataLoader
    ) -> Dict[str, float]:
        """Evaluate SVDD using distance-to-center as anomaly score.

        Higher distance = more anomalous.
        """
        model.eval()
        center = self.svdd_center.to(self.device)

        all_scores = []
        all_labels = []

        model.to(self.device)
        for batch_data in data_loader:
            data = batch_data[0].to(self.device)
            targets = batch_data[1]

            embeddings = model(data)
            dist = torch.sum((embeddings - center) ** 2, dim=1)
            scores = dist.cpu().numpy()
            all_scores.extend(scores.tolist())
            all_labels.extend(targets.numpy().tolist())

        scores_arr = np.array(all_scores)
        labels_arr = np.array(all_labels).astype(np.int64)

        auroc = self._compute_auroc(scores_arr, labels_arr)
        ap = self._compute_ap(scores_arr, labels_arr)
        f1 = self._compute_best_f1(scores_arr, labels_arr)
        preds = (scores_arr >= np.median(scores_arr)).astype(np.int64)
        accuracy = (preds == labels_arr).mean()

        return {
            "auroc": auroc,
            "ap": ap,
            "f1": f1,
            "accuracy": accuracy,
            "loss": 0.0,
        }

    def _run_svdd(self) -> None:
        """Run the Deep SVDD-based FL simulation.

        Flow:
        1. Compute global center c from initial-encoder embeddings (fixed)
        2. For each round: sync → local SVDD train → attack → aggregate → evaluate
        """
        logger.info("start the FL simulation (Deep SVDD method)")

        # Step 1: Compute the fixed center c
        self.svdd_center = self._compute_svdd_center()

        time_start = time.perf_counter()

        # Step 2: Training rounds
        for _round_idx in range(self.training_round):
            logger.info(f"start training round {_round_idx}")
            self.metrics[_round_idx] = {"time": None, "parties": {}, "server": {}}

            server_model_params = self.server_model.state_dict()
            round_client_list = self.round_client_list[_round_idx]
            round_client_models = {
                pid: self.client_model[pid] for pid in round_client_list
            }

            for _pid, _model in round_client_models.items():
                _model.load_state_dict(server_model_params)

            if (
                self.attacker_strategy is not None
                and self.attacker_strategy != "none"
                and self.attacker_ratio > 0
                and self.attack_start_round <= _round_idx
            ):
                self.attacker_list = random.sample(
                    round_client_list,
                    int(self.attacker_ratio * len(round_client_list)),
                )
                logger.info(f"round {_round_idx} attackers: {self.attacker_list}")
            else:
                self.attacker_list = []
                logger.info(f"no attack at the round {_round_idx}")

            # Local SVDD training
            model_dict = {}
            for _client_id in round_client_list:
                logger.info(f"start client {_client_id} SVDD training")
                model_client, eval_metrics = self._client_local_train_svdd(
                    _round_idx, _client_id, round_client_models[_client_id]
                )
                model_dict[_client_id] = model_client
                logger.info(f"end client {_client_id} SVDD training")
                logger.info(
                    f"client {_client_id} evaluation metrics: {eval_metrics}"
                )
                self.metrics[_round_idx]["parties"][_client_id] = eval_metrics

            # Aggregate
            aggregated_params = self.aggregate_model(_round_idx, model_dict)
            self.server_model.load_state_dict(aggregated_params)

            # Evaluate
            do_eval = (
                _round_idx % self.eval_interval == 0
                or _round_idx == self.training_round - 1
                or _round_idx == 0
            )
            if do_eval:
                global_metrics = self._evaluate_svdd(
                    self.server_model, self.server_test_data_loader
                )
                self.metrics[_round_idx]["server"] = global_metrics
                logger.info(
                    f"global side (round {_round_idx}) - "
                    f"AUROC: {global_metrics['auroc']:.4f}, "
                    f"AP: {global_metrics['ap']:.4f}, "
                    f"F1: {global_metrics['f1']:.4f}, "
                    f"Acc: {global_metrics['accuracy']:.4f}"
                )
                self.tensorboard.add_scalar(
                    f"{self.dataset}-{self.fusion} - Server AUROC",
                    global_metrics["auroc"],
                    _round_idx,
                )
                self.tensorboard.add_scalar(
                    f"{self.dataset}-{self.fusion} - Server F1",
                    global_metrics["f1"],
                    _round_idx,
                )
                if global_metrics["auroc"] > self.best_auroc:
                    self.best_auroc = global_metrics["auroc"]
                    self.best_round = _round_idx
                    self._save_checkpoint(_round_idx, global_metrics["auroc"])
            else:
                logger.info(
                    f"global side (round {_round_idx}) - skipping eval "
                    f"(next eval at round "
                    f"{_round_idx + self.eval_interval - (_round_idx % self.eval_interval)})"
                )

            time_round_end = time.perf_counter()
            self.metrics[_round_idx]["time"] = time_round_end - time_start

        logger.info("end the FL simulation")
        logger.info(
            f"MVTec AD best AUROC: {self.best_auroc:.4f} at round {self.best_round}"
        )
        logger.info("summarization - simulation metrics: {}".format(self.metrics))
        self.tensorboard.close()

    def start(self):
        self.init_device()
        self.init_seed()
        self.init_attacker()
        self.init_client_per_round()
        self.init_data()
        self.init_model()

        if self.is_mvtec and self.method == "padim":
            self._run_padim()
            return
        if self.is_mvtec and self.method == "svdd":
            self._run_svdd()
            return

        logger.info("start the FL simulation")

        time_start = time.perf_counter()

        for _round_idx in range(self.training_round):
            logger.info(f"start training round {_round_idx}")
            self.metrics[_round_idx] = {"time": None, "parties": {}, "server": {}}

            # simulate query each client
            server_model_params = self.server_model.state_dict()
            round_client_list = self.round_client_list[_round_idx]
            round_client_models = {
                pid: self.client_model[pid] for pid in round_client_list
            }

            last_round_attackers = (
                intersection_of_lists(
                    self.round_client_list[_round_idx - 1], self.attacker_list
                )
                if _round_idx >= 1
                else intersection_of_lists(
                    self.round_client_list[_round_idx], self.attacker_list
                )
            )
            for _pid, _model in round_client_models.items():
                # part of hyper guard defense mechanism
                if (
                    _pid not in last_round_attackers
                    and _round_idx >= self.attack_start_round
                    and (
                        self.attacker_strategy.startswith("model_poisoning")
                        and self.attacker_strategy != "model_poisoning_ipm"
                    )
                    and self.fusion == "dual_defense"
                ):
                    fused_params = copy.deepcopy(server_model_params)
                    for param_key in server_model_params.keys():
                        fused_params[param_key] = torch.clamp(
                            fused_params[param_key], -0.2, 0.2
                        )
                    _model.load_state_dict(fused_params)
                else:
                    _model.load_state_dict(server_model_params)

            if (
                self.attacker_strategy is not None
                and self.attacker_strategy != "none"
                and self.attacker_ratio > 0
                and self.attack_start_round <= _round_idx - 1
            ):
                self.attacker_list = random.sample(
                    round_client_list, int(self.attacker_ratio * len(round_client_list))
                )
                logger.info(f"round {_round_idx} attackers: {self.attacker_list}")
            else:
                logger.info(f"no attack at the round {_round_idx}")

            # simulate local training in parallel
            model_dict = {}
            for _client_id in round_client_list:
                logger.info(f"start client {_client_id} training")
                model_client, eval_metrics = self.client_local_train(
                    _round_idx, _client_id, round_client_models[_client_id]
                )
                model_dict[_client_id] = model_client
                logger.info(f"end client {_client_id} training")

                # RECORD PARTY METRICS
                logger.info(f"client {_client_id} evaluation metrics: {eval_metrics}")
                self.metrics[_round_idx]["parties"][_client_id] = eval_metrics
                # self.tensorboard.add_scalar(
                #     "{}-{} - client {} Test Acc".format(
                #         self.dataset, self.fusion, _client_id
                #     ),
                #     eval_metrics["test_acc"],
                #     _round_idx,
                # )

            # simulate aggregation
            aggregated_params = self.aggregate_model(_round_idx, model_dict)
            self.server_model.load_state_dict(aggregated_params)

            # RECORD GLOBAL METRICS
            if self.is_mvtec:
                do_eval = (
                    _round_idx % self.eval_interval == 0
                    or _round_idx == self.training_round - 1
                    or _round_idx == 0
                )
                if do_eval:
                    global_metrics = self.evaluate_mvtec_ad(
                        self.server_model, self.server_test_data_loader
                    )
                    self.metrics[_round_idx]["server"] = global_metrics
                    logger.info(
                        f"global side (round {_round_idx}) - AUROC: {global_metrics['auroc']:.4f}, "
                        f"AP: {global_metrics['ap']:.4f}, "
                        f"F1: {global_metrics['f1']:.4f}, "
                        f"Acc: {global_metrics['accuracy']:.4f}, "
                        f"Loss: {global_metrics['loss']:.4f}"
                    )
                    self.tensorboard.add_scalar(
                        f"{self.dataset}-{self.fusion} - Server AUROC",
                        global_metrics["auroc"],
                        _round_idx,
                    )
                    self.tensorboard.add_scalar(
                        f"{self.dataset}-{self.fusion} - Server F1",
                        global_metrics["f1"],
                        _round_idx,
                    )
                    # Track best AUROC and save checkpoint
                    if global_metrics["auroc"] > self.best_auroc:
                        self.best_auroc = global_metrics["auroc"]
                        self.best_round = _round_idx
                        self._save_checkpoint(_round_idx, global_metrics["auroc"])
                else:
                    logger.info(f"global side (round {_round_idx}) - skipping AUROC eval "
                                f"(next eval at round {_round_idx + self.eval_interval - (_round_idx % self.eval_interval)})")
            else:
                criterion = nn.CrossEntropyLoss().to(self.device)
                _, _test_acc = self.model_evaluate(
                    self.server_model, self.server_test_data_loader, criterion
                )
                self.metrics[_round_idx]["server"]["test_acc"] = _test_acc
                logger.info(f"global side -  test accuracy: {_test_acc}")
                self.tensorboard.add_scalar(
                    "{}-{} - Server Test Acc".format(
                        self.dataset,
                        self.fusion,
                    ),
                    _test_acc,
                    _round_idx,
                )
            self.tensorboard.flush()

            time_round_end = time.perf_counter()
            self.metrics[_round_idx]["time"] = time_round_end - time_start

        logger.info("end the FL simulation")
        if self.is_mvtec:
            logger.info(
                f"MVTec AD best AUROC: {self.best_auroc:.4f} at round {self.best_round}"
            )
        logger.info("summarization - simulation metrics: {}".format(self.metrics))
        self.tensorboard.close()

    def client_local_train(
        self, round_idx: int, client_id: int, client_model: nn.Module
    ) -> None:

        logger.info(f"client {client_id} start local training ...")
        train_data_loader, test_data_loader = self.client_data_loader[client_id]


        model = client_model.to(self.device)
        model.train()
        criterion = self.get_criterion()
        optimizer = self.get_optimizer(model)

        epoch_losses = []
        for _epoch in range(self.local_epochs):
            train_loss_lst = []
            epoch_correct = 0
            epoch_total = 0

            _size_total_data = len(train_data_loader.dataset)
            _size_batch = len(train_data_loader)

            for _batch_idx, batch_data in enumerate(train_data_loader):
                if self.is_mvtec:
                    _data, _target = batch_data[0], batch_data[1]
                    data = _data.to(self.device)
                    target = _target.to(self.device).float()
                else:
                    _data, _target = batch_data
                    data, target = _data.to(self.device), _target.to(self.device)

                optimizer.zero_grad()
                output = model(data)
                if self.is_mvtec:
                    # Label smoothing prevents collapse when training on normal-only
                    # data: target 0→0.05 so the model cannot push logits to -inf.
                    smoothed_target = target * 0.9 + 0.05
                    loss = criterion(output.squeeze(-1), smoothed_target)
                else:
                    loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                train_loss_lst.append(loss.item())
                if not self.is_mvtec:
                    _, predicted = torch.max(output.data, 1)
                    epoch_total += target.size(0)
                    epoch_correct += (predicted == target.data).sum().item()

            if not self.is_mvtec:
                epoch_train_acc = epoch_correct / epoch_total * 100
            epoch_avg_loss = np.mean(train_loss_lst)
            epoch_losses.append(epoch_avg_loss)

            # logger.debug(
            #     "client:{} round:{} epoch:{}/{} \t training loss:{:.4f} \t training acc:{:.2f}".format(
            #         client_id + 1,
            #         round_idx + 1,
            #         _epoch + 1,
            #         self.local_epochs,
            #         epoch_avg_loss,
            #         epoch_train_acc,
            #     )
            # )

            # fine-grained records
            # _, test_acc = self.model_evaluate(model, test_data_loader, criterion)
            # self.tensorboard.add_scalar(
            #     "{} - client {} Test Accuracy".format(self.fusion, client_id),
            #     test_acc,
            #     round_idx * self.local_epochs + _epoch,
            # )
            # self.tensorboard.flush()

        # --- Post-training evaluation & attack logic ---
        if self.is_mvtec:
            # Track average training loss across all local epochs
            train_loss = np.mean(epoch_losses) if epoch_losses else 0.0

            if (
                self.attacker_strategy != "none"
                and client_id in self.attacker_list
                and round_idx >= self.attack_start_round
            ):
                logger.info(f"client {client_id} is attacker, applying {self.attacker_strategy}")
                crafted_model = self._apply_attack(model, round_idx, client_id)
                return crafted_model, {"train_loss": train_loss}

            return model, {"train_loss": train_loss}
        else:
            # Original classification datasets
            if (
                self.attacker_strategy == "model_poisoning_ipm"
                and client_id in self.attacker_list
                and round_idx >= self.attack_start_round
            ):
                logger.info(f"client {client_id} is attacker, start poisoning model")
                crafted_model = ipm_attack_craft_model(
                    self.server_model.to(self.device), model.to(self.device)
                )
                _, _test_acc = self.model_evaluate(
                    crafted_model, test_data_loader, criterion
                )
                _train_loss, _ = self.model_evaluate(
                    crafted_model, train_data_loader, criterion
                )
                return crafted_model, {"train_loss": _train_loss, "test_acc": _test_acc}
            elif (
                self.attacker_strategy == "model_poisoning_scaling"
                and client_id in self.attacker_list
                and round_idx >= self.attack_start_round
            ):
                logger.info(f"client {client_id} is attacker, start poisoning model")
                crafted_model = scaling_attack(model.to(self.device))
                _, _test_acc = self.model_evaluate(
                    crafted_model, test_data_loader, criterion
                )
                _train_loss, _ = self.model_evaluate(
                    crafted_model, train_data_loader, criterion
                )
                return crafted_model, {"train_loss": _train_loss, "test_acc": _test_acc}
            elif (
                self.attacker_strategy == "model_poisoning_alie"
                and client_id in self.attacker_list
                and round_idx >= self.attack_start_round
            ):
                logger.info(f"client {client_id} is attacker, start poisoning model")
                crafted_model = alie_attack(model.to(self.device))
                _, _test_acc = self.model_evaluate(
                    crafted_model, test_data_loader, criterion
                )
                _train_loss, _ = self.model_evaluate(
                    crafted_model, train_data_loader, criterion
                )
                return crafted_model, {"train_loss": _train_loss, "test_acc": _test_acc}
            elif (
                self.attacker_strategy != "none"
                and client_id in self.attacker_list
                and round_idx >= self.attack_start_round
            ):
                logger.info(f"client {client_id} is attacker, start poisoning model")
                crafted_model = poison_attack(self.attacker_strategy, model.to(self.device))
                _, _test_acc = self.model_evaluate(
                    crafted_model, test_data_loader, criterion
                )
                _train_loss, _ = self.model_evaluate(
                    crafted_model, train_data_loader, criterion
                )
                return crafted_model, {"train_loss": _train_loss, "test_acc": _test_acc}
            else:
                _test_loss, _test_acc = self.model_evaluate(
                    model, test_data_loader, criterion
                )
                _train_loss, _train_acc = self.model_evaluate(
                    model, train_data_loader, criterion
                )
                return model, {"train_loss": _train_loss, "test_acc": _test_acc}

    def _apply_attack(self, model: nn.Module, round_idx: int, client_id: int) -> nn.Module:
        """Apply the configured attack strategy to the model (MVTec AD path)."""
        if self.attacker_strategy == "model_poisoning_ipm":
            return ipm_attack_craft_model(
                self.server_model.to(self.device), model.to(self.device)
            )
        elif self.attacker_strategy == "model_poisoning_scaling":
            return scaling_attack(model.to(self.device))
        elif self.attacker_strategy == "model_poisoning_alie":
            return alie_attack(model.to(self.device))
        else:
            return poison_attack(self.attacker_strategy, model.to(self.device))

    def _batch_records_debug(
        self,
        epoch: int,
        batch_idx: int,
        size_total_data: int,
        size_data: int,
        size_batch: int,
        loss: Any,
    ) -> None:
        if batch_idx % 10 == 0:
            logger.debug(
                "train epoch: {} [{}/{} ({:.0f}%)]\t training loss: {:.6f}".format(
                    epoch,
                    batch_idx * size_data,
                    size_total_data,
                    100.0 * batch_idx / size_batch,
                    loss.item(),
                )
            )

    def get_optimizer(self, model: nn.Module) -> optim.Optimizer:
        if self.optimizer == "adam":
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=self.learning_rate,
                weight_decay=self.regularization,
            )
        elif self.optimizer == "amsgrad":
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=self.learning_rate,
                weight_decay=self.regularization,
                amsgrad=True,
            )
        elif self.optimizer == "sgd":
            optimizer = optim.SGD(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=self.regularization,
            )
        return optimizer

    def model_evaluate(
        self,
        model: nn.Module,
        data_loader: data.DataLoader,
        criterion: nn.CrossEntropyLoss,
    ) -> tuple:
        model.eval()

        loss = 0
        correct = 0
        with torch.no_grad():
            model.to(self.device)
            for _data, _targets in data_loader:
                data, targets = _data.to(self.device), _targets.to(self.device)
                outputs = model(data)
                loss += criterion(outputs, targets).item()
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == targets).sum().item()

        loss /= len(data_loader)
        accuracy = 100.0 * correct / len(data_loader.dataset)
        return loss, accuracy

    # ------------------------------------------------------------------
    # MVTec AD evaluation utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
        """Compute ROC AUC for anomaly detection.

        Args:
            scores: 1-D array of anomaly scores (higher = more anomalous)
            labels: 1-D array of binary labels (0=normal, 1=anomaly)
        """
        if len(np.unique(labels)) < 2:
            return 0.5  # only one class present

        desc = np.argsort(scores, kind="mergesort")[::-1]
        labels = labels[desc].astype(np.float64)

        tps = np.cumsum(labels)
        fps = np.cumsum(1.0 - labels)

        tpr = tps / (tps[-1] + 1e-12)
        fpr = fps / (fps[-1] + 1e-12)

        # Manual trapezoidal integration (avoids deprecated np.trapz)
        return float(np.trapz(tpr, fpr))

    @staticmethod
    def _compute_ap(scores: np.ndarray, labels: np.ndarray) -> float:
        """Compute Average Precision (area under PR curve)."""
        if len(np.unique(labels)) < 2:
            return float(labels.mean())

        desc = np.argsort(scores, kind="mergesort")[::-1]
        labels = labels[desc].astype(np.float64)

        cum_tp = np.cumsum(labels)
        precision = cum_tp / (np.arange(len(labels)) + 1)
        recall = cum_tp / (cum_tp[-1] + 1e-12)

        # Numerical integration of the PR curve
        ap = 0.0
        for i in range(len(recall) - 1):
            ap += (recall[i + 1] - recall[i]) * max(precision[i], precision[i + 1])
        return float(ap)

    @staticmethod
    def _compute_best_f1(scores: np.ndarray, labels: np.ndarray) -> float:
        """Compute best F1 by sweeping thresholds on the PR curve."""
        if len(np.unique(labels)) < 2:
            return 0.0

        desc = np.argsort(scores, kind="mergesort")[::-1]
        labels = labels[desc].astype(np.float64)

        cum_tp = np.cumsum(labels)
        total_pos = cum_tp[-1]
        if total_pos == 0:
            return 0.0

        precision = cum_tp / (np.arange(len(labels)) + 1)
        recall = cum_tp / total_pos

        f1_scores = 2.0 * precision * recall / (precision + recall + 1e-12)
        return float(np.max(f1_scores))

    def evaluate_mvtec_ad(
        self, model: nn.Module, data_loader: data.DataLoader
    ) -> Dict[str, float]:
        """Evaluate model on MVTec AD test set and return AUROC etc.

        Returns dict with keys: auroc, ap, f1, accuracy, loss
        """
        model.eval()
        criterion = nn.BCEWithLogitsLoss().to(self.device)

        all_scores = []
        all_labels = []
        total_loss = 0.0

        with torch.no_grad():
            model.to(self.device)
            for batch_data in data_loader:
                data = batch_data[0].to(self.device)
                targets = batch_data[1].to(self.device).float()

                outputs = model(data).squeeze(-1)
                loss = criterion(outputs, targets)
                total_loss += loss.item()

                scores = torch.sigmoid(outputs).cpu().numpy()
                all_scores.extend(scores.tolist())
                all_labels.extend(targets.cpu().numpy().tolist())

        scores_arr = np.array(all_scores)
        labels_arr = np.array(all_labels).astype(np.int64)

        auroc = self._compute_auroc(scores_arr, labels_arr)
        ap = self._compute_ap(scores_arr, labels_arr)
        f1 = self._compute_best_f1(scores_arr, labels_arr)

        # Accuracy at threshold 0.5 for reference
        preds = (scores_arr >= 0.5).astype(np.int64)
        accuracy = (preds == labels_arr).mean()

        return {
            "auroc": auroc,
            "ap": ap,
            "f1": f1,
            "accuracy": accuracy,
            "loss": total_loss / max(len(data_loader), 1),
        }

    def get_criterion(self) -> nn.Module:
        """Return the appropriate loss criterion for the current dataset."""
        if self.is_mvtec:
            return nn.BCEWithLogitsLoss().to(self.device)
        else:
            return nn.CrossEntropyLoss().to(self.device)

    def quick_evaluate_loss_mvtec(
        self, model: nn.Module, data_loader: data.DataLoader
    ) -> float:
        """Lightweight BCE loss evaluation for MVTec AD — no AUROC, fast path."""
        model.eval()
        criterion = nn.BCEWithLogitsLoss().to(self.device)
        total_loss = 0.0
        with torch.no_grad():
            model.to(self.device)
            for batch_data in data_loader:
                data = batch_data[0].to(self.device)
                targets = batch_data[1].to(self.device).float()
                outputs = model(data).squeeze(-1)
                total_loss += criterion(outputs, targets).item()
        return total_loss / max(len(data_loader), 1)

    def _save_checkpoint(self, round_idx: int, auroc: float) -> None:
        """Save best model checkpoint for MVTec AD."""
        import os as _os
        _os.makedirs(self.dir_model, exist_ok=True)
        ckpt_path = _os.path.join(
            self.dir_model,
            f"mvtec_ad_best_r{round_idx}_auroc{auroc:.4f}.pth"
        )
        torch.save(self.server_model.state_dict(), ckpt_path)
        logger.info(f"Best checkpoint saved: {ckpt_path}")

    # def aggregate_model(self, round_idx: int, model_updates: dict) -> Dict[str, Any]:
    #     logger.info("start model aggregation...fusion method: {}".format(self.fusion))
    #
    #     if self.fusion == "average":
    #         average_params = fusion_avg(model_updates)
    #         return average_params
    #     elif self.fusion == "fedavg":
    #         data_sizes = {
    #             p_id: sum(len(batch[0]) for batch in self.client_data_loader[p_id][0])
    #             for p_id in self.round_client_list[round_idx]
    #         }
    #         logger.debug("data sizes: {}".format(data_sizes))
    #         weighted_avg_params = fusion_fedavg(model_updates, data_sizes)
    #         return weighted_avg_params
    #     elif self.fusion == "krum":
    #         # max_expected_adversaries = int(self.attacker_ratio * self.num_clients)
    #         max_expected_adversaries = int(self.attacker_ratio * len(model_updates))
    #         krum_params = fusion_krum(
    #             model_updates, max_expected_adversaries, self.device
    #         )
    #         return krum_params
    #     elif self.fusion == "median":
    #         median_params = fusion_median(model_updates, device=self.device)
    #         return median_params
    #     elif self.fusion == "clipping_median":
    #         median_clipping_params = fusion_clipping_median(
    #             model_updates, clipping_threshold=0.1, device=self.device
    #         )
    #         return median_clipping_params
    #     elif self.fusion == "trimmed_mean":
    #         trimmed_mean_params = fusion_trimmed_mean(
    #             model_updates, trimmed_ratio=0.1, device=self.device
    #         )
    #         return trimmed_mean_params
    #     elif self.fusion == "cos_defense":
    #         weighted_params = fusion_cos_defense(self.server_model, model_updates)
    #         return weighted_params
    #     elif self.fusion == "dual_defense":
    #         logger.info("start hyper-guard fusion with epsilon {}".format(self.epsilon))
    #         lst_round_attackers = intersection_of_lists(
    #             list(model_updates.keys()), self.attacker_list
    #         )
    #         logger.info(f"round {round_idx} attackers: {lst_round_attackers}")
    #         data_sizes = {
    #             p_id: sum(len(batch[0]) for batch in self.client_data_loader[p_id][0])
    #             for p_id in self.round_client_list[round_idx]
    #         }
    #         fused_params = fusion_dual_defense(
    #             self.server_model,
    #             model_updates,
    #             data_sizes,
    #             epsilon=self.epsilon,
    #         )
    #         return fused_params
    #     else:
    #         raise ValueError("Invalid fusion method")

    # def aggregate_model(self, round_idx: int, model_updates: dict) -> Dict[str, Any]:
    #     logger.info("start model aggregation...fusion method: {}".format(self.fusion))
    #
    #     if self.fusion == "average":
    #         average_params = fusion_avg(model_updates)
    #         return average_params
    #
    #     elif self.fusion == "fedavg":
    #         data_sizes = {
    #             p_id: sum(len(batch[0]) for batch in self.client_data_loader[p_id][0])
    #             for p_id in self.round_client_list[round_idx]
    #         }
    #         logger.debug("data sizes: {}".format(data_sizes))
    #         weighted_avg_params = fusion_fedavg(model_updates, data_sizes)
    #         return weighted_avg_params
    #
    #     elif self.fusion == "krum":
    #         max_expected_adversaries = int(self.attacker_ratio * len(model_updates))
    #         krum_params = fusion_krum(
    #             model_updates, max_expected_adversaries, self.device
    #         )
    #         return krum_params
    #
    #     elif self.fusion == "median":
    #         median_params = fusion_median(model_updates, device=self.device)
    #         return median_params
    #
    #     elif self.fusion == "clipping_median":
    #         median_clipping_params = fusion_clipping_median(
    #             model_updates, clipping_threshold=0.1, device=self.device
    #         )
    #         return median_clipping_params
    #
    #     elif self.fusion == "trimmed_mean":
    #         trimmed_mean_params = fusion_trimmed_mean(
    #             model_updates, trimmed_ratio=0.1, device=self.device
    #         )
    #         return trimmed_mean_params
    #
    #     elif self.fusion == "cos_defense":
    #         weighted_params = fusion_cos_defense(self.server_model, model_updates)
    #         return weighted_params
    #
    #     elif self.fusion == "dual_defense":
    #         logger.info("start secure robust fusion with epsilon {}".format(self.epsilon))
    #         data_sizes = {
    #             p_id: sum(len(batch[0]) for batch in self.client_data_loader[p_id][0])
    #             for p_id in self.round_client_list[round_idx]
    #         }
    #
    #         fused_params = fusion_dual_defense(
    #             self.server_model,
    #             model_updates,
    #             data_sizes,
    #             epsilon=self.epsilon,
    #         )
    #
    #         # Optional post-aggregation clipping to harden against extreme updates.
    #         if self.attacker_strategy is not None and self.attacker_strategy != "none":
    #             clipped = copy.deepcopy(fused_params)
    #             for key in clipped.keys():
    #                 clipped[key] = torch.clamp(clipped[key], -0.2, 0.2)
    #             fused_params = clipped
    #
    #         return fused_params
    #
    #     else:
    #         raise ValueError("Invalid fusion method")
    def aggregate_model(self, round_idx: int, model_updates: dict) -> Dict[str, Any]:
        logger.info("start model aggregation...fusion method: {}".format(self.fusion))

        if self.fusion == "average":
            return fusion_avg(model_updates)

        elif self.fusion == "fedavg":
            data_sizes = {
                p_id: sum(len(batch[0]) for batch in self.client_data_loader[p_id][0])
                for p_id in self.round_client_list[round_idx]
            }
            return fusion_fedavg(model_updates, data_sizes)

        elif self.fusion == "krum":
            max_expected_adversaries = int(self.attacker_ratio * len(model_updates))
            return fusion_krum(model_updates, max_expected_adversaries, self.device)

        elif self.fusion == "median":
            return fusion_median(model_updates, device=self.device)

        elif self.fusion == "clipping_median":
            return fusion_clipping_median(model_updates, clipping_threshold=0.1, device=self.device)

        elif self.fusion == "trimmed_mean":
            return fusion_trimmed_mean(model_updates, trimmed_ratio=0.1, device=self.device)

        elif self.fusion == "cos_defense":
            return fusion_cos_defense(self.server_model, model_updates)

        elif self.fusion == "dual_defense":
            logger.info("start secure robust fusion with epsilon {}".format(self.epsilon))
            data_sizes = {
                p_id: sum(len(batch[0]) for batch in self.client_data_loader[p_id][0])
                for p_id in self.round_client_list[round_idx]
            }
            return fusion_dual_defense(
                self.server_model,
                model_updates,
                data_sizes,
                epsilon=self.epsilon,
            )

        else:
            raise ValueError("Invalid fusion method")

