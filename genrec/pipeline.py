# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from logging import getLogger
from typing import Union
import torch
import os
from accelerate import Accelerator
from torch.utils.data import DataLoader

from genrec.dataset import AbstractDataset
from genrec.model import AbstractModel
from genrec.tokenizer import AbstractTokenizer
from genrec.utils import get_config, init_seed, init_logger, init_device, \
    get_dataset, get_tokenizer, get_model, get_trainer, log
from genrec.models.shared.decoder import decoder_state_sha256
from genrec.models.shared.history_encoder import encoder_state_sha256


class Pipeline:
    def __init__(
        self,
        model_name: Union[str, AbstractModel],
        dataset_name: Union[str, AbstractDataset],
        checkpoint_path: str = None,
        tokenizer: AbstractTokenizer = None,
        trainer = None,
        config_dict: dict = None,
        config_file: str = None,
    ):
        self.config = get_config(
            model_name=model_name,
            dataset_name=dataset_name,
            config_file=config_file,
            config_dict=config_dict
        )
        # Automatically set devices and ddp
        self.config['device'], self.config['use_ddp'] = init_device() 
        self.checkpoint_path = checkpoint_path

        # Accelerator
        self.project_dir = os.path.join(
            self.config['tensorboard_log_dir'],
            self.config["dataset"],
            self.config["model"]
        )
        self.accelerator = Accelerator(
            log_with='tensorboard',
            project_dir=self.project_dir,
            gradient_accumulation_steps=int(
                self.config.get('gradient_accumulation_steps', 1)
            ),
        )
        self.config['accelerator'] = self.accelerator

        # Seed and Logger
        init_seed(self.config['rand_seed'], self.config['reproducibility'])
        init_logger(self.config)
        self.logger = getLogger()
        self.log(f'Device: {self.config["device"]}')

        # Dataset
        self.raw_dataset = get_dataset(dataset_name)(self.config)
        self.log(self.raw_dataset)
        self.split_datasets = self.raw_dataset.split()

        # Tokenizer
        if tokenizer is not None:
            self.tokenizer = tokenizer(self.config, self.raw_dataset)
        else:
            assert isinstance(model_name, str), (
                'Tokenizer must be provided if model_name is not a string.'
            )
            self.tokenizer = get_tokenizer(model_name)(self.config, self.raw_dataset)
        self.tokenized_datasets = self.tokenizer.tokenize(self.split_datasets)

        # Model
        with self.accelerator.main_process_first():
            # Tokenizer cache hits and SID generation consume different RNG streams.
            # Reset immediately before model construction so paired encoders match.
            init_seed(
                self.config.get('model_seed', self.config['rand_seed']),
                self.config['reproducibility'],
            )
            self.model = get_model(model_name)(
                self.config, self.raw_dataset, self.tokenizer
            )
            if checkpoint_path is not None:
                checkpoint = torch.load(
                    checkpoint_path, map_location='cpu'
                )
                self.model.load_state_dict(checkpoint)
                del checkpoint
                self.log(f'Loaded model checkpoint from {checkpoint_path}')
        self.log(self.model)
        self.log(self.model.n_parameters)
        if hasattr(self.model, 'history_encoder'):
            self.encoder_sha256 = encoder_state_sha256(self.model.history_encoder)
            encoder_type = self.config.get("history_encoder_type", "item_transformer")
            self.log(
                f"Shared history encoder ({encoder_type}) SHA256: "
                f"{self.encoder_sha256}"
            )
        else:
            self.encoder_sha256 = None
        if hasattr(self.model, 'decoder_blocks'):
            self.decoder_sha256 = decoder_state_sha256(
                self.model.decoder_blocks,
                self.model.ln_f,
                self.model.output_adapter,
            )
            self.log(
                "Shared aligned decoder "
                f"({self.config.get('decoder_backend', 'aligned_custom')}) "
                f"SHA256: {self.decoder_sha256}"
            )
        else:
            self.decoder_sha256 = None

        # Trainer
        if trainer is not None:
            self.trainer = trainer
        else:
            self.trainer = get_trainer(model_name)(self.config, self.model, self.tokenizer)

    def run(self):
        test_dataloader = DataLoader(
            self.tokenized_datasets['test'],
            batch_size=self.config['eval_batch_size'],
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn['test']
        )

        if bool(self.config.get('eval_only', False)):
            if self.checkpoint_path is None:
                raise ValueError('--eval-only requires --checkpoint')
            self.model, test_dataloader = self.accelerator.prepare(
                self.model, test_dataloader
            )
            self.trainer.model = self.model
            self.log(
                f'Evaluating checkpoint on test only: {self.checkpoint_path}'
            )
            test_results = self.trainer.evaluate(test_dataloader, split='test')
            self.log(f'Test Results: {test_results}')
            self.trainer.end()
            return {
                'best_epoch': None,
                'best_val_score': None,
                'test_results': test_results,
                'encoder_sha256': self.encoder_sha256,
            }

        # Training and validation loaders are unnecessary in eval-only mode.
        train_dataloader = DataLoader(
            self.tokenized_datasets['train'],
            batch_size=self.config['train_batch_size'],
            shuffle=True,
            collate_fn=self.tokenizer.collate_fn['train']
        )
        val_dataloader = DataLoader(
            self.tokenized_datasets['val'],
            batch_size=self.config['eval_batch_size'],
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn['val']
        )

        best_epoch, best_val_score = self.trainer.fit(train_dataloader, val_dataloader)

        self.accelerator.wait_for_everyone()
        self.model = self.accelerator.unwrap_model(self.model)
        if self.checkpoint_path is None:
            self.model.load_state_dict(
                torch.load(self.trainer.saved_model_ckpt, map_location="cpu")
            )

        self.model, test_dataloader = self.accelerator.prepare(
            self.model, test_dataloader
        )
        if self.accelerator.is_main_process and self.checkpoint_path is None:
            self.log(f'Loaded best model checkpoint from {self.trainer.saved_model_ckpt}')

        self.trainer.model = self.model
        test_results = self.trainer.evaluate(test_dataloader)

        if self.accelerator.is_main_process:
            for key in test_results:
                self.accelerator.log({f'Test_Metric/{key}': test_results[key]})
        self.log(f'Test Results: {test_results}')

        self.trainer.end()
        return {
            'best_epoch': best_epoch,
            'best_val_score': best_val_score,
            'test_results': test_results,
            'encoder_sha256': self.encoder_sha256,
        }

    def log(self, message, level='info'):
        return log(message, self.config['accelerator'], self.logger, level=level)
