# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse

from genrec.pipeline import Pipeline
from genrec.utils import parse_command_line_args


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--model',
        type=str,
        default='TIGER',
        choices=['TIGER', 'DIFF_GRM'],
    )
    parser.add_argument('--dataset', type=str, default='AmazonReviews2014', help='Dataset name')
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint path')
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='Skip training and evaluate the supplied checkpoint on test only',
    )
    parser.add_argument(
        '--eval-beam-size',
        '--eval_beam_size',
        dest='eval_beam_size',
        type=int,
        default=None,
        help='Override test beam width for checkpoint evaluation',
    )
    parser.add_argument('--config-file', type=str, default=None, help='Shared experiment YAML')
    return parser.parse_known_args()


if __name__ == '__main__':
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)
    if args.eval_only:
        command_line_configs['eval_only'] = True
    if args.eval_beam_size is not None:
        command_line_configs['eval_beam_size'] = args.eval_beam_size

    pipeline = Pipeline(
        model_name=args.model,
        dataset_name=args.dataset,
        checkpoint_path=args.checkpoint,
        config_dict=command_line_configs,
        config_file=args.config_file,
    )
    pipeline.run()
