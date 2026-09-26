# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

__all__ = ["DIFF_GRM", "TIGER"]


def __getattr__(name):
    if name == "DIFF_GRM":
        from genrec.models.DIFF_GRM.model import DIFF_GRM

        return DIFF_GRM
    if name == "TIGER":
        from genrec.models.TIGER.model import TIGER

        return TIGER
    raise AttributeError(name)

