"""The fixed 58-run matrix. All run IDs are zero-based."""
from dataclasses import dataclass

from data import MANIFEST


@dataclass(frozen=True)
class Task:
    dataset: str
    method: str
    weight: int | None = None

    @property
    def sid(self):
        return "opq" if self.weight is None else "parallel_vae"

    @property
    def name(self):
        suffix = "" if self.weight is None else f"_h{self.weight}"
        return f"{self.dataset}_{self.method}{suffix}"


DATASETS = ("beauty", "sports", "toys", "microlens50k")
HISTORY = ("lladarec", "encoder-ar", "t5-2x2")
OPQ = ("guided", "ar", "ddm-1", "repeated-4", "ddm-4", "random-nested",
       "mdgr-random", "mdgr")
TASKS = (
    [Task("microlens50k", m, w) for w in range(6) for m in HISTORY]
    + [Task(d, "maskgr", w) for d in DATASETS for w in (0, 1)]
    + [Task(d, m) for d in DATASETS for m in OPQ]
)


def settings(task, seed):
    micro = task.dataset == "microlens50k"
    decoder = task.sid == "opq"
    width = 13 if micro else (50 if decoder else 20)
    minimum = 2 if decoder and not micro else 1
    effective = 512 if micro and decoder else 1024
    return dict(
        dataset=task.dataset, method=task.method, sid=task.sid,
        sid_sha256=MANIFEST[task.dataset][task.sid + "_sha256"],
        input_sha256=MANIFEST[task.dataset]["file_sha256"],
        history_weight=task.weight, history=width, min_history=minimum,
        effective_batch=effective, epochs=150, first_validation=20,
        val_beam=32, test_beam=256, seed=seed,
        lr=(0.0075 if task.dataset == "sports" else 0.01) if decoder else 0.0003,
        weight_decay=0.0 if decoder else 0.035,
        warmup_steps=10000 if decoder else None, warmup_fraction=None if decoder else 0.1,
        label_smoothing=0.2 if decoder and not task.method.startswith("mdgr") else 0.0,
    )


def build_model(task, cfg, catalog, device):
    from backbones.LLaDARec.model import LLaDARec
    from backbones.MaskGR.model import MaskGR
    from backbones.TIGERLLaDAEncoderOnly.model import TIGERLLaDAEncoderOnly
    from backbones.TIGERT5EncoderHistory.model import TIGERT5EncoderHistory
    from backbones.DIFF_GRM.model import DIFF_GRM
    from backbones.MDGR.model import MDGR
    from backbones.TIGER.model import TIGER

    method = task.method
    common = dict(device=device, rand_seed=cfg["seed"], n_digit=4, codebook_size=256)
    if task.sid == "parallel_vae":
        cls = {"lladarec": LLaDARec, "encoder-ar": TIGERLLaDAEncoderOnly,
               "t5-2x2": TIGERT5EncoderHistory, "maskgr": MaskGR}[method]
        common.update(
            max_item_seq_len=cfg["history"], his_mask_w=task.weight,
            history_aux_scope="history_and_target", d_model=256, mlp_ratio=4,
            n_heads=4, n_kv_heads=4, n_layers=4, temperature=1., dropout_rate=0.1,
            bias_for_layer_norm=False, layer_norm_type="rms", activation_type="silu",
            block_type="llama", init_fn="mitchell", rope=False, rope_theta=500000.,
            weight_tying=False, gen_steps=4, val_num_beams=cfg["val_beam"],
            num_beams=cfg["test_beam"], decode_constraint="global",
            t5_d_model=256, t5_num_heads=4, t5_d_kv=64, t5_d_ff=1415,
            t5_num_layers=2, t5_num_decoder_layers=2, feed_forward_proj="relu",
        )
    else:
        cls = DIFF_GRM
        common.update(
            max_hist_len=cfg["history"], max_history_len=cfg["history"],
            history_encoder_type="item_transformer", item_initializer_std=0.02,
            item_layer_norm_epsilon=1e-5, decoder_backend="aligned_custom",
            decoder_activation="gelu", norm_type="layernorm", norm_eps=1e-5,
            encoder_n_layer=1, decoder_n_layer=4, n_embd=256, n_head=4, n_inner=1024,
            dropout=0.1, attn_pdrop=0.1, resid_pdrop=0.1, share_decoder_output_embedding=True,
            label_smoothing=cfg["label_smoothing"], diffgrm_multiview_reduction="view_mean",
            diffgrm_difficulty_diagnostics=False, diffgrm_training_confidence_stats=False,
            vectorized_beam_search=dict(
                top_k_final=10, neg_inf_fp32=-1e9, neg_inf_fp16=-65504.,
                **{s: dict(beam_act=cfg[s+"_beam"], beam_max=cfg[s+"_beam"],
                           branch_size=cfg[s+"_beam"]) for s in ("val", "test")}),
        )
        if method == "ar":
            cls = TIGER
            common.update(tiger_loss_weighting="none", tiger_catalog_constraint=True,
                          tiger_msp_stats=False, tiger_difficulty_diagnostics=False)
        elif method.startswith("mdgr"):
            cls = MDGR
            common.update(mdgr_mask_count_strategy="curriculum", mdgr_gamma=2.,
                          mdgr_mask_position_strategy="uniform" if method == "mdgr-random" else "history_aware",
                          mdgr_protocol="paper_rules", mdgr_shared_mask_embedding=True,
                          mdgr_use_difficulty_embedding=True, mdgr_loss_reduction="sum",
                          mdgr_parallel_positions=1, mdgr_warmup_steps=0, mdgr_beam_size="shared",
                          mdgr_catalog_constraint=True, mdgr_catalog_backoff=True)
        elif method == "guided":
            common.update(masking_strategy="guided", guided_select="least", guided_steps=4,
                          guided_conf_metric="msp", guided_refresh_each_step=False,
                          diffgrm_guided_position_weighting="nested")
        elif method == "random-nested":
            common.update(masking_strategy="random_nested", random_nested_steps=4,
                          random_nested_seed=cfg["seed"])
        else:
            strategy = "ddm_random_repeated" if method == "repeated-4" else "ddm_random"
            common.update(masking_strategy=strategy, ddm_random_views=1 if method == "ddm-1" else 4,
                          ddm_mask_ratio_min=0., ddm_mask_ratio_max=1.)
    return cls(common, catalog, catalog).to(device)
