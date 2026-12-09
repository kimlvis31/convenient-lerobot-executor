"""Model families and their native action-generation boundaries.

Inspected source: huggingface/lerobot@145cc7ea53e5864bd5efec4e9bb70ee799e47bd8,
src/lerobot/policies/<policy>/modeling_<policy>.py and the cores they call.
TinyVLA uses the worker shipped in externals/TinyVLA. These rules partition
parameter *owners*. Actual participation must be observed during prediction.
"""

from __future__ import annotations

# Match complete path components. Order more specific rules before their parents.
def _rules(*entries):
    return tuple((prefix, label) for label, paths in entries for prefix in paths.split())


_INPUT_OUTPUT = ("Input / output projections",
                 "model.state_proj model.action_in_proj model.action_out_proj model.action_time_mlp_in "
                 "model.action_time_mlp_out model.time_mlp_in model.time_mlp_out model.proprio_history_proj")
_PI = _rules(("Vision-language backbone", "model.paligemma_with_expert.paligemma"),
             ("Action expert", "model.paligemma_with_expert.gemma_expert"), _INPUT_OUTPUT)
_WALL = _rules(("Vision encoder", "model.visual"), ("Action processor", "model.action_preprocessor"),
               ("Decoder and routed experts", "model.model"), ("Language head", "model.lm_head"))

COMPONENT_RULES = {
    "act": _rules(("Vision backbone", "model.backbone"), ("Latent encoder", "model.vae_encoder"),
                  ("Observation encoder", "model.encoder"), ("Action decoder", "model.decoder"),
                  ("Action head", "model.action_head")),
    "diffusion": _rules(("Image encoder", "diffusion.rgb_encoder"), ("Action denoiser", "diffusion.unet")),
    "dm05": _rules(("Vision-language backbone", "model.model.vlm"), ("Action expert", "model.model.action_expert"),
                   ("Action / time projections", "model.model.action_in_proj model.model.action_out_proj "
                    "model.model.time_mlp_in model.model.time_mlp_out")),
    "eo1": _rules(("Vision-language backbone", "model.vlm_backbone"), _INPUT_OUTPUT),
    "evo1": _rules(("Vision-language embedder", "model.embedder"), ("Flow action head", "model.action_head")),
    "fastwam": _rules(("Video expert", "model.mot.mixtures.video model.video_expert"),
                      ("Action expert", "model.mot.mixtures.action model.action_expert"),
                      ("Fusion", "model.mot model.dit"), ("Video autoencoder", "model.vae"),
                      ("Text encoder", "model.text_encoder"), ("Proprioception encoder", "model.proprio_encoder")),
    "fineart_vla": _PI,
    "flux3": _rules(("Video autoencoder", "frozen.video_vae"), ("Text encoder", "frozen.text_encoder"),
                    ("Joint video-action denoiser", "dit")),
    "gaussian_actor": _rules(("Observation encoder", "encoder_actor encoder_critic actor.encoder discrete_critic.encoder"),
                             ("Actor", "actor"), ("Discrete critic", "discrete_critic")),
    "groot": _rules(("Multimodal backbone", "_groot_model.backbone"),
                    ("Action head", "_groot_model.action_head")),
    "lawam": _rules(("Vision-language backbone", "model.policy_backend.vlm"),
                    ("Latent action model", "model.policy_backend.lam"), ("Latent bridge", "model.policy_backend.vlm_to_lam"),
                    ("Flow action head", "model.policy_backend.flow model.policy_backend.flow_action_query")),
    "lingbot_va": _rules(("Video-action transformer", "transformer"),
                         ("Video autoencoder", "_frozen.vae _frozen.streaming_vae_half"),
                         ("Text encoder", "_frozen.text_encoder")),
    "lingbot_vla_v2": _rules(("Vision-language backbone", "model.qwenvl_with_expert.qwenvl"),
                             ("Action expert", "model.qwenvl_with_expert.qwen_expert"), _INPUT_OUTPUT),
    "longwam": _rules(("Video transformer", "dit.video"), ("Action expert", "dit.action"),
                      ("Video autoencoder", "vae"), ("Text encoder", "text_encoder"),
                      ("Proprioception encoder", "proprio_encoder")),
    "molmoact2": _rules(("Vision backbone", "model.model.vision_backbone"),
                        ("Language transformer", "model.model.transformer"), ("Action expert", "model.model.action_expert"),
                        ("Language / token head", "model.lm_head")),
    "multi_task_dit": _rules(("Vision encoder", "observation_encoder.vision_encoders observation_encoder.vision_encoder"),
                             ("Text encoder", "observation_encoder.text_encoder"),
                             ("Observation encoder", "observation_encoder"), ("Action denoiser", "noise_predictor")),
    "pi0": _PI, "pi05": _PI,
    "pi0_fast": _rules(("Vision tower", "model.paligemma_with_expert.paligemma.model.vision_tower"),
                       ("Multimodal projector", "model.paligemma_with_expert.paligemma.model.multi_modal_projector"),
                       ("Token generator", "model.paligemma_with_expert.paligemma")),
    "smolvla": _rules(("Vision-language backbone", "model.vlm_with_expert.vlm"),
                      ("Action expert", "model.vlm_with_expert.lm_expert"), _INPUT_OUTPUT),
    "tdmpc": _rules(("Observation encoder", "model._encoder"), ("Latent dynamics", "model._dynamics"),
                    ("Reward model", "model._reward"), ("Policy", "model._pi"),
                    ("Value functions", "model._Qs model._V"), ("Target model", "model_target")),
    "tinyvla": _rules(("Vision tower", "gpt_neox.vision_tower"), ("Multimodal projector", "gpt_neox.mm_projector"),
                      ("Language backbone", "gpt_neox"), ("Action head", "embed_out"),
                      ("Action projection", "proj_to_action")),
    "vla_jepa": _rules(("Vision-language backbone", "model.qwen"), ("Action expert", "model.action_model")),
    "vqbet": _rules(("Vision encoder", "vqbet.rgb_encoder"), ("Action codebook / codec", "vqbet.action_head.vqvae_model"),
                    ("Action head", "vqbet.action_head"), ("Policy transformer", "vqbet.policy"),
                    ("Input projections", "vqbet.state_projector vqbet.rgb_feature_projector")),
    "wall_oss_05": _WALL, "wall_x": _WALL,
    "xvla": _rules(("Vision-language backbone", "model.vlm"), ("Action transformer", "model.transformer")),
}

POLICY_NAMES = tuple(sorted(COMPONENT_RULES))

# predict_action_chunk for these models reads already-populated internal queues.
# A native select_action immediately after reset populates them and runs genuine
# generation once. The returned first action is not mislabeled as a whole chunk.
_QUEUED = frozenset(("diffusion", "multi_task_dit", "tdmpc", "vqbet"))


def component_for(policy_name, parameter_name, descriptor=None):
    """Assign an exclusive component, retaining visible ownership of unknown weights."""
    path = ".".join(part for part in parameter_name.split(".") if part != "_orig_mod")
    # PEFT model wrappers prepend base_model.model to the wrapped policy or inner model.
    path = path.removeprefix("base_model.model.").replace(".base_model.model.", ".")
    rules = COMPONENT_RULES.get(policy_name)
    if rules is None:
        components = (descriptor or {}).get("components", {})
        rules = (COMPONENT_RULES[components] if isinstance(components, str)
                 else sorted(components.items(), key=lambda item: -len(item[0])))
    for prefix, label in rules:
        if path == prefix or path.startswith(prefix + "."):
            return label
    parts = path.split(".")
    while len(parts) > 1 and parts[0] in {"model", "module", "policy", "_groot_model", "vqbet"}:
        parts = parts[1:]
    return f"Other / {parts[0]}"


def process_boundary(policy_name):
    return "external_worker" if policy_name == "tinyvla" else "in_process"


def prediction_unit(policy_name, descriptor=None):
    if policy_name not in COMPONENT_RULES and (descriptor or {}).get("prediction") != "action_chunk":
        return "one fresh select_action call after reset"
    if policy_name == "gaussian_actor":
        return "one single-action prediction"
    if policy_name in _QUEUED:
        return "one fresh online policy call (empty action queue; returns first action)"
    return "one fresh action-chunk prediction"


def predict_once(policy_name, policy, batch, descriptor=None):
    """Predict with a real processed observation. Caller resets native state before each sample."""
    if (policy_name == "gaussian_actor" or policy_name in _QUEUED
            or policy_name not in COMPONENT_RULES and (descriptor or {}).get("prediction") != "action_chunk"):
        return policy.select_action(dict(batch))
    return policy.predict_action_chunk(dict(batch))


def extra_parameter_roots(policy_name, policy):
    """Frozen inference components deliberately omitted from the policy module registry.

    Resolve after warm-up, since LingBot-VA initializes its encoders lazily.
    No state mutation or double inclusion of the alias to the main streaming VAE.
    """
    if policy_name == "flux3":
        vae = policy.frozen.video_vae
        yield "frozen.video_vae", getattr(vae, "module", vae)
        yield "frozen.text_encoder", policy.frozen.text_encoder
    elif policy_name == "lingbot_va":
        frozen = policy._frozen
        if not frozen:
            raise ValueError("LingBot-VA frozen components are not initialized; run a warm-up prediction first.")
        yield "_frozen.vae", frozen["vae"]
        yield "_frozen.text_encoder", frozen["text_encoder"]
        if "streaming_vae_half" in frozen:
            yield "_frozen.streaming_vae_half", frozen["streaming_vae_half"].vae
    elif policy_name == "fastwam":
        yield "model.vae", policy.model.vae
        if policy.model.text_encoder is not None:
            yield "model.text_encoder", policy.model.text_encoder
