# Custom LeRobot policies

Register a trusted policy plugin once in each LeRobot environment that will run it. Restart convLexecutor. The registered policy becomes a native choice for **Training** and **Evaluation**, and appears under **Model Profiling** with a **[Custom Policy]** label. You can use a standard plugin without a convLexecutor configuration file.

Keep each private model in `custom_models/<policy_id>/` under the convLexecutor checkout. Git ignores this directory's contents except for the empty `custom_models/.gitkeep` placeholder. A fresh clone contains no private models. Back them up separately and never force-add them. Existing external model directories are also supported. Keep the per-user registry outside the checkout. Never commit private datasets, saved jobs, personal paths, credentials or run outputs. The names and snippets below are illustrative.

## Create an independent model copy

When the user requests an independent copy of an existing policy, follow these steps before using the setup instructions below.

1. Confirm the source policy, checkpoint revision and intended changes. Preserve the originals. Choose a unique policy ID and create a separate plugin in its private `custom_models/<policy_id>/` folder. Copy the policy-specific configuration, model, processor and core implementation, retaining applicable license notices. Update internal imports to use the copy. Avoid subclassing or importing the original policy implementation. Shared public LeRobot utilities and base interfaces are fine.
2. Copy the checkpoint weights, all shards and indexes, processor files and configuration into a new checkpoint directory under that policy folder as regular files. Resolve source links when copying. Do not use symbolic links or hard links. Verify matching SHA-256 hashes for unchanged files and distinct file identities for source and destination (device and inode on Linux). Confirm that the original files remain unchanged.
3. Change only the copied configuration's policy type and settings explicitly authorized by the user. Check the configuration diff. Preserve the original behavior for unspecified options. Never invent layer-skipping schemes or other experimental settings.
4. Register the plugin and set its local `default_checkpoint` to the copied directory as described below. Keep private source, weights and processors under the ignored policy folder and the local descriptor in your user configuration directory. Verify that the original and copied policies are separate choices and that pressing Enter selects the copy's checkpoint for training initialization, evaluation and profiling.

## 1. Register the external package

For the LeRobot version in the [setup guide](README.md#manual-setup), use an importable package whose installed distribution metadata has the same literal name, including underscores. For example, use `lerobot_policy_lab_policy` for a policy named `lab_policy`. Pick a unique policy ID. Leave built-in names and the bundled TinyVLA adapter reserved.

```text
custom_models/lab_policy/
  checkpoints/base/                    # private model export
  pyproject.toml                       # [project] name = "lerobot_policy_lab_policy"
  src/lerobot_policy_lab_policy/
    __init__.py                        # from .configuration_lab_policy import LabConfig
    configuration_lab_policy.py
    modeling_lab_policy.py
    processor_lab_policy.py
```

Use a literal registration decorator in a `configuration_*.py` file. The package initializer must import the configuration so LeRobot registers it at runtime. A minimal registration outline follows.

```python
from dataclasses import dataclass
from lerobot.configs import PreTrainedConfig

@PreTrainedConfig.register_subclass("lab_policy")
@dataclass
class LabConfig(PreTrainedConfig):
    layer_skip_scheme: str = "first"
    # Implement the required configuration methods for the installed LeRobot version.
```

Implement the matching policy class in the sibling modeling module using LeRobot's naming convention. A class named `LabConfig` maps to `LabPolicy` when replacing the `Config` suffix with `Policy`. Provide the native processor factory and a checkpoint exported with the matching `config.json` type, weights, and saved pre/postprocessor files. The plugin owns the model implementation, including how any skip scheme changes its forward pass.

Install the trusted project in a compatible environment using its normal installation procedure. For example, run the following from the checkout root after installing the dependencies.

```bash
conda activate lerobot
python -m pip install --no-deps --editable ./custom_models/lab_policy
```

The menu scans installed package metadata and source declarations. An entry in the menu confirms discovery only. The selected environment must also import the plugin, resolve its native policy class and support the requested operation. Runtime checks and native commands execute installed plugin code. If an entry is missing, check the distribution name, editable source path, literal decorator and package initializer. Install the plugin in both environments if training and evaluation use different ones.

## 2. Optionally declare local choices and profiling inputs

Use `~/.config/convlexecutor/custom_policies.json` (or `$XDG_CONFIG_HOME/convlexecutor/custom_policies.json`). To choose a different file, set `CONVLEX_CUSTOM_POLICIES` to its absolute path in both the manager and worker environments. The file must be outside this checkout. It describes already installed policies. It cannot install code or register a class.

```json
{
  "policies": {
    "lab_policy": {
      "default_checkpoint": "/absolute/path/to/convLexecutor/custom_models/lab_policy/checkpoints/base",
      "policy_options": {
        "layer_skip_scheme": {
          "label": "Layer Skip Scheme",
          "choices": ["first", "alternate"],
          "default": "first"
        }
      },
      "prediction": "action_chunk",
      "components": {
        "model.encoder": "Encoder",
        "model.action_head": "Action Head"
      },
      "sample": {
        "dataset": "lab/recordings",
        "dataset_root": "/absolute/path/to/recordings",
        "episode": 0,
        "frame": 0
      }
    }
  }
}
```

All fields under the policy ID are optional.

- **default_checkpoint** points to one absolute directory. Inside this checkout both the specified path and its resolved target must stay within `custom_models/<policy_id>/` for the same policy. Other checkout paths and links that leave the policy folder are rejected. You can also specify an existing external directory directly. Use a local export with a readable `config.json` whose `type` matches the policy ID and nonempty, readable `model.safetensors` or an index with all its shards. The inventory checks only the specified directory and does not load tensors or validate processor compatibility. Press Enter to use it for training initialization, evaluation or profiling. You can still choose another checkpoint, enter a path or initialize a new model for training. A missing or invalid default produces an inventory warning and leaves the usual choices available. It never selects a training resume state. Dummy input uses the checkpoint's observation shapes. Recorded input requires a compatible sample.

- **policy_options** declares flat policy configuration fields. Each field requires distinct scalar choices of one type and a matching default. The label is optional. Press Enter on **Use Policy or Checkpoint Default** to omit that override. The declared default never overwrites a saved checkpoint. Paths, credentials and executor-managed configuration fields are restricted.
- **prediction** defaults to `select_action` after reset. Choose `action_chunk` only if `predict_action_chunk` supports a fresh call with that observation.
- **components** maps parameter prefixes to display names. The longest matching prefix wins. Unmatched parameters keep an **Other** group. A built-in policy name such as `"smolvla"` can reuse its grouping rules for a matching architecture.
- **sample** is the first candidate for **Recorded Dataset**. Specify the LeRobot repository ID, absolute local root, original episode number and zero-based frame within that episode. Supply `meta/info.json`, recorded Parquet data under `data/`, the required metadata and videos. The manager checks observation names and shapes. If this sample is absent or incompatible, it checks the pinned LIBERO example and other local datasets. **Dummy Input** needs no recording.

## 3. Run and verify

1. Choose **Configure a New Job**, select the native policy, then choose **Training** or **Evaluation**. Select any declared choices before launch. For example, an explicit selection produces `--policy.layer_skip_scheme=alternate`. Avoid specifying the same option again under **Additional LeRobot Options**. Training continuation restores the saved configuration. Only features supported by the installed native policy and benchmark can run.
2. Choose **Model Profiling**, the policy, a checkpoint and **Dummy Input** (default) or **Recorded Dataset**. The menu keeps the saved configuration even when the descriptor offers several choices. For an explicit experimental override, use the [direct profiling command](README.md#model-profiling) with a declared option such as `--policy-options '{"layer_skip_scheme":"alternate"}'`. Keep observation, checkpoint, device and run counts fixed across comparisons.
3. Run `python -B tests/run_tests.py profile` for the executor checks. Verify your own plugin separately with a direct native run, the same executor command and a real observation. Menu tests cannot certify third-party models, task success or statistical performance.

Parameter counts describe observed weight tensor use during a fresh in-process prediction. Shared weights count once. Compiled or opaque operations can make counts unavailable. Work in separate processes and weights hidden outside the registered policy modules require dedicated instrumentation. Do not interpret missing counts as zero.
