"""Verify native arguments and functions stay unchanged across the interface."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adapters import NativeAdapter
import evaluation_cameras
import native_runtime
import parallel_eval
import pinned_policy
from runner import prepare_stage_checkpoint
import runtime_activation


class NativeInterfaceTests(unittest.TestCase):
    def stage(self, extra=(), kind="libero", episodes=5, batch=5, parallel=4):
        with TemporaryDirectory() as directory:
            settings = {"model":"smolvla", "eval":{"policy":None, "env":kind,
                "tasks":["libero_spatial" if kind=="libero" else "default"],
                "episodes":episodes, "batch":batch, "parallel_tasks":parallel,
                "seed":0, "device":"cuda", "extra":list(extra)}}
            root=Path(directory)
            return NativeAdapter(settings,"test",root,root/"externals",{"native":"lerobot"}).evaluate(False)

    def test_parallel_and_partial_batches_use_native_console_without_hidden_flags(self):
        for episodes,batch in ((5,5),(5,3),(1,5)):
            stage=self.stage(episodes=episodes,batch=batch)
            self.assertEqual(stage.arguments[0],"lerobot-eval")
            for flag in ("--env.max_parallel_tasks=4",f"--eval.batch_size={batch}",f"--eval.n_episodes={episodes}"):
                self.assertIn(flag,stage.arguments)
            for prefix in ("--eval.use_async_envs=","--rename_map=","--policy.dtype="):
                self.assertFalse(any(arg.startswith(prefix) for arg in stage.arguments))
            self.assertEqual(stage.auto_flags,())

    def test_explicit_environment_mode_is_forwarded_exactly(self):
        for choice in ("true","false"):
            argument=f"--eval.use_async_envs={choice}"
            stage=self.stage([argument])
            self.assertEqual([arg for arg in stage.arguments if arg.startswith("--eval.use_async_envs=")],[argument])
            self.assertEqual(stage.auto_flags,())

    def test_single_task_benchmarks_do_not_silently_disable_async(self):
        for kind in ("pusht","aloha"):
            stage=self.stage(kind=kind,parallel=1,batch=2)
            self.assertEqual(stage.arguments[0],"lerobot-eval")
            self.assertFalse(any(arg.startswith("--eval.use_async_envs=") for arg in stage.arguments))

    def test_extra_camera_and_policy_options_are_user_values(self):
        options=['--rename_map={"observation.images.image":"custom"}',"--policy.dtype=bfloat16"]
        stage=self.stage(options)
        self.assertTrue(all(stage.arguments.count(option)==1 for option in options))

    def test_activation_executes_exact_argv_without_importing_an_engine_wrapper(self):
        command=["lerobot-eval","--eval.batch_size=5","--env.max_parallel_tasks=4"]
        original=list(command)
        environment={"PATH":"selected environment"}
        with patch.object(runtime_activation,"clone_environment",return_value=environment), \
             patch.dict(sys.modules,{"native_runtime":None}):
            if os.name=="nt":
                with patch.object(runtime_activation.subprocess,"call",return_value=17) as launch:
                    self.assertEqual(runtime_activation.run_command(["--",*command]),17)
                    launch.assert_called_once_with(command,env=environment)
            else:
                with patch.object(runtime_activation.os,"execvpe",side_effect=SystemExit(17)) as launch:
                    with self.assertRaises(SystemExit):runtime_activation.run_command(["--",*command])
                    launch.assert_called_once_with(command[0],command,environment)
        self.assertEqual(command,original)

    def test_native_checkpoint_context_never_converts_or_substitutes_the_reference(self):
        command=["lerobot-eval","--policy.path=original/model","--policy.pretrained_revision=chosen"]
        with patch("runner.owned_process",side_effect=AssertionError("No checkpoint conversion is allowed")):
            with prepare_stage_checkpoint(command,None,None,None,None,io.StringIO(),("conda","vqbet")) as received:
                self.assertIs(received,command)

    def test_legacy_native_invocations_delegate_without_mutating_framework_or_arguments(self):
        arguments=["--env.max_parallel_tasks=4","--eval.batch_size=5","--policy.pretrained_revision=chosen"]
        for entry in ("lerobot-eval","lerobot-train","parallel_eval.py","evaluation_cameras.py","pinned_policy.py"):
            native="lerobot-train" if entry=="lerobot-train" else "lerobot-eval"
            factory,processor,loader=object(),object(),object()
            seen=[]
            def run():
                self.assertEqual(sys.argv,[native,*arguments])
                self.assertIs(module.make_policy,factory)
                self.assertIs(module.make_pre_post_processors,processor)
                self.assertIs(module.load_model_as_safetensor,loader)
                seen.append(1)
                return 23
            module=SimpleNamespace(main=run,make_policy=factory,make_pre_post_processors=processor,
                                   load_model_as_safetensor=loader)
            command=[entry,*arguments]
            if entry.endswith(".py"):
                command=["python","-u",str(Path(native_runtime.__file__).with_name(entry)),
                         *(["eval"] if entry=="pinned_policy.py" else []),*arguments]
            before=list(command)
            previous=sys.argv
            with patch.dict(sys.modules,{"lerobot.scripts.lerobot_"+native.removeprefix("lerobot-"):module,
                                         "huggingface_hub":None}),redirect_stdout(io.StringIO()) as output:
                self.assertEqual(native_runtime.main(command),23)
            self.assertIs(sys.argv,previous)
            self.assertEqual(command,before)
            self.assertEqual(seen,[1])
            self.assertEqual(output.getvalue(),"")

    def test_explicit_false_in_a_saved_command_is_not_rewritten(self):
        seen=[]
        module=SimpleNamespace(main=lambda:seen.append(list(sys.argv)))
        with patch.dict(sys.modules,{"lerobot.scripts.lerobot_eval":module}):
            native_runtime.main(["lerobot-eval","--eval.use_async_envs=false"])
        self.assertEqual(seen,[["lerobot-eval","--eval.use_async_envs=false"]])

    def test_legacy_script_entrypoints_forward_the_complete_tail(self):
        for module,head in ((parallel_eval,["parallel_eval.py"]),(evaluation_cameras,["evaluation_cameras.py"]),
                            (pinned_policy,["pinned_policy.py","eval"])):
            tail=["--env.max_parallel_tasks=4","--eval.batch_size=5","--rename_map={}"]
            with patch.object(sys,"argv",[*head,*tail]),patch.object(module,"run_native",return_value=8) as run:
                self.assertEqual(module.main(),8)
                run.assert_called_once_with("lerobot-eval",tail)

    def test_legacy_dispatch_restores_argv_after_native_failure(self):
        previous=sys.argv
        def fail():raise ValueError("native failure")
        with patch.dict(sys.modules,{"lerobot.scripts.lerobot_eval":SimpleNamespace(main=fail)}):
            with self.assertRaisesRegex(ValueError,"native failure"):
                native_runtime.main(["lerobot-eval","--eval.batch_size=5"])
        self.assertIs(sys.argv,previous)

    def test_unrelated_helpers_are_not_intercepted(self):
        for command in ([],["python","/other/parallel_eval.py"],["python","-c","print('lerobot-eval')"]):
            self.assertIsNone(native_runtime.native_invocation(command))


if __name__=="__main__":
    unittest.main()
