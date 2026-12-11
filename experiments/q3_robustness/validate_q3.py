"""Q3 robustness: validate existing checkpoints under named perturbations (docs/PRD_Q3_ROBUSTNESS.md).

One Isaac start for the whole list: the engine, scene and env are built once by the unchanged validator setup, then
every (condition, checkpoint) is one more run() on the same env with a fresh normalizer, policy, seed and reset.
All checkpoints of one call must be the same method, because config/ freezes from the first one.
A call with a "posts_t*" or "front_n*" condition builds the scene with four more post prims, so run those in a call of their own.
The main code is not modified. "none" applies nothing: it must reproduce the stored nominal validator numbers.
  eval:       launched by experiments/q3_robustness/run.sh
  self-check: /isaac-sim/python.sh experiments/q3_robustness/validate_q3.py --self-check   (CPU, no Isaac)
Results: <out-root>/<condition>/<run dir name>/; a finished one (inference_metrics.json) is skipped.
"""
import argparse
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posts  # noqa: E402
import rnm_noise  # noqa: E402
import q3_trace  # noqa: E402  (not "trace": that shadows the stdlib module)

# name -> apply(), returns its undo. Applied after the env exists; setup() re-imports rl_env, so not earlier.
CONDITIONS = {"none": lambda: (lambda: None), **rnm_noise.conditions(), **posts.conditions()}


def jobs(conditions, checkpoints, out_root):
    """[(condition, checkpoint, seed, out dir)] still to run, conditions outermost."""
    todo = []
    for condition in conditions:
        assert condition in CONDITIONS, f"unknown Q3 condition {condition!r}: {sorted(CONDITIONS)}"
        for checkpoint in checkpoints:
            run_dir = Path(checkpoint).parent
            out = Path(out_root) / condition / run_dir.name
            if not (out / "inference_metrics.json").exists():
                todo.append((condition, str(checkpoint), int(re.search(r"seed(\d+)", run_dir.name).group(1)), str(out)))
    return todo


def set_aside(todo, out_root, stamp):
    """Move the output of an earlier failed try (files, no inference_metrics.json) to <out_root>/_failed/; the validator refuses a non-empty folder."""
    import shutil

    for condition, _, _, out in todo:
        if Path(out).is_dir() and any(Path(out).iterdir()):
            target = Path(out_root) / "_failed" / condition / f"{Path(out).name}_{stamp}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(out, target)
            print(f"[Q3] earlier failed try moved: {out} -> {target}", flush=True)


class _KeepOpen:
    """Stand-in for an env or the Kit app whose close() the validator calls after every evaluation."""

    def __init__(self, target):
        self.__dict__["_target"] = target

    def __getattr__(self, name):
        return (lambda *a, **k: None) if name == "close" else getattr(self._target, name)


def evaluate(todo, extra_posts=False, trace_dir=None):
    import os

    first = todo[0]
    sys.argv = [str(ROOT / "validate_inference.py"), "--checkpoint", first[1], "--seed", str(first[2]),
                "--out", first[3], "--headless", "--enable_cameras"]
    from evaluation.inference_setup import setup
    from evaluation.inference_run import run

    names = {job[0] for job in todo}
    extra_posts = extra_posts or bool(names & set(posts.T_LEVELS) | names & set(posts.FRONT_N_LEVELS))
    if extra_posts or names & (set(posts.FRONT_LEVELS) | set(posts.FRONT_DY_LEVELS)):  # Q3a: wrap the placement (and the scene) before the env is built
        from isaaclab.app import AppLauncher

        launch = AppLauncher.__init__

        def launch_then_prepare(self, *args, **kwargs):  # setup() has just dropped rl_env; Isaac must be up to import it
            launch(self, *args, **kwargs)
            posts.prepare(extra_posts)
            print(f"[Q3] post placement wrapped, extra post prims: {extra_posts}", flush=True)

        AppLauncher.__init__ = launch_then_prepare

    base = setup()
    if trace_dir:
        q3_trace.install()
    undo = CONDITIONS[first[0]]()
    from evaluation.checkpoint_contract import require_normalizer_method
    from evaluation.inference_bootstrap import load_checkpoint_context, load_inference_policy
    from evaluation.validation_contract import atomic_json, create_evaluation_directory, evaluation_context

    app, isaac_env, method = base["simulation_app"], base["isaac_env"], base["_validation_context"]["method"]
    for index, (condition, checkpoint, seed, out) in enumerate(todo):
        start = time.time()
        context = dict(base, simulation_app=_KeepOpen(app))
        if index:  # the same steps as setup() after the env exists, for another checkpoint or condition
            undo()
            undo = CONDITIONS[condition]()
            # Per-env counters a fresh process starts at zero: obstacle turn (obs4/obs5 per env) and post mode.
            isaac_env._obstacle_episode = isaac_env._post_mode = None
            found = load_checkpoint_context(checkpoint, matched_validation=True, method=method)
            assert found.method == method, f"{checkpoint} is {found.method}, this process is {method}"
            args = argparse.Namespace(**{**vars(base["args_cli"]), "seed": seed, "out": out})
            info = evaluation_context(checkpoint, seed, args.num_envs)
            info.update({k: base["_validation_context"][k] for k in ("comparison_protocol", "method", "reward_error_source")})
            out = create_evaluation_directory(checkpoint, out)
            info["eval_id"] = os.path.basename(out)
            atomic_json(os.path.join(out, "validation_status.json"), {
                **info, "validation_complete": False, "reason": "pending",
                "episodes_requested": args.min_episodes, "episodes_completed": 0})
            env, model = load_inference_policy(isaac_env, checkpoint, found.normalizer, seed=seed,
                                               device=base["model"].device.type, simulation_app=app)
            require_normalizer_method(env, model, method, isaac_env.step_dt)
            info["normalizer_class"] = type(env).__name__
            info["value_head_outputs"] = int(model.policy.value_net.out_features)
            context.update(_validation_context=info, args_cli=args, checkpoint_path=checkpoint, model=model, env=env,
                           checkpoint_tag=os.path.basename(os.path.dirname(checkpoint)), out_dir=out)
        context["env"] = _KeepOpen(context["env"])
        print(f"[Q3] START {condition} seed {seed} -> {out}", flush=True)
        if trace_dir:
            q3_trace.start()
        run(context)
        if trace_dir:
            q3_trace.save(Path(trace_dir) / condition / f"{Path(checkpoint).parent.name}.npz")
        print(f"[Q3] END {condition} seed {seed} in {time.time() - start:.0f} s", flush=True)
    base["env"].close()
    app.close()


def self_check():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        ckpts = [f"/r/2026-11-11_x_seed42/model.zip", f"/r/2026-11-12_y_lag_seed44_policy/model.zip"]
        todo = jobs(["none"], ckpts, tmp)
        assert [(c, s) for c, _, s, _ in todo] == [("none", 42), ("none", 44)]
        assert todo[1][3] == f"{tmp}/none/2026-11-12_y_lag_seed44_policy"
        done = Path(todo[0][3])
        done.mkdir(parents=True)
        (done / "inference_metrics.json").write_text("{}")
        assert [s for _, _, s, _ in jobs(["none"], ckpts, tmp)] == [44]  # finished result is skipped
        failed = Path(todo[1][3])
        failed.mkdir(parents=True)
        (failed / "validation_status.json").write_text("{}")
        set_aside(jobs(["none"], ckpts, tmp), tmp, "s1")  # a failed try is moved, the finished one stays
        assert not failed.exists() and (Path(tmp) / "_failed/none/2026-11-12_y_lag_seed44_policy_s1/validation_status.json").exists()
        assert (done / "inference_metrics.json").exists()
        try:
            jobs(["typo"], ckpts, tmp)
        except AssertionError:
            pass
        else:
            raise SystemExit("unknown condition was accepted")
    closed = []
    target = type("T", (), {"close": lambda self: closed.append(1), "x": 3})()
    kept = _KeepOpen(target)
    kept.close()
    assert kept.x == 3 and not closed and CONDITIONS["none"]()() is None
    print("self-check OK: job list, skip finished, failed try set aside, unknown name refused, close() kept open")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        self_check()
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--q3", required=True, help="comma-separated conditions")
        p.add_argument("--checkpoints", required=True, help="comma-separated model.zip paths, one method")
        p.add_argument("--out-root", required=True)
        p.add_argument("--snapshots", help="folder for env 0 RNM frames (Q3b check figures)")
        p.add_argument("--trace", help="folder for per-step EE/target/front post traces (q3_trace.py)")
        p.add_argument("--extra-posts", action="store_true", help="build the Q3a-1 scene (four more post prims) for any condition")
        a = p.parse_args()
        rnm_noise.snapshot_dir = a.snapshots
        todo = jobs(a.q3.split(","), a.checkpoints.split(","), a.out_root)
        print(f"[Q3] {len(todo)} evaluations in one Isaac start", flush=True)
        set_aside(todo, a.out_root, time.strftime("%Y-%m-%d_%H-%M-%S"))
        if todo:
            try:
                evaluate(todo, a.extra_posts, a.trace)
            except BaseException as error:  # a failed evaluation left Kit running and the GPU held (15 Nov)
                if isinstance(error, SystemExit) and not error.code:
                    raise
                import os
                import traceback
                traceback.print_exc()
                sys.stdout.flush(), sys.stderr.flush()
                os._exit(1)
