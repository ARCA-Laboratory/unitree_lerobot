"""'
Refer to:   lerobot/lerobot/scripts/eval.py
            lerobot/lerobot/scripts/econtrol_robot.py
            lerobot/robot_devices/control_utils.py
"""

import time
import torch
import logging

import cv2
import numpy as np
from pprint import pformat
from dataclasses import asdict
from torch import nn
from contextlib import nullcontext
from typing import Any
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.utils import (
    get_safe_torch_device,
    init_logging,
)
from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.pretrained import PreTrainedPolicy
from multiprocessing.sharedctypes import SynchronizedArray
from lerobot.processor.rename_processor import rename_stats
from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
)
from unitree_lerobot.eval_robot.make_robot import (
    setup_image_client,
    setup_robot_interface,
    process_images_and_observations,
)
from unitree_lerobot.eval_robot.utils.utils import (
    predict_action,
    to_list,
    to_scalar,
    EvalRealConfig,
    MotionSwitcher,
)
from unitree_lerobot.eval_robot.utils.rerun_visualizer import RerunLogger, visualization_data

import logging_mp

logger_mp = logging_mp.getLogger(__name__)
logger_mp.setLevel(logging_mp.INFO)


def eval_policy(
    cfg: EvalRealConfig,
    dataset: LeRobotDataset,
    policy: PreTrainedPolicy | None = None,
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None,
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None,
):
    assert isinstance(policy, nn.Module), "Policy must be a PyTorch nn module."

    logger_mp.info(f"Arguments: {cfg}")

    if cfg.visualization:
        rerun_logger = RerunLogger()

    # Reset policy and processor if they are provided
    if policy is not None and preprocessor is not None and postprocessor is not None:
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

    image_client = None
    dump = {"t": [], "state": [], "action": [], "img_idx": [], "img": []}  # --debug_dump
    video_writer = None  # --record_video
    try:
        # --- Setup Phase ---
        image_client, camera_config = setup_image_client(cfg)

        # Suspend the onboard loco controller so rt/lowcmd is accepted -- same
        # handshake as scripts/replay_episode.py / xr_teleoperate's teleop session.
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize

        ChannelFactoryInitialize(0)
        ms = MotionSwitcher()
        debug_status, debug_result = ms.Enter_Debug_Mode()
        logger_mp.info(f"Enter_Debug_Mode -> status={debug_status} result={debug_result}")
        if debug_status != 0:
            raise RuntimeError(
                "Debug Mode did not engage -- rt/lowcmd would fight the onboard controller. "
                "Is the robot powered and in a safe standing/suspended state?"
            )
        time.sleep(1.0)

        robot_interface = setup_robot_interface(cfg)

        # Unpack interfaces for convenience
        arm_ctrl, arm_ik, ee_shared_mem, arm_dof, ee_dof = (
            robot_interface[key] for key in ["arm_ctrl", "arm_ik", "ee_shared_mem", "arm_dof", "ee_dof"]
        )

        # Get initial pose from the first step of episode `--episodes` (default 0). Pick an
        # episode whose demo starts moving right away: a policy started in a pose where its
        # demo waited (e.g. a long idle test episode) can just wait forever closed-loop.
        from_idx = dataset.meta.episodes["dataset_from_index"][cfg.episodes]
        logger_mp.info(f"Start pose: first frame of episode {cfg.episodes}")
        step = dataset[from_idx]
        init_arm_pose = step["observation.state"][:arm_dof].cpu().numpy()

        user_input = input("Enter 's' to initialize the robot and start the evaluation: ")
        idx = 0
        print(f"user_input: {user_input}")
        full_state = None
        # Seeded from the recorded initial pose, matching how patch_stack_block_hand_state.py
        # seeds frame 0 (no t-1 before episode start -- uses action[0] itself there too).
        prev_left_ee_action = step["observation.state"][arm_dof : arm_dof + ee_dof].cpu().numpy() if cfg.ee else None
        prev_right_ee_action = step["observation.state"][arm_dof + ee_dof : arm_dof + 2 * ee_dof].cpu().numpy() if cfg.ee else None
        if user_input.lower() == "s":
            # "The initial positions of the robot's arm and fingers take the initial positions during data recording."
            logger_mp.info("Initializing robot to starting pose...")
            tau = robot_interface["arm_ik"].solve_tau(init_arm_pose)
            robot_interface["arm_ctrl"].ctrl_dual_arm(init_arm_pose, tau)
            time.sleep(1.0)  # Give time for the robot to move
            # --- Run Main Loop ---
            logger_mp.info(f"Starting evaluation loop at {cfg.frequency} Hz.")
            while True:
                loop_start_time = time.perf_counter()
                # 1. Get Observations
                observation, current_arm_q = process_images_and_observations(
                    image_client, camera_config, arm_ctrl
                )
                left_ee_state = right_ee_state = np.array([])
                if cfg.ee:
                    if cfg.last_command_as_hand_state:
                        left_ee_state = prev_left_ee_action
                        right_ee_state = prev_right_ee_action
                    else:
                        with ee_shared_mem["lock"]:
                            full_state = np.array(ee_shared_mem["state"][:])
                            left_ee_state = full_state[:ee_dof]
                            right_ee_state = full_state[ee_dof:]
                state_tensor = torch.from_numpy(
                    np.concatenate((current_arm_q, left_ee_state, right_ee_state), axis=0)
                ).float()
                observation["observation.state"] = state_tensor
                # 2. Get Action from Policy
                action = predict_action(
                    observation,
                    policy,
                    get_safe_torch_device(policy.config.device),
                    preprocessor,
                    postprocessor,
                    policy.config.use_amp,
                    step["task"],
                    use_dataset=cfg.use_dataset,
                    robot_type=None,
                )
                action_np = action.cpu().numpy()
                if cfg.record_video and observation.get("observation.images.cam_left_high") is not None:
                    im = observation["observation.images.cam_left_high"].numpy()
                    if video_writer is None:
                        video_writer = cv2.VideoWriter(cfg.record_video, cv2.VideoWriter_fourcc(*"mp4v"), cfg.frequency, (im.shape[1], im.shape[0]))
                    video_writer.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
                if cfg.debug_dump:
                    dump["t"].append(time.time()); dump["state"].append(state_tensor.numpy().copy())
                    dump["action"].append(action_np.copy())
                    if idx % 10 == 0 and observation.get("observation.images.cam_left_high") is not None:
                        dump["img_idx"].append(idx); dump["img"].append(observation["observation.images.cam_left_high"].numpy().copy())
                    if idx < 3:
                        im = observation.get("observation.images.cam_left_high")
                        logger_mp.info(f"[debug] step {idx}: image {None if im is None else tuple(im.shape)}, state {np.round(state_tensor.numpy(), 3)}, action {np.round(action_np, 3)}")
                # 3. Execute Action
                arm_action = action_np[:arm_dof]
                tau = arm_ik.solve_tau(arm_action)
                arm_ctrl.ctrl_dual_arm(arm_action, tau)

                if cfg.ee:
                    ee_action_start_idx = arm_dof
                    left_ee_action = action_np[ee_action_start_idx : ee_action_start_idx + ee_dof]
                    right_ee_action = action_np[ee_action_start_idx + ee_dof : ee_action_start_idx + 2 * ee_dof]
                    if cfg.round_hand_binary:
                        left_ee_action = np.round(left_ee_action)
                        right_ee_action = np.round(right_ee_action)
                    if idx % 15 == 0:
                        logger_mp.info(f"EE Action: left {left_ee_action}, right {right_ee_action}")
                    # tracked regardless of last_command_as_hand_state so switching the flag
                    # mid-run (e.g. via future config reload) never reads a stale None
                    prev_left_ee_action, prev_right_ee_action = left_ee_action, right_ee_action

                    if isinstance(ee_shared_mem["left"], SynchronizedArray):
                        ee_shared_mem["left"][:] = to_list(left_ee_action)
                        ee_shared_mem["right"][:] = to_list(right_ee_action)
                    elif hasattr(ee_shared_mem["left"], "value") and hasattr(ee_shared_mem["right"], "value"):
                        ee_shared_mem["left"].value = to_scalar(left_ee_action)
                        ee_shared_mem["right"].value = to_scalar(right_ee_action)

                if cfg.visualization:
                    visualization_data(idx, observation, state_tensor.numpy(), action_np, rerun_logger)
                idx += 1
                # Maintain frequency
                time.sleep(max(0, (1.0 / cfg.frequency) - (time.perf_counter() - loop_start_time)))
    except Exception as e:
        logger_mp.info(f"An error occurred: {e}")
    finally:
        if video_writer is not None:
            video_writer.release()
            logger_mp.info(f"[video] saved {cfg.record_video}")
        if cfg.debug_dump and dump["state"]:
            np.savez_compressed(cfg.debug_dump, t=np.array(dump["t"]), state=np.array(dump["state"]), action=np.array(dump["action"]),
                                img_idx=np.array(dump["img_idx"]), img=np.array(dump["img"]) if dump["img"] else np.zeros(0))
            logger_mp.info(f"[debug] saved {len(dump['state'])} steps to {cfg.debug_dump}")
        if image_client:
            image_client.close()


@parser.wrap()
def eval_main(cfg: EvalRealConfig):
    logging.info(pformat(asdict(cfg)))

    # Check device is available
    device = get_safe_torch_device(cfg.policy.device, log=True)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    logging.info("Making policy.")

    dataset = LeRobotDataset(repo_id=cfg.repo_id)

    policy = make_policy(cfg=cfg.policy, ds_meta=dataset.meta)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        dataset_stats=rename_stats(dataset.meta.stats, cfg.rename_map),
        preprocessor_overrides={
            "device_processor": {"device": cfg.policy.device},
            "rename_observations_processor": {"rename_map": cfg.rename_map},
        },
    )

    with torch.no_grad(), torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext():
        eval_policy(cfg, dataset, policy, preprocessor, postprocessor)

    logging.info("End of eval")


if __name__ == "__main__":
    init_logging()
    eval_main()
