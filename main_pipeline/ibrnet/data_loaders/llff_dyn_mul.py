# Copyright 2020 Google LLC
# [Giữ nguyên License Header]

import os
import numpy as np
import imageio
import torch
from torch.utils.data import Dataset
import sys
import random

sys.path.append("../")
from .data_utils import random_crop, random_flip, get_nearest_pose_ids
from .llff_data_utils import load_llff_data, batch_parse_llff_poses

# --- IMPORT CÁC HÀM CŨ (DÙNG ĐƯỜNG DẪN FILE) ---
from ibrnet.data_loaders.create_haze.create_hazy import gen_haze
from ibrnet.data_loaders.create_blur.gen_blur import motion_gen_blur, defocus_gen_blur
from ibrnet.data_loaders.create_dark.create_dark import process_image
from ibrnet.data_loaders.create_rain.create_rain import create_rain
from ibrnet.data_loaders.create_noise.create_noise import burst_noise
from ibrnet.data_loaders.create_snow.create_snow import snow_sim
from .data_utils import resolve_data_path

# --- IMPORT CÁC HÀM MỚI (DÙNG NUMPY ARRAY) ---
# Yêu cầu: Bạn cần viết thêm/sửa đổi các hàm này trong các file tương ứng để nhận đầu vào là np.ndarray
# from ibrnet.data_loaders.create_haze.create_hazy import gen_haze_array
# from ibrnet.data_loaders.create_blur.gen_blur import motion_gen_blur_array, defocus_gen_blur_array
# from ibrnet.data_loaders.create_dark.create_dark import process_image_array
# from ibrnet.data_loaders.create_rain.create_rain import create_rain_array
# from ibrnet.data_loaders.create_noise.create_noise import burst_noise_array
# from ibrnet.data_loaders.create_snow.create_snow import snow_sim_array


class LLFFDatasetDynamicMul(Dataset):    
    def __init__(self, args, mode, **kwargs):
        base_dir = resolve_data_path(args, "real_iconic_noface")
        self.args = args
        self.mode = mode  # train / test / validation
        self.num_source_views = args.num_source_views
        
        self.render_rgb_files = []
        self.render_intrinsics = []
        self.render_poses = []
        self.render_train_set_ids = []
        self.render_depth_range = []

        self.train_intrinsics = []
        self.train_poses = []
        self.train_rgb_files = []

        scenes = os.listdir(base_dir)
        for i, scene in enumerate(scenes):
            scene_path = os.path.join(base_dir, scene)
            _, poses, bds, render_poses, i_test, rgb_files = load_llff_data(
                scene_path, load_imgs=False, factor=4
            )
            near_depth = np.min(bds)
            far_depth = np.max(bds)
            intrinsics, c2w_mats = batch_parse_llff_poses(poses)

            if mode == "train":
                i_train = np.array(np.arange(int(poses.shape[0])))
                i_render = i_train
            else:
                i_test = np.arange(poses.shape[0])[:: self.args.llffhold]
                i_train = np.array(
                    [
                        j
                        for j in np.arange(int(poses.shape[0]))
                        if (j not in i_test)
                    ]
                )
                i_render = i_test

            self.train_intrinsics.append(intrinsics[i_train])
            self.train_poses.append(c2w_mats[i_train])
            self.train_rgb_files.append(np.array(rgb_files)[i_train].tolist())
            
            num_render = len(i_render)
            self.render_rgb_files.extend(np.array(rgb_files)[i_render].tolist())
            self.render_intrinsics.extend([intrinsics_ for intrinsics_ in intrinsics[i_render]])
            self.render_poses.extend([c2w_mat for c2w_mat in c2w_mats[i_render]])
            self.render_depth_range.extend([[near_depth, far_depth]] * num_render)
            self.render_train_set_ids.extend([i] * num_render)

    def __len__(self):
        return len(self.render_rgb_files)

    def __getitem__(self, idx):
        # 1. XÁC ĐỊNH LOẠI CORRUPTION & EMBED_ID
        corruption_map = {
            "dark": 0,
            "haze": 1,
            "rain": 2,
            "motion": 3,
            "defocus": 4,
            "clean": 5,
            "snow": 6,
            # "burstnoise": 7
        }
        num_corruptions = len(corruption_map)
        
        # Khởi tạo vector đa nhãn (multi-hot vector) với toàn số 0
        embed_id_multihot = torch.zeros(num_corruptions, dtype=torch.float32)
        active_corruptions = []

        # 1. XÁC ĐỊNH LOẠI CORRUPTION & KÍCH HOẠT NHÃN
        if self.args.ft_corrup == "gen":
            corruptions_list = ["dark", "haze", "rain", "motion", "defocus", "clean", "snow"]
            corruption = random.choice(corruptions_list)
            active_corruptions = [corruption]
            
        elif self.args.ft_corrup == "threecorr":
            corruptions_list = ["dark", "haze", "motion"]
            corruption = random.choice(corruptions_list)
            active_corruptions = [corruption]
            
        elif self.args.ft_corrup == "gen":
            # Tích hợp Mix các hiệu ứng theo ngữ cảnh thực tế
            scenarios = [
                # ("low_light_noise", ["dark", "burstnoise"]),
                ("rainy_night", ["rain", "dark"]),
                ("snowy_evening", [ "snow", "dark"]),
                # ("hazy_focus", ["haze", "defocus"]),
                ("hazy_night", ["haze", "dark"]),
                ("snowy_blur", [ "snow", "motion"]),
                ("rainy_blur", [ "rain", "motion"]),
                ("haze_blur", [ "haze", "motion"]),
            ]
            scenario_name, active_corruptions = random.choice(scenarios)
            corruption = "mix"
            
        else:
            corruption = self.args.ft_corrup
            active_corruptions = [corruption] if corruption in corruption_map else []

        # Gán giá trị 1.0 cho các id thành phần được kích hoạt
        for c in active_corruptions:
            if c in corruption_map:
                embed_id_multihot[corruption_map[c]] = 1.0

        # 2. KHỞI TẠO THÔNG SỐ (PARAMS) CHUNG CHO CẢ SCENE
        mix_params = {}
        target = 0
        
        if self.args.ft_corrup == "gen":
            if "dark" in active_corruptions:
                mix_params["dark"] = {"scale": random.randint(6, 30), "noise_prob": random.randint(0, 1)}
            if "burstnoise" in active_corruptions:
                mix_params["burstnoise"] = {"gain": random.randint(12, 24)}
            if "rain" in active_corruptions:
                mix_params["rain"] = {"theta": np.random.randint(60, 120), "density": random.randint(-7, -3)}
            if "snow" in active_corruptions:
                mix_params["snow"] = {
                    "angle": random.randrange(-30, 30, 5),
                    "speed": random.choice([0.001, 0.01, 0.02, 0.03, 0.04, 0.05]),
                    "flake_size": random.random() * 0.5 + 0.3,
                    "density_uniform": random.choice([0.5, 0.6, 0.7, 0.8]),
                    "flake_size_uniformity": random.choice([0.4, 0.5, 0.6, 0.8]),
                    "density": random.random() * 0.05 + 0.04
                }
            if "haze" in active_corruptions:
                mix_params["haze"] = {"Beta": (random.random() * 4 + 2) / 2.0, "A": random.randint(125, 200)}
            if "motion" in active_corruptions:
                angle_list = list(range(0, 10)) + list(range(80, 100)) + list(range(170, 180))
                mix_params["motion"] = {"size": np.random.randint(5, 26), "angle": random.choice(angle_list), "blur_type": 'motion'}
            if "defocus" in active_corruptions:
                mix_params["defocus"] = {"blur_amount": np.random.randint(5, 11), "depth_type": random.choice([-1, 1])}
        else:
            # Khởi tạo parameters cho các corruption đơn lẻ (như code gốc của bạn)
            if corruption == "haze":
                beta = (random.random() * 4 + 2) / 2.0
                A_light = random.randint(125, 200)
                target = beta
            elif corruption == "dark":
                scale = random.randint(6, 30)
                noise_prob = random.randint(0, 1)
                target = scale
            elif corruption == "rain":
                theta = np.random.randint(60, 120)
                density = random.randint(-7, -3)
                target = density
            elif corruption == "burstnoise":
                gain = random.randint(12, 24)
                target = gain
            elif corruption == "snow":
                angle = random.randrange(-30, 30, 5)
                speed = random.choice([0.001, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05])
                flake_size = random.random() * 0.5 + 0.3
                density_uniform = random.choice([0.5, 0.6, 0.7, 0.8])
                flake_size_uniformity = random.choice([0.4, 0.5, 0.6, 0.8])
                density = random.random() * 0.05 + 0.04
                target = density

        # 3. CHUẨN BỊ THÔNG TIN TARGET VIEW VÀ NEAREST SOURCE VIEWS
        rgb_file_ = self.render_rgb_files[idx]
        rgb_file = os.path.join(os.path.dirname(rgb_file_) + "", os.path.basename(rgb_file_))
        
        rgb = imageio.imread(rgb_file).astype(np.float32) / 255.0
        render_pose = self.render_poses[idx]
        intrinsics = self.render_intrinsics[idx]
        depth_range = self.render_depth_range[idx]

        train_set_id = self.render_train_set_ids[idx]
        train_rgb_files = self.train_rgb_files[train_set_id]
        train_poses = self.train_poses[train_set_id]
        train_intrinsics = self.train_intrinsics[train_set_id]

        img_size = rgb.shape[:2]
        camera = np.concatenate(
            (list(img_size), intrinsics.flatten(), render_pose.flatten())
        ).astype(np.float32)

        if self.mode == "train":
            id_render = train_rgb_files.index(rgb_file_)
            subsample_factor = np.random.choice(np.arange(1, 4), p=[0.2, 0.45, 0.35])
            num_select = self.num_source_views + np.random.randint(low=-2, high=3)
        else:
            id_render = -1
            subsample_factor = 1
            num_select = self.num_source_views

        nearest_pose_ids = get_nearest_pose_ids(
            render_pose, train_poses,
            min(self.num_source_views * subsample_factor, 20),
            tar_id=id_render, angular_dist_method="dist",
        )
        nearest_pose_ids = np.random.choice(
            nearest_pose_ids, min(num_select, len(nearest_pose_ids)), replace=False
        )

        assert id_render not in nearest_pose_ids
        
        # occasionally include input image
        if np.random.choice([0, 1], p=[0.995, 0.005]) and self.mode == "train":
            nearest_pose_ids[np.random.choice(len(nearest_pose_ids))] = id_render

        src_rgbs = []
        src_cameras = []

        # 4. VÒNG LẶP XỬ LÝ ẢNH SOURCE VIEWS
        for id in nearest_pose_ids:
            src_rgb_file = train_rgb_files[id]
            src_rgb_file_depth = os.path.join(os.path.dirname(src_rgb_file) + "_depth", os.path.basename(src_rgb_file))
            src_rgb_file = os.path.join(os.path.dirname(src_rgb_file) + "", os.path.basename(src_rgb_file))
            
            # -- NHÁNH A: XỬ LÝ MIX NHIỀU CORRUPTION --
            if self.args.ft_corrup == "gen":
                src_img_array = imageio.imread(src_rgb_file).astype(np.float32) 
                embed_id1 = [0, 0, 0, 0, 0, 0, 0]
                # Pipeline thứ tự xử lý ảnh (Làm tối -> Thêm hạt -> Mưa/Tuyết -> Haze -> Defocus/Motion)
                for corr_type in active_corruptions:
                    if corr_type == "dark":
                        src_img_array = process_image(src_img_array, **mix_params["dark"])
                        embed_id1[0] = 0
                    elif corr_type == "burstnoise":
                        src_img_array = burst_noise(src_img_array, **mix_params["burstnoise"])
                    elif corr_type == "rain":
                        src_img_array = create_rain(src_img_array, **mix_params["rain"])
                        embed_id1[0] = 2
                    elif corr_type == "snow":
                        src_img_array = snow_sim(src_img_array, **mix_params["snow"])
                        embed_id1[0] = 6
                    elif corr_type == "haze":
                        src_img_array = gen_haze(src_img_array, src_rgb_file_depth, **mix_params["haze"])
                        embed_id1[0] = 1
                    elif corr_type == "motion":
                        src_img_array = motion_gen_blur(src_img_array, **mix_params["motion"])
                        embed_id1[0] = 3
                    elif corr_type == "defocus":
                        src_img_array = defocus_gen_blur(src_img_array, src_rgb_file_depth, **mix_params["defocus"])
                        embed_id1[0] = 4
                
                # Chuẩn hóa lại dải [0, 1]
                if src_img_array.max() > 2.0:
                    src_rgb = (src_img_array / 255.0).astype(np.float32)
                else:
                    src_rgb = src_img_array.astype(np.float32)
                    
            # -- NHÁNH B: XỬ LÝ ĐƠN LẺ TỪNG CORRUPTION (CODE GỐC) --
            else:
                if corruption == "haze":
                    src_rgb = (gen_haze(src_rgb_file, src_rgb_file_depth, beta, A_light) / 255.0).astype(np.float32)
                elif corruption == "clean":
                    src_rgb = imageio.imread(src_rgb_file).astype(np.float32) / 255.0
                    target = 0
                elif corruption == "motion":
                    size = np.random.randint(5, 26)
                    angle_list = list(range(0, 10)) + list(range(80, 100)) + list(range(170, 180))
                    angle = random.choice(angle_list)
                    target = size
                    src_rgb = (motion_gen_blur(src_rgb_file, size, angle, corruption) / 255.0).astype(np.float32)
                elif corruption == "defocus":
                    blur_amount = np.random.randint(5, 11)
                    depth_list = [-1, 1]
                    depth_type = random.choice(depth_list)
                    src_rgb = (defocus_gen_blur(src_rgb_file, src_rgb_file_depth, blur_amount, depth_type) / 255.0).astype(np.float32)
                    target = blur_amount
                elif corruption == "dark":
                    src_rgb = np.float32(process_image(src_rgb_file, scale, noise_prob))
                elif corruption == "rain":
                    src_rgb = create_rain(src_rgb_file, theta=theta, density=density)
                elif corruption == "burstnoise":
                    src_rgb = np.float32(burst_noise(src_rgb_file, gain=gain))
                elif corruption == "snow":
                    src_rgb = np.float32(snow_sim(src_rgb_file, density, density_uniform, flake_size, flake_size_uniformity, angle, speed))
            
            src_rgbs.append(src_rgb)
            
            train_pose = train_poses[id]
            train_intrinsics_ = train_intrinsics[id]
            img_size = src_rgb.shape[:2]
            src_camera = np.concatenate(
                (list(img_size), train_intrinsics_.flatten(), train_pose.flatten())
            ).astype(np.float32)
            src_cameras.append(src_camera)

        src_rgbs = np.stack(src_rgbs, axis=0)
        src_cameras = np.stack(src_cameras, axis=0)
        
        # 5. RANDOM CROP & FLIP CHO TRAINING
        if self.mode == "train":
            crop_h = np.random.randint(low=250, high=600)
            crop_h = crop_h + 1 if crop_h % 2 == 1 else crop_h
            crop_w = int(400 * 600 / crop_h)
            crop_w = crop_w + 1 if crop_w % 2 == 1 else crop_w
            rgb, camera, src_rgbs, clean_rgbs, src_cameras = random_crop(
                rgb, camera, src_rgbs, src_rgbs, src_cameras, (crop_h, crop_w)
            )

        if self.mode == "train" and np.random.choice([0, 1]):
            rgb, camera, src_rgbs, clean_rgbs, src_cameras = random_flip(rgb, camera, src_rgbs, clean_rgbs, src_cameras)

        depth_range = torch.tensor([depth_range[0] * 0.9, depth_range[1] * 1.6])

        return {
            "rgb": torch.from_numpy(rgb[..., :3]),
            "camera": torch.from_numpy(camera),
            "rgb_path": rgb_file,
            "src_rgbs": torch.from_numpy(src_rgbs[..., :3]),
            "clean_rgbs": torch.from_numpy(src_rgbs[..., :3]),
            "src_cameras": torch.from_numpy(src_cameras),
            "depth_range": depth_range,
            "embed_id1": torch.LongTensor([embed_id1]),
            "target": torch.LongTensor([target])
        }