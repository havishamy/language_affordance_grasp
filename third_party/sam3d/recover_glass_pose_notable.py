import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("LIDRA_SKIP_INIT", "true")

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "notebook"))

from sam3d_objects.pipeline.glass_pose_recovery import (  # noqa: E402
    load_binary_mask,
    load_depth_image,
    load_intrinsics,
    load_rgb_image,
    recover_glass_pose,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Recover a table-aligned metric glass pose from RGB, depth, mask, and SAM3D.",
    )
    parser.add_argument("--rgb", default="/home/dsj/code/sam-3d-objects/fit_case3/rgb.png", help="Path to the RGB image.")
    parser.add_argument("--depth", default="/home/dsj/code/sam-3d-objects/fit_case3/depth.png", help="Path to the raw depth image.")
    parser.add_argument("--mask", default="/home/dsj/code/sam-3d-objects/fit_case3/mask.png", help="Path to the glass object mask.")
    parser.add_argument(
        "--intrinsics-json",
        default="/home/dsj/code/sam-3d-objects/fit_case3/intrinsics.json",
        help="Path to a JSON file containing K or fx/fy/cx/cy.",
    )
    parser.add_argument(
        "--table-mask",
        default=None,
        help="Optional table mask. If omitted, the script estimates table regions heuristically.",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/dsj/code/sam-3d-objects/fit_case3/pose_result",
        help="Directory to write reconstructed meshes, overlays, and pose JSON.",
    )
    parser.add_argument(
        "--sam3d-config",
        default="checkpoints/hf/pipeline.yaml",
        help="Path to the SAM3D pipeline config.",
    )
    parser.add_argument(
        "--depth-scale",
        type=float,
        default=0.001,
        help="Multiply raw depth values by this scale. Use 0.001 for millimeter PNG depth maps.",
    )
    parser.add_argument("--device", default="cuda", help="Torch device.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for SAM3D inference.")
    parser.add_argument(
        "--fill-holes",
        action="store_true",
        help="Fill small mesh holes before pose optimization.",
    )
    parser.add_argument(
        "--smooth-iters",
        type=int,
        default=0,
        help="Optional Taubin smoothing iterations on the SAM3D mesh.",
    )
    parser.add_argument(
        "--render-min-size",
        type=int,
        default=640,
        help="Minimum image side used during silhouette optimization.",
    )
    parser.add_argument(
        "--optimize-steps",
        type=int,
        default=120,
        help="Number of Adam steps for silhouette and table-constrained pose optimization.",
    )
    return parser.parse_args()


def auto_select_idle_gpu(prefer_nonzero: bool = True) -> str | None:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None

    best_index = None
    best_free = -1
    best_used = float("inf")
    rows = []
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        idx = parts[0]
        used = int(parts[1])
        free = int(parts[2])
        rows.append((idx, used, free))

    if prefer_nonzero:
        nonzero_rows = [row for row in rows if row[0] != "0"]
        if nonzero_rows:
            rows = nonzero_rows

    for idx, used, free in rows:
        if free > best_free or (free == best_free and used < best_used):
            best_index = idx
            best_free = free
            best_used = used
    return best_index


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.device == "cuda" and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        selected = auto_select_idle_gpu()
        if selected is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = selected
            print(f"[INFO] Auto-selected GPU {selected} via CUDA_VISIBLE_DEVICES")

    from inference import Inference

    rgb = load_rgb_image(args.rgb)
    depth = load_depth_image(args.depth, depth_scale=args.depth_scale)
    mask = load_binary_mask(args.mask)
    table_mask = load_binary_mask(args.table_mask) if args.table_mask else None
    intrinsics = load_intrinsics(args.intrinsics_json)

    inference = Inference(args.sam3d_config, compile=False)
    sam3d_output = inference(rgb, mask, seed=args.seed)
    if sam3d_output.get("glb") is None:
        raise RuntimeError("SAM3D did not return a mesh/glb output.")

    result = recover_glass_pose(
        rgb_image=rgb,
        depth_image=depth,
        object_mask=mask,
        intrinsics=intrinsics,
        sam3d_output=sam3d_output,
        output_dir=args.output_dir,
        table_mask=table_mask,
        device=args.device,
        fill_holes=args.fill_holes,
        smooth_iters=args.smooth_iters,
        render_min_size=args.render_min_size,
        optimize_steps=args.optimize_steps,
    )

    with open(os.path.join(args.output_dir, "pose_result.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
'''
 帮我重写一个新的recover_glass_pose 要求使用器皿mask底部的深度,采集mask底部往下一点附近的深度图(可以当作是透明物
  体放在桌面上的那个部分桌面的深度 参考/home/dsj/code/sam-3d-objects/Screenshot from 2026-06-13 19-42-38.png 玻璃
  仪器放在桌面上的那一段边缘深度是可靠的,因为桌面深度可以获取,随意希望你提取玻璃仪器mask底部放在桌面上的段,然后往
  下探索一点点直到获得可靠桌面深度为止,作为三维点云模型的一个初始深度放置在桌面上  但注意不要往下探索太多 否则就
  和实际的放置深度对不上了 可能会造成往前的误差)  取一个合适的值后将建模好的点云模型放置在这个桌面深度作为初始化
  的约束并且在后续的优化过程中必须保证1 器皿就放在桌面的这个深度位置 2 器皿的主轴一直和桌面法向量一致,  且要求可
  视化有化过程中的中投影overlay结果,你可以间隔几个优化epoch就可视化一下 还要可视化sam3d建模后物体的主轴估计 参考/
  home/dsj/code/sam-3d-objects/recover_glass_pose_notable.py来写 保留里面的所有初始化约束 还要增加我前面所说的约
  束以及最好保证这个物体是放置在桌面上的
  '''