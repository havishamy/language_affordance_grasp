import open3d as o3d
import numpy as np
import os

def offline_render_ply(ply_path, output_image="pointcloud.png"):
    """
    在无显示环境下离线渲染点云并保存为图片
    """
    # 设置环境变量避免GLFW错误
    os.environ['DISPLAY'] = ':0'
    
    # 读取点云
    pcd = o3d.io.read_point_cloud(ply_path)
    
    print(f"点云点数: {len(pcd.points)}")
    print(f"是否有颜色: {pcd.has_colors()}")
    
    # 添加颜色（如果没有）
    if not pcd.has_colors():
        points = np.asarray(pcd.points)
        if len(points) > 0:
            z_min, z_max = points[:, 2].min(), points[:, 2].max()
            colors = np.zeros((len(points), 3))
            
            for i, z in enumerate(points[:, 2]):
                ratio = (z - z_min) / (z_max - z_min) if z_max != z_min else 0.5
                colors[i] = [ratio, 0.3, 1.0 - ratio]  # 蓝到红渐变
            
            pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # 创建可视化器 - 使用离屏渲染
    vis = o3d.visualization.Visualizer()
    
    try:
        # 创建不可见窗口
        vis.create_window(visible=False, width=1200, height=800)
        
        # 添加几何体
        vis.add_geometry(pcd)
        
        # 获取渲染选项
        render_opt = vis.get_render_option()
        render_opt.background_color = np.array([0.1, 0.1, 0.1])  # 深色背景
        render_opt.point_size = 1.5
        
        # 设置视角
        ctr = vis.get_view_control()
        ctr.set_front([0, 0, -1])   # 相机朝向
        ctr.set_lookat([0, 0, 0])   # 观察点
        ctr.set_up([0, -1, 0])      # 上方向
        ctr.set_zoom(0.8)           # 缩放
        
        # 更新渲染器
        vis.poll_events()
        vis.update_renderer()
        
        # 保存图像
        vis.capture_screen_image(output_image)
        print(f"点云图像已保存: {output_image}")
        
    except Exception as e:
        print(f"渲染失败: {e}")
        # 尝试备选方案
        alternative_render(pcd, output_image)
    finally:
        vis.destroy_window()

def alternative_render(pcd, output_image):
    """
    备选渲染方案
    """
    try:
        # 方法2：使用不同的后端
        o3d.visualization.draw_geometries([pcd], 
                                         window_name="Point Cloud",
                                         width=1200, 
                                         height=800,
                                         left=50, 
                                         top=50,
                                         point_show_normal=False,
                                         mesh_show_wireframe=False,
                                         mesh_show_back_face=False)
    except Exception as e:
        print(f"备选方案也失败: {e}")
        # 最后的方法：保存点云数据
        save_pointcloud_data(pcd)

def save_pointcloud_data(pcd):
    """
    保存点云数据为文本文件供分析
    """
    points = np.asarray(pcd.points)
    np.savetxt("pointcloud_data.txt", points[:1000], fmt='%.6f')  # 保存前1000个点
    print("点云数据已保存为 pointcloud_data.txt (前1000个点)")
    
    # 输出统计信息
    print("\n=== 点云统计信息 ===")
    print(f"总点数: {len(points):,}")
    print(f"X范围: [{points[:,0].min():.3f}, {points[:,0].max():.3f}]")
    print(f"Y范围: [{points[:,1].min():.3f}, {points[:,1].max():.3f}]")
    print(f"Z范围: [{points[:,2].min():.3f}, {points[:,2].max():.3f}]")

if __name__ == "__main__":
    ply_file = "/home/dsj/code/sam-3d-objects/splat.ply"
    output_file = "splat_visualization.png"
    
    offline_render_ply(ply_file, output_file)
    
    # 下载提示
    print(f"\n请下载生成的图片:")
    print(f"scp username@server_ip:/home/dsj/code/sam-3d-objects/{output_file} ./")