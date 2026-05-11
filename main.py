import sys
import glob
import os
import random
import numpy as np
from Behavior_Planner import BehaviorPlanner
from Local_Planner import LocalPlanner
from math import *
from spline import Spline2D
from matplotlib import pyplot as plt
import time
from Controller import MPC
import sys

# Set random seed để đảm bảo tính tái lập
random.seed(42)
np.random.seed(42)
try:
    sys.path.append("C:\carla\PythonAPI\carla\dist\carla-0.9.11-py3.7-win-amd64.egg")   
except IndexError:
    pass

try:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/carla')
except IndexError:
    pass

import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO

def distance(waypoint1, waypoint2):

    x = waypoint1.transform.location.x - waypoint2.transform.location.x
    y = waypoint1.transform.location.y - waypoint2.transform.location.y

    return sqrt(x * x + y * y)

def preprocess(waypoints):
    waypoints_ = []
    i = 0
    while i < len(waypoints)-1:
        if distance(waypoints[i][0], waypoints[i+1][0]) > 2:
            waypoints_.append(waypoints[i][0])
        i += 1
    # Luôn thêm điểm cuối cùng vào danh sách
    if len(waypoints) > 0:
        waypoints_.append(waypoints[-1][0])
    return waypoints_

def get_current_states(Ego, local_planner):
    ego_vehicle_loc = Ego.get_location()
    ego_wpt = world.get_map().get_waypoint(ego_vehicle_loc)
    ego_vel = Ego.get_velocity()
    ego_speed = sqrt(ego_vel.x**2 + ego_vel.y**2)
    ego_acc = Ego.get_acceleration()
    ego_acc1 = sqrt(ego_acc.x**2 + ego_acc.y**2)
    ego_transform = Ego.get_transform()
    transform_matrix = np.linalg.inv(ego_transform.get_matrix())
    ego_vel = transform_matrix @ np.array([ego_vel.x, ego_vel.y, ego_vel.z, 0.0])
    ego_acc = transform_matrix @ np.array([ego_acc.x, ego_acc.y, ego_acc.z, 0.0])
    s,d = local_planner.cartesian_to_frenet(Ego.get_transform().location.x, Ego.get_transform().location.y) #None, None
    current_state= {
        "x": round(Ego.get_transform().location.x,2),
        "y": round(Ego.get_transform().location.y,2),
        "yaw": round(Ego.get_transform().rotation.yaw*pi/180,2),
        "long_vel": round(ego_vel[0],2),
        "lat_vel" : round(ego_vel[1],2),
        "long_acc": round(ego_acc[0],2),
        "lat_acc": round(ego_acc[1],2),
        "lane": ego_wpt.lane_id,
        "waypoint": ego_wpt,
        "speed": ego_speed,
        "s": s,
        "d":d,
        "target_speed": Ego.get_speed_limit(),
        "total_acc": ego_acc1
    }
    return current_state

def draw_trajectory(world, x,y, height=0.5, time=0.3):
    for i in range(len(x)): #len(x)):
            begin = carla.Location(x=x[i],y=y[i],z=height)
            world.debug.draw_point(begin,size=0.2,life_time=time)

def find_junction(waypoints_,world):
    junction = []
    x = []
    y = []
    for waypoint in waypoints_:
        if waypoint[0].is_junction:
            print(waypoint[0].is_junction)
            junction.append(waypoint[0])
            x.append(waypoint[0].transform.location.x)
            y.append(waypoint[0].transform.location.y)
    draw_trajectory(world, x,y,time=20)
    return junction
if __name__ == "__main__":

    # Setup CARLA Simualtor
    client = carla.Client('localhost',2000)
    client.set_timeout(10.0)
    world = client.load_world('Town03')
    actors = []
    
    # Danh sách lưu trajectory thực tế
    actual_trajectory_x = []
    actual_trajectory_y = []
    reference_trajectory_x = []
    reference_trajectory_y = []
    distances_to_goal = []
    timestamps = []
    step_count = 0


    # Get start and end points
    spawn_points = world.get_map().get_spawn_points()
    
    # Vị trí spawn xe (điểm bắt đầu thực tế của xe)
    start_point_car = carla.Transform(carla.Location(x=-10, y=45.80, z=0.5), carla.Rotation(yaw=90))
    # start_point_car = carla.Transform(carla.Location(x=-61.6, y=0.6, z=0.55), carla.Rotation(yaw=-4.5))
    
    # Điểm đích
    end_point = carla.Transform(carla.Location(x= 171, y= 87.0, z=0.5))
    # end_point = carla.Transform(carla.Location(x=-13.8, y=19.5, z=0.5))
    
    # Vị trí vật cản (nếu có)
    obs = carla.Transform(carla.Location(x= 171, y= 93, z=0.5), carla.Rotation(yaw=270))
     
    # Spawn ego vehicle
    blueprint_library = world.get_blueprint_library()
    vehicle_bp = random.choice(blueprint_library.filter('model3'))
    Ego = world.spawn_actor(vehicle_bp, start_point_car)
    actors.append(Ego)
    time.sleep(1)
    
    # Lấy vị trí thực tế của xe làm điểm bắt đầu route
    ego_transform_init = Ego.get_transform()
    start_point_route = ego_transform_init
    print(f"✓ Route: ({ego_transform_init.location.x:.2f}, {ego_transform_init.location.y:.2f}) → ({end_point.location.x:.2f}, {end_point.location.y:.2f})")

    # Generate Global Path Waypoints
    dao = GlobalRoutePlannerDAO(world.get_map(), 3)   
    grp = GlobalRoutePlanner(dao)
    grp.setup() 
    waypoints_ = grp.trace_route(start_point_route.location, end_point.location)
    # junction = find_junction(waypoints_,world)
    waypoints_ = preprocess(waypoints_)
    
    # Đảm bảo điểm đích được thêm vào cuối cùng
    # Kiểm tra nếu điểm cuối chưa gần với end_point, thêm end_point vào
    if len(waypoints_) > 0:
        last_wp = waypoints_[-1]
        dist_to_goal = sqrt((last_wp.transform.location.x - end_point.location.x)**2 + 
                           (last_wp.transform.location.y - end_point.location.y)**2)
        if dist_to_goal > 2.0:
            # Tạo waypoint tại vị trí end_point
            end_waypoint = world.get_map().get_waypoint(end_point.location)
            waypoints_.append(end_waypoint)
    
    vehicles = []
    # Generate refrence path using spline fitting on waypoints.
    global_x = [i.transform.location.x for i in waypoints_]
    global_y = [i.transform.location.y for i in waypoints_]
    sp = Spline2D(global_x, global_y)
    s = np.arange(0, sp.s[-1], 0.5)
    rx, ry, ryaw, rk = [], [], [], []
    for i_s in s:
        ix, iy = sp.calc_position(i_s)
        rx.append(ix)
        ry.append(iy)
        ryaw.append(sp.calc_yaw(i_s))
        rk.append(sp.calc_curvature(i_s))
    
    # ============================================================================
    # THIẾT LẬP SPECTATOR CAMERA (Góc nhìn từ trên cao)
    # ============================================================================
    spectator = world.get_spectator()
    
    # Các tham số camera có thể điều chỉnh:
    camera_height = 50.0       # Độ cao camera (m) - càng cao thấy càng rộng
    camera_pitch = -90.0       # Góc nghiêng (-90 = nhìn thẳng xuống, -45 = góc chéo)
    camera_distance_behind = -10 # Khoảng cách phía sau xe (m) - 0 = trên đầu xe
    
    # Đặt camera ở vị trí ban đầu của xe
    initial_transform = Ego.get_transform()
    spectator.set_transform(carla.Transform(
        initial_transform.location + carla.Location(z=camera_height),
        carla.Rotation(pitch=camera_pitch)
    ))
    print(f"📹 Camera setup: Độ cao {camera_height}m, góc nghiêng {camera_pitch}°")
    # ============================================================================

    spawn_obstacles = False

    if spawn_obstacles:
        obs_veh = world.spawn_actor(vehicle_bp,obs)
        actors.append(obs_veh)
        vehicles.append(obs_veh)
    target_velocity = carla.Vector3D(x=0, y=4, z=0)


    # Setup parameters
    reached_goal = False


    # Setup Behavior Planner
    local_planner = LocalPlanner(world,sp,s,rx,ry,ryaw,rk)
    behavior_planner = BehaviorPlanner(local_planner)
    controller = MPC(Ego, world, global_x, global_y)

    time.sleep(3)
    # obs_veh.set_target_velocity(target_velocity)
    while  not reached_goal:
        s = time.time()
        current_state = get_current_states(Ego, local_planner)
        
        # ========================================================================
        # CẬP NHẬT SPECTATOR CAMERA - Bám theo xe
        # ========================================================================
        ego_transform = Ego.get_transform()
        
        # Tính vị trí camera (có thể ở phía sau xe một chút)
        yaw_rad = ego_transform.rotation.yaw * pi / 180
        camera_x = ego_transform.location.x - camera_distance_behind * cos(yaw_rad)
        camera_y = ego_transform.location.y - camera_distance_behind * sin(yaw_rad)
        camera_z = ego_transform.location.z + camera_height
        
        # Cập nhật vị trí camera (có thể thêm yaw để camera quay theo xe)
        camera_transform = carla.Transform(
            carla.Location(x=camera_x, y=camera_y, z=camera_z),
            carla.Rotation(pitch=camera_pitch, yaw=ego_transform.rotation.yaw)
        )
        spectator.set_transform(camera_transform)
        # ========================================================================
        
        # Lưu vị trí thực tế
        actual_trajectory_x.append(current_state["x"])
        actual_trajectory_y.append(current_state["y"])
        
        # Tính khoảng cách đến đích (end_point)
        distance_to_goal = sqrt((current_state["x"] - end_point.location.x)**2 + 
                               (current_state["y"] - end_point.location.y)**2)
        distances_to_goal.append(distance_to_goal)
        timestamps.append(step_count * 0.2)
        
        # Hiển thị thông tin ra console
        print(f"\n{'='*60}")
        print(f"Step: {step_count}")
        print(f"Vị trí hiện tại: X={current_state['x']:.2f}m, Y={current_state['y']:.2f}m")
        print(f"Đích: X={end_point.location.x:.2f}m, Y={end_point.location.y:.2f}m")
        print(f"Khoảng cách đến đích: {distance_to_goal:.2f}m")
        print(f"Tốc độ hiện tại: {current_state['speed']:.2f} m/s")
        print(f"{'='*60}")
        
        step_count += 1
        
        # Kiểm tra đã đến đích chưa (trong vòng 3m)
        if distance_to_goal < 3.0:            
            # Phanh với góc lái quay về hướng đích
            Ego.apply_control(carla.VehicleControl(
                throttle=0.0, 
                brake=1.0,
                steer=0.0,
                hand_brake=True
            ))
            
            reached_goal = True
            print("   ✅ Đã kết thúc hành trình!\n")
            break
        
        
        # TODO: Calculate lookahead distance based on velocity
        state, target_s, target_s_d, target_s_dd = behavior_planner.get_next_behavior(current_state, lookahead_path= 10+ current_state["speed"]*1.6, vehicles=vehicles)
        # print("EGo Speed: ", current_state["speed"])
        # print("Current State", state)
        if state == "SAFETY_STOP":
             print("Applying Emergency Brake")
             Ego.apply_control((carla.VehicleControl(throttle=0, brake=1)))
             continue

        try:
            x, y, yaw,v = local_planner.run_step(current_state, state, target_s, target_s_d, target_s_dd)
        except Exception as e:
            print(f"⚠️ Lỗi trong local planner: {e}")
            print("Dừng xe an toàn...")
            Ego.apply_control(carla.VehicleControl(throttle=0, brake=0.8))
            reached_goal = True
            break
        
        # Lưu trajectory tham chiếu (chỉ lưu điểm gần nhất)
        if len(x) > 0:
            reference_trajectory_x.append(x[0])
            reference_trajectory_y.append(y[0])
        
        draw_trajectory(world, x,y)
        controller.update_waypoints(x, y, yaw, v, current_state)
        # print("------")
        # print("Current Velocity for Local planner", v[0])
        # print("Current Velocity of vehicle", current_state["speed"])
        # print("CUrrent Acceleration of Ego: ", current_state["long_acc"])
        controller.run_step()
        e = time.time()
        # print(e-s)

    # Vẽ biểu đồ so sánh sau khi hoàn thành
    print("\n📊 Đang tạo biểu đồ phân tích...")
    
    # Kiểm tra xem có đủ dữ liệu để vẽ biểu đồ không
    if len(actual_trajectory_x) < 5:
        print("⚠️ Không đủ dữ liệu để tạo biểu đồ phân tích (cần ít nhất 5 điểm)")
    else:
        # Tạo figure với 3 subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Phân tích Trajectory và Hiệu suất Điều khiển', fontsize=16, fontweight='bold')
        
        # Subplot 1: So sánh trajectory thực tế vs tham chiếu
        ax1 = axes[0, 0]
        ax1.plot(rx, ry, 'b--', linewidth=2, label='Đường tham chiếu (Global Path)', alpha=0.7)
        ax1.plot(actual_trajectory_x, actual_trajectory_y, 'r-', linewidth=2, label='Đường đi thực tế', alpha=0.8)
        ax1.plot(actual_trajectory_x[0], actual_trajectory_y[0], 'go', markersize=12, label='Điểm bắt đầu')
        ax1.plot(end_point.location.x, end_point.location.y, 'r*', markersize=15, label='Điểm đích')
        ax1.set_xlabel('X (m)', fontsize=11)
        ax1.set_ylabel('Y (m)', fontsize=11)
        ax1.set_title('So sánh Trajectory', fontsize=12, fontweight='bold')
        ax1.legend(loc='best', fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        
        # Subplot 2: Sai lệch theo từng trục X và Y
        ax2 = axes[0, 1]
        # Tính sai lệch với đường tham chiếu gần nhất
        errors_x = []
        errors_y = []
        for i in range(len(actual_trajectory_x)):
            # Tìm điểm gần nhất trên đường tham chiếu
            distances_to_ref = [(actual_trajectory_x[i] - rx[j])**2 + 
                               (actual_trajectory_y[i] - ry[j])**2 
                               for j in range(len(rx))]
            closest_idx = np.argmin(distances_to_ref)
            errors_x.append(actual_trajectory_x[i] - rx[closest_idx])
            errors_y.append(actual_trajectory_y[i] - ry[closest_idx])
        
        ax2.plot(timestamps, errors_x, 'b-', linewidth=2, label='Sai lệch X', alpha=0.7)
        ax2.plot(timestamps, errors_y, 'r-', linewidth=2, label='Sai lệch Y', alpha=0.7)
        ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax2.set_xlabel('Thời gian (s)', fontsize=11)
        ax2.set_ylabel('Sai lệch (m)', fontsize=11)
        ax2.set_title('Sai lệch theo trục X và Y', fontsize=12, fontweight='bold')
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        # Subplot 3: Khoảng cách đến đích theo thời gian
        ax3 = axes[1, 0]
        ax3.plot(timestamps, distances_to_goal, 'g-', linewidth=2, alpha=0.7)
        ax3.fill_between(timestamps, distances_to_goal, alpha=0.3, color='green')
        ax3.set_xlabel('Thời gian (s)', fontsize=11)
        ax3.set_ylabel('Khoảng cách (m)', fontsize=11)
        ax3.set_title('Khoảng cách đến đích theo thời gian', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Subplot 4: Thống kê sai lệch
        ax4 = axes[1, 1]
        cross_track_errors = [sqrt(ex**2 + ey**2) for ex, ey in zip(errors_x, errors_y)]
        
        # Tính quãng đường đã đi
        distance_traveled = sum([sqrt((actual_trajectory_x[i+1]-actual_trajectory_x[i])**2 + 
                               (actual_trajectory_y[i+1]-actual_trajectory_y[i])**2) 
                           for i in range(len(actual_trajectory_x)-1)]) if len(actual_trajectory_x) > 1 else 0
        
        stats_text = f"""
        📈 THỐNG KÊ SAI LỆCH
        
        Cross-Track Error (CTE):
        • Trung bình: {np.mean(cross_track_errors):.3f} m
        • Độ lệch chuẩn: {np.std(cross_track_errors):.3f} m
        • Max: {np.max(cross_track_errors):.3f} m
        • Min: {np.min(cross_track_errors):.3f} m
        
        Sai lệch trục X:
        • Trung bình: {np.mean(np.abs(errors_x)):.3f} m
        • Max: {np.max(np.abs(errors_x)):.3f} m
        
        Sai lệch trục Y:
        • Trung bình: {np.mean(np.abs(errors_y)):.3f} m
        • Max: {np.max(np.abs(errors_y)):.3f} m
        
        🎯 THÔNG TIN HÀNH TRÌNH
        • Tổng số bước: {step_count}
        • Thời gian: {timestamps[-1]:.1f} s
        • Quãng đường: {distance_traveled:.2f} m
        """
        
        ax4.text(0.1, 0.5, stats_text, transform=ax4.transAxes, 
                 fontsize=10, verticalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                 family='monospace')
        ax4.axis('off')
        
        plt.tight_layout()
        plt.savefig('../trajectory_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ Đã lưu biểu đồ tại: ../trajectory_analysis.png")
        plt.show()
        
        # In tổng kết
        print("\n" + "="*60)
        print("📊 TỔNG KẾT PHÂN TÍCH")
        print("="*60)
        print(f"Sai lệch trung bình (RMSE): {np.sqrt(np.mean([e**2 for e in cross_track_errors])):.3f} m")
        print(f"Sai lệch tối đa: {np.max(cross_track_errors):.3f} m")
        print(f"Tổng thời gian: {timestamps[-1]:.1f} giây")
        print(f"Tổng số bước điều khiển: {step_count}")
        print("="*60 + "\n")

#TODO: Calculate Planning duration based on S 

    # s = time.time()
    # while time.time() - s < 5:
    #      Ego.apply_control(carla.VehicleControl(1, 0, 0))
    #      state = get_current_states(Ego,None)
    #     #  print("Acc :",state["total_acc"])
    #     #  print("Vel :",state["speed"])
    # print("Applying brake")
    # s = time.time()
    # while time.time() - s < 5:
    #      Ego.apply_control(carla.VehicleControl(0, 0, 0.1))
    #      state = get_current_states(Ego, None)
    #      print("Acc :",state["total_acc"])
    #      print("Vel :",state["speed"])