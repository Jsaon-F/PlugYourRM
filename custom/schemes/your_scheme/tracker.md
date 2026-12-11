<my_tracker.py>
def __init__(self):
----------------------------------
两个重置函数
def _clear_track(self):清除跟踪状态(实现原理和__init__90%相同)
    def reset(self) -> None:直接调用traj_solver的重置函数，用静态值重置
----------------------------------------
找中心(特殊目标除外，特殊目标直接读取配置文件)
def _track_position(self, armor, entity, pos):
--------------------------------------------
\\目标选择
def _armor_angular_radius(armor, distance):负责提供判断的数据，核心逻辑在_visible_candidates()函数里
    def _visible_candidates(self, candidates, muzzle):核心逻辑处。功能:在muuzle处观测，去掉candidates (-> list)里被遮挡的目标
---------------------------
def _pack_selection(self, item, candidates):分类打包对象
def _select_observation(self, observations, timestamp, self_state):
优先跟踪上一帧的目标，不行就选最近的
-----------------------------
\\EKF运动预测相关
def _update_motion(self, entity, size, center_measurement, timestamp, board_yaw=None):
EKF匀速模型速度预测，返回三维速度矩阵
---------------------------------
\\弹道相关
def _aim_rates(self, point, velocity, self_state):给出目标观测到的角速度
def _muzzle_velocity(self, self_state):枪口三维速度向量计算
def _initial_fly_time(self, point, target_velocity, self_state,bullet_speed):
rgb(246, 14, 14) _smooth_aim(self, yaw, pitch, yaw_rate, pitch_rate, timestamp, self_state, alpha_override=None):加低通滤波，alpha
def _aim(self, point, self_state):直接瞄准(无提前量)
def _smooth_absolute_output();对yaw,pitch 的低通滤波(最终输出前平滑)
def _supervise_prediction;所见即所得
def _schedule_prediction;匀速外推模型函数
def _target_radius;算半径的
def _board_count(self, entity):
def _board_slot(self, yaw, entity):分辨每个板子(切板，跳变)
def _update_board_reference();基准点跟着转，相对静止
def _predict_spin_hit_point();
def _hold_control(self, timestamp, self_state):罚站指令
---------------------------------------
"主函数"和solve()一样被pipeline.tick()每帧调用
def step(self, obs, self_state) -> List[Prediction]: