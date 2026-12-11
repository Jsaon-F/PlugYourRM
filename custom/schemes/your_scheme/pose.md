一个YourPoseSolver子类，父类是PoseSolver
--------------------------------------
\\关于父类:
def solve(self, frame, self_state):
接口规范，子类必须重构
def reset(self) -> None:
子类填充
def register_pose_solver(name, aliases=None):
注册位姿解算器，提供别名
--------------------------------------
\\关于子类：
def __init__(self):
引入实例化对象
def reset(self) -> None:        #clear
--------------------------
@staticmethod
def _pose_filter():
创建一个kalman filter实例
@staticmethod
def _pose_matrices(dt):
返回状态转移矩阵和过程噪声矩阵
@staticmethod
def _measurement_matrix():
八维向量包装成矩阵，给kalman
@staticmethod
def _wrap_angle(angle):
def _filtered_observations(self, observations, timestamp):
预测，平滑
def _pnp_observation(self, detection, self_state):
解算一个，包坐标系转换
def solve_one(self, detection, self_state):
专门处理Rune
def solve(self, frame, self_state) -> Observation: