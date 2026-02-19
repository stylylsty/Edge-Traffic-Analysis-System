import streamlit as st
import subprocess
import os
import time
import threading
import json
from flask import Flask, Response

# ================= 配置区 =================
IMAGE_PATH = "images/current_frame.jpg"
FLASK_PORT = 5000

# 交通灯参数
MIN_GREEN_TIME = 5   # 绿灯最短时间 (秒)
MAX_GREEN_TIME = 20  # 绿灯最长时间 (秒)
RED_TIME = 5         # 红灯时间 (秒)
YELLOW_TIME = 2      # 黄灯时间 (秒)
CONGESTION_THRESHOLD = 5 # 当车辆数超过多少时，视为拥堵
# ========================================

st.set_page_config(page_title="自适应交通信号控制系统", layout="wide")

# --- 1. 后台视频流服务器 (Flask) ---
app = Flask(__name__)

def get_frame():
    while True:
        try:
            if os.path.exists(IMAGE_PATH):
                with open(IMAGE_PATH, 'rb') as f:
                    data = f.read()
                if len(data) > 0:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + data + b'\r\n')
            time.sleep(0.033) 
        except Exception:
            time.sleep(0.01)

@app.route('/video_feed')
def video_feed():
    return Response(get_frame(), mimetype='multipart/x-mixed-replace; boundary=frame')

def run_flask():
    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    app.run(host='0.0.0.0', port=FLASK_PORT, threaded=True)

if 'flask_thread' not in st.session_state:
    t = threading.Thread(target=run_flask, daemon=True)
    t.start()
    st.session_state.flask_thread = True

# --- 2. 智能红绿灯逻辑类 (核心大脑) ---
class SmartTrafficLight:
    def __init__(self):
        self.state = "RED" # 初始状态
        self.timer = RED_TIME
        self.last_update = time.time()
        self.mode = "智能自适应模式"
        self.message = "等待车流..."

    def update(self, car_count):
        now = time.time()
        dt = now - self.last_update
        self.last_update = now
        
        # 倒计时
        self.timer -= dt

        # === 状态机逻辑 ===
        if self.state == "RED":
            if self.timer <= 0:
                self.state = "GREEN"
                self.timer = MIN_GREEN_TIME # 重置为基础绿灯时间
                self.message = "绿灯放行"

        elif self.state == "GREEN":
            # --- 核心算法：自适应延时 ---
            # 如果时间快到了 (< 2秒)，但车还很多 (> 阈值)，且还没超过最大时长
            # 那么：给绿灯“续命” 2秒
            if self.timer < 2 and car_count >= CONGESTION_THRESHOLD:
                # 检查是否已经太长了
                # 这里简化处理：我们只看能不能续，实际可以记录累计时间
                # 为了演示效果，我们直接加时间，显示出“智能感”
                self.timer += 2 
                if self.timer > MAX_GREEN_TIME:
                    self.timer = MAX_GREEN_TIME # 封顶
                else:
                    self.message = f"车流密集 ({car_count}辆) -> 自动延长绿灯!"
            else:
                self.message = "正常通行"

            # 倒计时结束变黄灯
            if self.timer <= 0:
                self.state = "YELLOW"
                self.timer = YELLOW_TIME
                self.message = "警示"

        elif self.state == "YELLOW":
            if self.timer <= 0:
                self.state = "RED"
                self.timer = RED_TIME
                self.message = "红灯禁行 (模拟横向通行)"

    def get_html(self):
        # 根据状态决定灯的颜色 (亮/暗)
        opacity_r = 1.0 if self.state == "RED" else 0.3
        opacity_y = 1.0 if self.state == "YELLOW" else 0.3
        opacity_g = 1.0 if self.state == "GREEN" else 0.3
        
        # 画三个圆圈
        return f"""
        <div style="background-color: #333; padding: 20px; border-radius: 20px; width: 120px; margin: 0 auto; border: 4px solid #555; text-align: center;">
            <div style="width: 80px; height: 80px; background-color: #ff5f5f; border-radius: 50%; margin: 10px auto; opacity: {opacity_r}; box-shadow: 0 0 {20 if self.state=='RED' else 0}px #ff5f5f;"></div>
            <div style="width: 80px; height: 80px; background-color: #f1c40f; border-radius: 50%; margin: 10px auto; opacity: {opacity_y}; box-shadow: 0 0 {20 if self.state=='YELLOW' else 0}px #f1c40f;"></div>
            <div style="width: 80px; height: 80px; background-color: #2ecc71; border-radius: 50%; margin: 10px auto; opacity: {opacity_g}; box-shadow: 0 0 {20 if self.state=='GREEN' else 0}px #2ecc71;"></div>
            <h2 style="color: white; font-family: monospace; margin-top: 10px;">{int(self.timer)+1}s</h2>
        </div>
        """

# 初始化全局信号机
if 'traffic_light' not in st.session_state:
    st.session_state.traffic_light = SmartTrafficLight()

# ================= 界面布局 =================
st.markdown("""
    <style>
    .metric-card {background-color: #1E1E1E; padding: 15px; border-radius: 10px; border: 1px solid #333; margin-bottom: 10px;}
    .status-text {font-size: 1.2rem; font-weight: bold; color: #aaa;}
    </style>
    """, unsafe_allow_html=True)

st.title("🚦 边缘计算自适应交通信号控制系统")

# 侧边栏
st.sidebar.header("控制台")
start_btn = st.sidebar.button("启动系统")
stop_btn = st.sidebar.button("停止系统")
st.sidebar.markdown("---")
st.sidebar.info("💡 说明: 当绿灯倒计时即将结束时，若检测到车流量大，系统会自动延长绿灯时间。")

col1, col2, col3 = st.columns([3, 1, 1])

# 1. 视频流
with col1:
    st.subheader("实时感知 (YOLOv8m)")
    html_code = f"""
        <div style="text-align: center;">
            <img src="http://localhost:{FLASK_PORT}/video_feed" 
                 style="width: 100%; border-radius: 10px; border: 2px solid #444;">
        </div>
    """
    st.markdown(html_code, unsafe_allow_html=True)

# 2. 信号机可视化
with col2:
    st.subheader("智能信号机")
    light_placeholder = st.empty()

# 3. 数据面板
with col3:
    st.subheader("决策数据")
    fps_metric = st.empty()
    count_metric = st.empty()
    logic_log = st.empty()

# --- 进程管理 ---
if 'proc' not in st.session_state:
    st.session_state.proc = None

if start_btn and st.session_state.proc is None:
    st.session_state.proc = subprocess.Popen(["./build/demo"], stdout=subprocess.PIPE, text=True, cwd=os.getcwd())

if stop_btn and st.session_state.proc:
    st.session_state.proc.terminate()
    st.session_state.proc = None

# --- 主循环 ---
if st.session_state.proc:
    try:
        # 读取 C++ 数据
        line = st.session_state.proc.stdout.readline()
        if line and "JSON_DATA:" in line:
            json_str = line.replace("JSON_DATA: ", "").strip()
            try:
                data = json.loads(json_str)
                car_count = data['count']
                fps = data['fps']

                # === 更新信号机逻辑 ===
                st.session_state.traffic_light.update(car_count)
                
                # === 刷新界面 ===
                # 1. 画红绿灯
                light_placeholder.markdown(st.session_state.traffic_light.get_html(), unsafe_allow_html=True)
                
                # 2. 显示数据
                fps_metric.metric("FPS", int(fps))
                count_metric.metric("实时车流量", f"{car_count} 辆", delta_color="inverse")
                
                # 3. 显示决策日志
                log_color = "#2ecc71" if "延长" in st.session_state.traffic_light.message else "#aaa"
                logic_log.markdown(f"""
                <div class="metric-card">
                    <div style="color: #888; font-size: 0.8rem;">决策大脑状态</div>
                    <div style="color: {log_color}; font-weight: bold; font-size: 1.1rem;">
                        {st.session_state.traffic_light.message}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            except Exception:
                pass
        
        # 刷新频率
        time.sleep(0.1) 
        st.rerun()

    except Exception:
        pass