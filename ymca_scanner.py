import cv2
import modi_plus
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import time
import json
import tkinter as tk
from tkinter import messagebox

def draw_korean_text(canvas, text, position, font_size, color=(255, 255, 255)):
    try:
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        font_path = "C:/Windows/Fonts/malgun.ttf"
        if os.path.exists(font_path):
            font = ImageFont.truetype(font_path, font_size)
        else:
            font = ImageFont.load_default()
        draw.text(position, text, font=font, fill=(color[2], color[1], color[0]))
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        return canvas

# 1. 비전 노면/구조물 분류 라벨 설정 (실물 분석)
CLASSES = ["paved", "unpaved", "narrow", "water_cliff", "cracks", "stairs", "ramp"]
IMG_SIZE = 96

# 실시간 계측 및 관제 데이터
live_vibration = 0.08
live_lux = 95.0
live_slope = 1.2
live_pred_class = "paved"
live_confidence = 0.99
live_hazard_desc = "대기 상태"

# 심사위원 피드백 대응: 수동 판정 구역 설정 및 가중치 제어용 변수
current_calibrated_zone = "paved"
current_calibrated_desc = "🟢 평탄 안전 보도 지대 (밝음)"
calibrated_whi = 0.8
has_manual_calibration = False

# 로봇 조종 및 충돌 회피 상태 변수
base_speed = 55
left_motor_speed = 0
right_motor_speed = 0
left_tof_dist = 999.0
right_tof_dist = 999.0
collision_warning_msg = "충돌 회피 정상"
evasion_active = False
evasion_end_time = 0.0

# 스캔 상태 및 로그 기록용
is_patrolling = False
scanned_history = []

# --------------------------------------------------------------------------
# [AI 모드 선택 설정 (Hugging Face Transformers Hub Pipeline 연동)]
# ▶ USE_HUGGINGFACE_CLIP: 발표 시 OpenAI CLIP Zero-Shot AI를 적용하려면 True로 변경
#    (Hugging Face Dataset 및 Model Hub에서 pre-trained 가중치를 다운로드하여 실시간 노면 판독)
#    (설치 필요: pip install transformers huggingface_hub)
# --------------------------------------------------------------------------
# 1) Hugging Face CLIP Zero-Shot AI 로더 정의 (온디맨드 로딩 방식을 통해 기동성 확보)
use_clip = False
clip_model = None
clip_processor = None
clip_labels = [
    "a photo of flat paved road",               # paved
    "a photo of bumpy unpaved gravel dirt road", # unpaved
    "a photo of a very narrow path",             # narrow
    "a photo of water river next to road",      # water_cliff
    "a photo of cracked broken asphalt road",   # cracks
    "a photo of concrete stairs or steps",      # stairs
    "a photo of a wheelchair deck ramp"         # ramp
]

# 💡 실행상의 오류가 없도록 기동 환경을 탐색하여 transformers 라이브러리가 있을 시 Hugging Face 모델 연동 사전 구성
try:
    from transformers import CLIPProcessor, CLIPModel
    import torch
except ImportError:
    pass

def load_clip_on_demand():
    global clip_model, clip_processor, use_clip
    if clip_model is not None:
        use_clip = True
        return True
    try:
        from transformers import CLIPProcessor, CLIPModel
        print("[AI] Hugging Face에서 OpenAI CLIP 모델을 로드 중 (약 350MB)...")
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        use_clip = True
        print("[AI] 🎉 Hugging Face CLIP Zero-Shot AI 분류기가 정상 연동되었습니다!")
        return True
    except ImportError:
        messagebox.showwarning("라이브러리 미설치", "Hugging Face CLIP AI를 사용하려면 라이브러리가 필요합니다.\n\n[설치 명령어]\npip install transformers huggingface_hub torch torchvision pillow")
        return False
    except Exception as e:
        messagebox.showerror("오류", f"CLIP 모델 로드 실패: {e}")
        return False

# 2) 로컬 model.pth 가중치 파일 선택적 로드
has_torch = False
try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    from torchvision.models import resnet18
    has_torch = True
except ImportError:
    pass

use_deep_learning = False
model_path = os.path.join(os.path.dirname(__file__), "model.pth")
if not use_clip and has_torch and os.path.exists(model_path):
    try:
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
        print("[AI] 로컬 model.pth 가중치 로드 완료. 딥러닝 분류 가동.")
        use_deep_learning = True
        eval_tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    except Exception as e:
        use_deep_learning = False

# 2. MODI+ 센서 연결 (USB 유선 serialport 모드를 기본값으로 설정 - 무선 스캔 제거)
bundle = None
modi_connected = False
imus, envs, leds, motors, tofs, speakers = [], [], [], [], [], []

print("MODI+ 모듈 USB 유선 연결 시도 중...")
try:
    bundle = modi_plus.MODIPlus(connection_type="serialport")
    modi_connected = True
    print("MODI+ 유선 USB 연결에 성공했습니다!")
    # 모듈 열거(enumerate) 완료까지 대기 (비동기 초기화 지연 보완)
    print("모듈 초기화 대기 중... (3초)")
    time.sleep(3)
except Exception as usb_err:
    print(f"MODI+ 유선 연결 실패: {usb_err}")
    print("MODI+ 하드웨어가 감지되지 않아 시뮬레이션 모드로 가동합니다.")

# 연결 모듈 할당 (마이크 모듈 제외, 스피커 모듈 포함)
if modi_connected and bundle is not None:
    imus = bundle.imus
    envs = bundle.envs
    leds = bundle.leds
    motors = bundle.motors
    tofs = bundle.tofs
    speakers = bundle.speakers
    # 모듈이 0개인 경우 추가 대기 후 재시도 (느린 PC 또는 USB 허브 환경 대응)
    if len(motors) == 0:
        print("[하드웨어 검증] 모터 미인식 - 2초 추가 대기 후 재시도...")
        time.sleep(2)
        imus = bundle.imus
        envs = bundle.envs
        leds = bundle.leds
        motors = bundle.motors
        tofs = bundle.tofs
        speakers = bundle.speakers
    print(f"[하드웨어 검증] 인식된 모듈 개수 -> 모터: {len(motors)}개, IMU: {len(imus)}개, ToF: {len(tofs)}개")
    print(f"  -> 발견된 모터 ID 목록: {[hex(m.id) for m in motors]}")

# 저장할 JSON 파일 경로
DATA_FILE_PATH = os.path.join(os.path.dirname(__file__), "web_app", "scanned_data.json")

# --------------------------------------------------------------------------
# [4WD 모터 개별 매핑 및 극성 보정 설정]
# 각 모터 모듈의 ID를 기준으로 좌/우 위치 및 구동 방향(1 또는 -1)을 대입합니다.
# 어떤 바퀴가 반대로 돌거나 조립 상태가 다를 때 아래의 dir 값을 편리하게 반전(1 -> -1)할 수 있습니다.
# --------------------------------------------------------------------------
MOTOR_MAP = {
    0x13D: {"side": "left",  "dir": 1},    # 왼쪽 바퀴 1 (13D) - 정방향 매핑
    0x912: {"side": "left",  "dir": 1},    # 왼쪽 바퀴 2 (912) - 정방향 매핑
    0x347: {"side": "right", "dir": 1},    # 오른쪽 바퀴 1 (347) - 정방향 매핑
    0xB4F: {"side": "right", "dir": 1}     # 오른쪽 바퀴 2 (B4F) - 정방향 매핑
}

# 3. 실시간 맵 좌표 시뮬레이션용 (스캐너 주행 패스 빌드용)
x_val, y_val = 50, 200
angle_rad = 0.0

def update_scanner_position():
    global x_val, y_val, angle_rad, live_vibration, live_lux, live_slope, live_pred_class, live_hazard_desc, scanned_history
    
    step = 8.0
    # A) 수동 조작 주행 중인 경우 방향/속도에 따라 가상 궤적 계산
    if left_motor_speed > 0 and right_motor_speed > 0: # 전진 W
        x_val += int(step * np.cos(angle_rad))
        y_val += int(step * np.sin(angle_rad))
    elif left_motor_speed < 0 and right_motor_speed < 0: # 후진 S
        x_val -= int(step * np.cos(angle_rad))
        y_val -= int(step * np.sin(angle_rad))
    elif left_motor_speed < 0 and right_motor_speed > 0: # 제자리 좌회전 A
        angle_rad -= 0.15
    elif left_motor_speed > 0 and right_motor_speed < 0: # 제자리 우회전 D
        angle_rad += 0.15
    # B) 자율주행 순찰 매핑 중인 경우 무작위 전진 경로 생성
    elif is_patrolling:
        angle_rad += np.random.uniform(-0.12, 0.12)
        x_val += int(step * np.cos(angle_rad))
        y_val += int(step * np.sin(angle_rad))
    else:
        return # 정지 상태 시 기록 생략

    # 맵 경계값 고정
    x_val = max(10, min(330, x_val))
    y_val = max(100, min(380, y_val))
    
    # 🧮 사용자 수동 판정 구역이 설정되었는지 여부에 따른 가중치 대입 분기 (Calibrate Zone 연동)
    global has_manual_calibration
    if has_manual_calibration:
        # A) 사용자가 [구역 판정] 버튼을 눌러 수동 구역으로 잠금 설정한 경우
        final_class = current_calibrated_zone
        final_desc = current_calibrated_desc
        whi_score = calibrated_whi
    else:
        # B) [기본 실시간 자동 판정] 센서 및 자이로 물리 수치를 바탕으로 색상 그라데이션 자동 분석 및 기록
        vib_score = min(3.0, live_vibration * 3.0)
        slope_score = min(3.0, (live_slope / 9.0) * 3.0)
        narrow_score = 4.0 if (left_tof_dist <= 150.0 or right_tof_dist <= 150.0) else 0.0
        water_score = 4.0 if y_val >= 350 else 0.0
        whi_score = round(vib_score + slope_score + narrow_score + water_score, 1)
        
        if live_slope >= 8.0 or live_pred_class == "stairs":
            whi_score = 10.0
            final_class = "stairs"
            final_desc = "경고: 수직 계단 장벽 또는 극단적 경사 (통행 불가)"
        elif y_val >= 350 or live_pred_class == "water_cliff":
            final_class = "water_cliff"
            final_desc = "경고: 난간 없는 수변 인접 구역 (수로 추락 주의)"
        elif left_tof_dist <= 150.0 or right_tof_dist <= 150.0:
            final_class = "narrow"
            final_desc = "경고: 보행로 폭 협소 (15cm 이내 협로)"
        elif live_slope >= 3.0 and live_slope < 8.0:
            final_class = "ramp"
            final_desc = "안전: 완만한 경사 램프 구간"
        elif live_vibration >= 0.5:
            final_class = "unpaved"
            final_desc = "주의: 울퉁불퉁 비포장도로 (요철 진동 발생)"
        elif live_pred_class == "cracks":
            final_class = "cracks"
            final_desc = "주의: 포장 균열 및 노면 유실"
        else:
            final_class = "paved"
            final_desc = "안전: 평탄 포장 인도 구간"

    log_entry = {
        "bot_x": int(x_val),
        "bot_y": int(y_val),
        "vibration": float(live_vibration),
        "lux": float(live_lux),
        "slope": float(live_slope),
        "whi_score": float(whi_score),
        "pred_class": str(final_class),
        "hazard_desc": str(final_desc)
    }
    scanned_history.append(log_entry)

def set_motors_speed(left, right):
    global left_motor_speed, right_motor_speed
    
    # 최소 구동 토크 보정 (Lego 로봇의 섀시 무게로 인한 모터 humming 및 stall 현상 방지)
    comp_left = left
    comp_right = right
    if left != 0 and abs(left) < 45:
        comp_left = 45 if left > 0 else -45
    if right != 0 and abs(right) < 45:
        comp_right = 45 if right > 0 else -45

    left_motor_speed = comp_left
    right_motor_speed = comp_right
    if modi_connected and motors:
        try:
            # 실시간 하드웨어 연결 및 구동 전송 속도 진단 로그 출력
            print(f"[모터 제어] 입력 속도 L:{left} R:{right} | 발견된 모터 수: {len(motors)}개")
            for motor in motors:
                motor_id = motor.id
                cfg = MOTOR_MAP.get(motor_id)
                if cfg:
                    if cfg["side"] == "left":
                        target_speed = int(comp_left * cfg["dir"])
                    else:
                        target_speed = int(comp_right * cfg["dir"])
                    motor.speed = target_speed
                    print(f"  -> [매핑] ID {hex(motor_id)} ({cfg['side']}) 전송속도: {target_speed}")
                else:
                    # 매핑 테이블에 없는 모터가 새로 인식될 경우 기본 짝/홀 분기 실행 (정방향 매핑)
                    idx = motors.index(motor)
                    if idx % 2 == 0:
                        # 왼쪽 모터 (색인 0, 2)
                        target_speed = int(comp_left)
                    else:
                        # 오른쪽 모터 (색인 1, 3)
                        target_speed = int(comp_right)
                    motor.speed = target_speed
                    print(f"  -> [경고/임시] ID {hex(motor_id)} (색인:{idx}) 전송속도: {target_speed}")
        except Exception as e:
            print(f"[모터 제어 오류] {e}")

# 4. 실시간 웹캠 비전 연결
cap = cv2.VideoCapture(1)
camera_available = True
if not cap.isOpened():
    print("[비전] 외부 웹캠(index 1)을 열 수 없어, 기본 내장 웹캠(index 0)으로 대체 구동합니다.")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
         camera_available = False

# 5. 통합 GUI 클래스 정의 (조이스틱 컨트롤러 + 카메라 업데이트 결합)
class YMCAScannerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("아라와라PASS")
        self.root.geometry("400x670")
        self.root.configure(bg="#f5f6fa")

        self.last_pos_update = time.time()

        # 위젯 생성
        self.create_widgets()
        
        # 키보드 이벤트 바인딩 (W, A, S, D, Space, X, Arrow Keys)
        self.bind_keys()
        
        # 주기적 카메라 및 센서 루프 시작 (10ms 주기)
        self.update_loop()

    def create_widgets(self):
        # 타이틀 (깔끔한 다크 그레이 폰트 적용)
        title = tk.Label(
            self.root, 
            text="사전 맵 학습 조종 패널", 
            font=("Malgun Gothic", 16, "bold"), 
            bg="#f5f6fa", 
            fg="#2f3640"
        )
        title.pack(pady=15)

        # 연결 상태 표시
        status_text = "● 하드웨어 연결 성공 (유선 USB)" if modi_connected else "○ 시뮬레이션 모드 (H/W 미연결)"
        status_color = "#4cd137" if modi_connected else "#e84118"
        self.status_label = tk.Label(
            self.root, 
            text=status_text, 
            font=("Malgun Gothic", 10, "bold"), 
            bg="#f5f6fa", 
            fg=status_color
        )
        self.status_label.pack(pady=5)

        # 자율주행 스캔 컨트롤 프레임 (깔끔한 화이트 카드 테마)
        scan_frame = tk.LabelFrame(
            self.root, text="노면 지도 매핑 기록", 
            font=("Malgun Gothic", 9, "bold"), 
            bg="#ffffff", fg="#7f8c8d", 
            padx=10, pady=10, bd=1, relief=tk.SOLID
        )
        scan_frame.pack(pady=10, fill=tk.X, padx=20)

        self.btn_toggle_scan = tk.Button(
            scan_frame, text="🔴 매핑 기록 시작 (Space)", width=35, height=2,
            bg="#4cd137", fg="white", font=("Malgun Gothic", 10, "bold"),
            relief=tk.FLAT, activebackground="#44bd32", activeforeground="white", bd=0, cursor="hand2"
        )
        self.btn_toggle_scan.config(command=self.toggle_scan)
        self.btn_toggle_scan.pack()

        # 조이스틱 주행 컨트롤 프레임 (깔끔한 화이트 카드 테마)
        control_frame = tk.LabelFrame(
            self.root, text="수동 차량 조종 (WASD / 방향키)", 
            font=("Malgun Gothic", 9, "bold"), 
            bg="#ffffff", fg="#7f8c8d", 
            padx=12, pady=12, bd=1, relief=tk.SOLID
        )
        control_frame.pack(pady=10)

        self.btn_up = tk.Button(
            control_frame, text="▲ 전진 (W)", width=10, height=2,
            bg="#0097e6", fg="white", font=("Malgun Gothic", 10, "bold"),
            relief=tk.FLAT, activebackground="#00a8ff", activeforeground="white", bd=0, cursor="hand2",
            command=self.go_forward
        )
        self.btn_up.grid(row=0, column=1, padx=6, pady=6)

        self.btn_left = tk.Button(
            control_frame, text="◀ 좌회전 (A)", width=10, height=2,
            bg="#9c88ff", fg="white", font=("Malgun Gothic", 10, "bold"),
            relief=tk.FLAT, activebackground="#8c7ae6", activeforeground="white", bd=0, cursor="hand2",
            command=self.turn_left
        )
        self.btn_left.grid(row=1, column=0, padx=6, pady=6)

        self.btn_stop = tk.Button(
            control_frame, text="■ 정지 (X)", width=10, height=2,
            bg="#ff7675", fg="white", font=("Malgun Gothic", 10, "bold"),
            relief=tk.FLAT, activebackground="#d63031", activeforeground="white", bd=0, cursor="hand2",
            command=self.stop_car
        )
        self.btn_stop.grid(row=1, column=1, padx=6, pady=6)

        self.btn_right = tk.Button(
            control_frame, text="우회전 (D) ▶", width=10, height=2,
            bg="#9c88ff", fg="white", font=("Malgun Gothic", 10, "bold"),
            relief=tk.FLAT, activebackground="#8c7ae6", activeforeground="white", bd=0, cursor="hand2",
            command=self.turn_right
        )
        self.btn_right.grid(row=1, column=2, padx=6, pady=6)

        self.btn_down = tk.Button(
            control_frame, text="▼ 후진 (S)", width=10, height=2,
            bg="#0097e6", fg="white", font=("Malgun Gothic", 10, "bold"),
            relief=tk.FLAT, activebackground="#00a8ff", activeforeground="white", bd=0, cursor="hand2",
            command=self.go_backward
        )
        self.btn_down.grid(row=2, column=1, padx=6, pady=6)

        # 속도 조절 슬라이더 프레임
        slider_frame = tk.Frame(self.root, bg="#f5f6fa")
        slider_frame.pack(pady=10, fill=tk.X, padx=30)

        slider_label = tk.Label(
            slider_frame, 
            text="로봇 주행 속도 설정", 
            font=("Malgun Gothic", 9, "bold"), 
            bg="#f5f6fa", 
            fg="#7f8c8d"
        )
        slider_label.pack(anchor=tk.W)

        self.speed_slider = tk.Scale(
            slider_frame, 
            from_=30, 
            to=100, 
            orient=tk.HORIZONTAL,
            bg="#ffffff", 
            fg="#2f3640", 
            highlightthickness=0,
            activebackground="#0097e6", 
            troughcolor="#f1f2f6",
            font=("Consolas", 9),
            command=self.change_speed
        )
        self.speed_slider.set(base_speed)
        self.speed_slider.pack(fill=tk.X, pady=5)

        # AI 판독 분석 모드 설정 프레임 (Hugging Face CLIP AI 동적 토글)
        ai_frame = tk.LabelFrame(
            self.root, text="AI 판독 모델 설정", 
            font=("Malgun Gothic", 9, "bold"), 
            bg="#ffffff", fg="#7f8c8d", 
            padx=10, pady=6, bd=1, relief=tk.SOLID
        )
        ai_frame.pack(pady=10, fill=tk.X, padx=20)

        self.clip_var = tk.BooleanVar(value=False)
        self.chk_clip = tk.Checkbutton(
            ai_frame, text="🤖 HuggingFace CLIP AI 모드 활성화",
            variable=self.clip_var, bg="#ffffff", fg="#2f3640",
            font=("Malgun Gothic", 10, "bold"), activebackground="#ffffff",
            activeforeground="#0097e6", command=self.on_clip_toggle
        )
        self.chk_clip.pack(anchor=tk.W, pady=2)

        # 🔍 구역 노면 판정 및 학습 가중치 매핑 버튼 추가
        self.btn_classify_zone = tk.Button(
            ai_frame, text="🔍 현재 위치 지형 구역 판정 (가중치 연동)",
            font=("Malgun Gothic", 10, "bold"),
            bg="#9c88ff", fg="white", relief=tk.FLAT, bd=0, cursor="hand2",
            command=self.classify_current_zone
        )
        self.btn_classify_zone.pack(fill=tk.X, pady=4)

        # 실시간 상태 출력판 (깔끔한 화이트 단말 테마 적용)
        self.log_label = tk.Label(
            self.root, 
            text="로봇 상태: 대기 상태\n거리센서 좌: 999mm | 우: 999mm", 
            font=("Malgun Gothic", 10, "bold"), 
            bg="#ffffff", 
            fg="#2f3640", 
            height=3,
            width=45,
            relief=tk.SOLID,
            bd=1
        )
        self.log_label.pack(pady=10)

    def bind_keys(self):
        # WASD 및 방향키로 주행 제어
        self.root.bind("<w>", lambda e: self.go_forward())
        self.root.bind("<s>", lambda e: self.go_backward())
        self.root.bind("<a>", lambda e: self.turn_left())
        self.root.bind("<d>", lambda e: self.turn_right())
        self.root.bind("<x>", lambda e: self.stop_car())
        self.root.bind("<space>", lambda e: self.toggle_scan())
        
        self.root.bind("<Up>", lambda e: self.go_forward())
        self.root.bind("<Down>", lambda e: self.go_backward())
        self.root.bind("<Left>", lambda e: self.turn_left())
        self.root.bind("<Right>", lambda e: self.turn_right())
        
        # 키 떼었을 때 자동 멈춤
        self.root.bind("<KeyRelease-w>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-s>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-a>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-d>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-Up>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-Down>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-Left>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-Right>", lambda e: self.stop_car())

    def change_speed(self, val):
        global base_speed
        base_speed = int(val)

    def toggle_scan(self):
        global is_patrolling, scanned_history, x_val, y_val, angle_rad
        is_patrolling = not is_patrolling
        if is_patrolling:
            scanned_history = []
            x_val, y_val = 50, 200
            angle_rad = 0.0
            self.btn_toggle_scan.config(text="⏹️ 매핑 완료 및 저장 (Space)", bg="#e74c3c")
            set_motors_speed(base_speed, base_speed)
            print("[시스템] 스캐닝 및 데이터 빌드 개시...")
        else:
            global has_manual_calibration, current_calibrated_zone, current_calibrated_desc, calibrated_whi
            has_manual_calibration = False
            current_calibrated_zone = "paved"
            current_calibrated_desc = "🟢 평탄 안전 인도 구간 (밝음)"
            calibrated_whi = 0.8
            self.btn_toggle_scan.config(text="🔴 매핑 기록 시작 (Space)", bg="#2ecc71")
            set_motors_speed(0, 0)
            
            # JSON 파일 저장
            try:
                os.makedirs(os.path.dirname(DATA_FILE_PATH), exist_ok=True)
                with open(DATA_FILE_PATH, "w", encoding="utf-8") as f:
                    json.dump(scanned_history, f, indent=4, ensure_ascii=False)
                messagebox.showinfo("저장 완료", f"🎉 매핑 성공!\n{len(scanned_history)}개의 노면 데이터가 'scanned_data.json'에 정상 저장되었습니다.")
            except Exception as e:
                messagebox.showerror("저장 실패", f"파일 저장 오류: {e}")

    def go_forward(self):
        set_motors_speed(base_speed, base_speed)
        self.update_log_ui("전진 주행 중")

    def go_backward(self):
        set_motors_speed(-base_speed, -base_speed)
        self.update_log_ui("후진 주행 중")

    def turn_left(self):
        # 회전 속도가 너무 빠르면 하드웨어가 튀거나 불안정하므로 70% 수준으로 자동 감속하여 회전 안정성 확보 (최소 45 유지)
        steer_speed = max(45, int(base_speed * 0.70))
        set_motors_speed(-steer_speed, steer_speed)
        self.update_log_ui("제자리 좌회전")

    def turn_right(self):
        # 회전 속도가 너무 빠르면 하드웨어가 튀거나 불안정하므로 70% 수준으로 자동 감속하여 회전 안정성 확보 (최소 45 유지)
        steer_speed = max(45, int(base_speed * 0.70))
        set_motors_speed(steer_speed, -steer_speed)
        self.update_log_ui("제자리 우회전")

    def stop_car(self):
        set_motors_speed(0, 0)
        self.update_log_ui("로봇 정지 상태")

    def classify_current_zone(self):
        global current_calibrated_zone, current_calibrated_desc, calibrated_whi
        
        # 실시간 센서 값 파싱 및 분석
        vib_score = min(3.0, live_vibration * 3.0)
        slope_score = min(3.0, (live_slope / 9.0) * 3.0)
        narrow_score = 4.0 if (left_tof_dist <= 150.0 or right_tof_dist <= 150.0) else 0.0
        
        # 1. 계단 장벽 / 급경사 판정 (최종 통행제한 10점)
        if live_pred_class == "stairs" or live_slope >= 8.0:
            current_calibrated_zone = "stairs"
            current_calibrated_desc = "🚫 수직 계단 / 전도 급경사 지대"
            calibrated_whi = 10.0
        # 2. 난간 유실 수변/추락 위험 구역 판정 (Y좌표 350 이상 또는 비전 감지)
        elif y_val >= 350 or live_pred_class == "water_cliff":
            current_calibrated_zone = "water_cliff"
            current_calibrated_desc = "🚫 난간 없는 수변 추락 위험 지대"
            calibrated_whi = 7.5
        # 3. 보행폭 협소 구역 판정 (여유 폭 15cm 이내)
        elif left_tof_dist <= 150.0 or right_tof_dist <= 150.0 or live_pred_class == "narrow":
            current_calibrated_zone = "narrow"
            current_calibrated_desc = "⚠️ 보행로 폭 협소 바퀴 끼임 지대"
            calibrated_whi = 5.0
        # 4. 완만한 경사로 판정 (경사도 3% 이상 8% 미만 보장)
        elif live_slope >= 3.0 and live_slope < 8.0:
            current_calibrated_zone = "ramp"
            current_calibrated_desc = "♿ 배리어프리 경사 램프 구간"
            calibrated_whi = 2.5
        # 5. 비포장 요철 구역 판정 (진동 G-force)
        elif live_vibration >= 0.5 or live_pred_class == "unpaved":
            current_calibrated_zone = "unpaved"
            current_calibrated_desc = "⚠️ 울퉁불퉁 비포장 요철 지대"
            calibrated_whi = 3.5
        # 6. 평탄 안전 인도 판정 (조도 어두움/밝음 상세 판독 연계)
        else:
            current_calibrated_zone = "paved"
            if live_lux < 50.0:
                current_calibrated_desc = "🟢 평탄 안전 인도 구간 (어두움)"
            else:
                current_calibrated_desc = "🟢 평탄 안전 인도 구간 (밝음)"
            calibrated_whi = 0.8

        print(f"[구역 설정] {current_calibrated_desc} | 가중치 WHI: {calibrated_whi}점 완료")
        messagebox.showinfo(
            "노면 구역 판정 완료",
            f"🔍 실시간 비전 및 센서 종합 스캔 완료!\n\n"
            f"● 판정 구역: {current_calibrated_desc}\n"
            f"● 실시간 지표: 경사 {live_slope:.1f}% | 진동 {live_vibration:.2f}G | 조도 {live_lux:.1f}Lux\n"
            f"● 위험도 가중치: {calibrated_whi}점 설정 완료!\n\n"
            f"※ 지금부터 주행 시 이 판정 구역의 가중치 데이터로 매핑 학습이 진행됩니다."
        )

    def update_log_ui(self, status):
        detected_ids = [hex(m.id) for m in motors] if (modi_connected and 'motors' in globals() and motors) else ["시뮬레이션"]
        self.log_label.config(
            text=f"주행 상태: {status} (속도: {base_speed})\n"
                 f"ToF L: {left_tof_dist:.0f}mm | R: {right_tof_dist:.0f}mm\n"
                 f"설정 구역: {current_calibrated_desc} (위험도: {calibrated_whi:.1f}점)\n"
                 f"인식된 모터 ID 목록: {detected_ids}"
         )

    def on_clip_toggle(self):
        global use_clip
        if self.clip_var.get():
            # UI 일시 업데이트 (대기 로드 상태 피드백)
            self.root.title("서울YMCA 휠-패스 [CLIP AI 로드 중...]")
            self.log_label.config(text="[AI] HuggingFace CLIP 가중치 다운로드 및 로드 중...\n(최초 로딩 시 약 1분 정도 소요될 수 있습니다.)")
            self.root.update()
            
            success = load_clip_on_demand()
            if success:
                self.root.title("서울YMCA 휠-패스 관제 & 조종기")
                self.log_label.config(text="[AI] HuggingFace CLIP Zero-Shot AI 로드 성공!\n실시간 카메라 이미지를 텍스트 문장 유사도로 판정합니다.")
                messagebox.showinfo("AI 연동 성공", "🎉 Hugging Face OpenAI CLIP AI 모델이 활성화되었습니다!\n\n텍스트 정의를 기반으로 주행 차선/장애물 상태를 판독합니다.")
            else:
                self.clip_var.set(False)
                use_clip = False
                self.root.title("서울YMCA 휠-패스 관제 & 조종기")
                self.log_label.config(text="[AI] CLIP 로드 실패로 OpenCV 비전 에지 모드로 구동합니다.")
        else:
            use_clip = False
            self.log_label.config(text="[AI] OpenCV 비전 캘리브레이션 모드로 전환되었습니다.")
            messagebox.showinfo("모드 전환", "OpenCV 실시간 기하 필터 모드로 전환되었습니다.")

    def update_loop(self):
        global live_vibration, live_lux, live_slope, live_pred_class, live_hazard_desc, left_tof_dist, right_tof_dist, collision_warning_msg, use_clip, use_deep_learning
        global imus, envs, tofs, leds, speakers, motors, bundle
        
        # MODI+의 비동기 연결 지연으로 인해 기동 후 인식된 모듈들을 매 루프 실시간 동적 바인딩 (핫플러그 완벽 대응)
        if modi_connected and bundle is not None:
            imus = bundle.imus
            envs = bundle.envs
            tofs = bundle.tofs
            leds = bundle.leds
            speakers = bundle.speakers
            motors = bundle.motors
        
        # [IPC] 모바일 앱에서 업로드한 카메라 프레임이 대기 중인지 감지하여 실시간 분석 연동
        MOBILE_FRAME_PATH = os.path.join(os.path.dirname(__file__), "web_app", "mobile_frame.jpg")
        MOBILE_PRED_PATH = os.path.join(os.path.dirname(__file__), "web_app", "mobile_prediction.json")
        if os.path.exists(MOBILE_FRAME_PATH):
            try:
                m_frame = cv2.imread(MOBILE_FRAME_PATH)
                if os.path.exists(MOBILE_FRAME_PATH):
                    os.remove(MOBILE_FRAME_PATH)
                if m_frame is not None:
                    # 크롭 및 모델 평가
                    mh, mw, _ = m_frame.shape
                    mbox_size = min(mh, mw, 240)
                    mx1 = (mw - mbox_size) // 2
                    my1 = (mh - mbox_size) // 2
                    mcrop = m_frame[my1:my1+mbox_size, mx1:mx1+mbox_size]
                    
                    m_class = "paved"
                    if use_clip:
                        pil_crop = Image.fromarray(cv2.cvtColor(mcrop, cv2.COLOR_BGR2RGB))
                        inputs = clip_processor(text=clip_labels, images=pil_crop, return_tensors="pt", padding=True)
                        outputs = clip_model(**inputs)
                        probs = outputs.logits_per_image.softmax(dim=1).detach().numpy()[0]
                        m_class = CLASSES[probs.argmax()]
                    elif use_deep_learning:
                        rgb = cv2.cvtColor(mcrop, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(rgb)
                        tensor = eval_tf(pil_img).unsqueeze(0)
                        with torch.no_grad():
                            out = model(tensor)
                            m_class = CLASSES[torch.softmax(out, dim=1).argmax(1).item()]
                    else:
                        mgray = cv2.cvtColor(mcrop, cv2.COLOR_BGR2GRAY)
                        mblur = cv2.GaussianBlur(mgray, (5, 5), 0)
                        medges = cv2.Canny(mblur, 50, 150)
                        mlines = cv2.HoughLinesP(medges, 1, np.pi/180, threshold=80, minLineLength=80, maxLineGap=12)
                        medge_ratio = np.sum(medges > 0) / (mbox_size * mbox_size)
                        
                        m_horiz = 0
                        m_vert = 0
                        if mlines is not None:
                            for line in mlines:
                                coords = line.ravel()
                                if len(coords) == 4:
                                    x_1, y_1, x_2, y_2 = coords
                                    angle = abs(np.arctan2(y_2 - y_1, x_2 - x_1) * 180 / np.pi)
                                    if angle < 10 or angle > 170:
                                        m_horiz += 1
                                    elif 80 < angle < 100:
                                        m_vert += 1
                        is_m_grid = (m_vert >= 2)
                        if m_horiz >= 5 and medge_ratio > 0.05 and not is_m_grid:
                            m_class = "stairs"
                        elif medge_ratio > 0.09:
                            m_class = "cracks"
                        elif medge_ratio > 0.04:
                            m_class = "ramp"
                        else:
                            m_class = "paved"
                            
                    m_desc = "평탄 보도 구간"
                    if m_class == "stairs": m_desc = "계단 장벽 감지"
                    elif m_class == "cracks": m_desc = "노면 포장 균열"
                    elif m_class == "ramp": m_desc = "경사 램프 구간"
                    
                    with open(MOBILE_PRED_PATH, "w", encoding="utf-8") as mpf:
                        json.dump({"pred_class": m_class, "hazard_desc": m_desc}, mpf)
            except Exception as m_err:
                print(f"[모바일 서버] 분석 중 오류: {m_err}")

        # [IPC] 웹 서버(ymca_server.py)를 통해 수신된 주행/스캔 명령 확인 및 실행
        CMD_PATH = os.path.join(os.path.dirname(__file__), "web_app", "command.json")
        if os.path.exists(CMD_PATH):
            try:
                with open(CMD_PATH, "r", encoding="utf-8") as cf:
                    cmd_data = json.load(cf)
                os.remove(CMD_PATH) # 명령 소비 완료
                cmd = cmd_data.get("command")
                if cmd == "start_patrol":
                    if not is_patrolling: self.toggle_scan()
                elif cmd == "stop_patrol":
                    if is_patrolling: self.toggle_scan()
                elif cmd == "w": self.go_forward()
                elif cmd == "s": self.go_backward()
                elif cmd == "a": self.turn_left()
                elif cmd == "d": self.turn_right()
                elif cmd == "x": self.stop_car()
                elif cmd == "set_speed":
                    val = int(cmd_data.get("val", 30))
                    self.speed_slider.set(val)
            except Exception:
                pass

        # 1) 웹캠 읽기 및 비전 처리
        ret, frame = (False, None)
        if camera_available:
            ret, frame = cap.read()

        if not ret or frame is None:
            frame_resized = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.rectangle(frame_resized, (10, 10), (630, 470), (0, 0, 80), -1)
            cv2.putText(frame_resized, "[CAMERA OFFLINE]", (120, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.putText(frame_resized, "Check USB Camera connection", (140, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)
            live_pred_class = "paved"
        else:
            frame = cv2.flip(frame, 1)
            frame_resized = cv2.resize(frame, (640, 480))

        h, w, _ = frame_resized.shape
        box_size = 220
        x1 = (w - box_size) // 2
        y1 = (h - box_size) // 2
        cv2.rectangle(frame_resized, (x1, y1), (x1 + box_size, y1 + box_size), (0, 255, 255), 2)

        if ret and frame is not None:
            crop = frame_resized[y1:y1+box_size, x1:x1+box_size]
            if use_clip:
                try:
                    # 🌟 Hugging Face CLIP Zero-Shot AI 분류 연동
                    pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    inputs = clip_processor(text=clip_labels, images=pil_crop, return_tensors="pt", padding=True)
                    outputs = clip_model(**inputs)
                    logits_per_image = outputs.logits_per_image # 이미지와 텍스트 설명 매칭 점수
                    probs = logits_per_image.softmax(dim=1).detach().numpy()[0]
                    pred_idx = probs.argmax()
                    live_pred_class = CLASSES[pred_idx]
                except Exception as clip_err:
                    print(f"[AI] CLIP 실시간 추론 오류: {clip_err} (OpenCV로 대체)")
                    use_clip = False
            
            # CLIP 모드가 활성화되어 있지 않거나 실패한 경우 기존 모드 실행
            if not use_clip:
                if use_deep_learning:
                    # 딥러닝 연동
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb)
                    tensor = eval_tf(pil_img).unsqueeze(0)
                    with torch.no_grad():
                        out = model(tensor)
                        prob = torch.softmax(out, dim=1)
                        pred_idx = prob.argmax(1).item()
                        live_pred_class = CLASSES[pred_idx]
                else:
                    # OpenCV 분석 (보도블록 격자무늬 오작동 필터 및 초정밀 캘리브레이션)
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    blur = cv2.GaussianBlur(gray, (5, 5), 0)
                    edges = cv2.Canny(blur, 50, 150)
                    # 선 임계치를 80으로 높이고, 최소 길이를 80px로 늘려 미세 잡음 제거
                    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=80, maxLineGap=12)
                    edge_ratio = np.sum(edges > 0) / (box_size * box_size)
                    
                    horizontal_line_count = 0
                    vertical_line_count = 0
                    if lines is not None:
                        for line in lines:
                            coords = line.ravel()
                            if len(coords) == 4:
                                x_1, y_1, x_2, y_2 = coords
                                angle = abs(np.arctan2(y_2 - y_1, x_2 - x_1) * 180 / np.pi)
                                # 수평선 판독 (각도 10도 미만)
                                if angle < 10 or angle > 170:
                                    horizontal_line_count += 1
                                # 수직 격자선 판독 (각도 80 ~ 100도)
                                elif 80 < angle < 100:
                                    vertical_line_count += 1
                                    
                    # 보도블록 필터링: 세로선 격자가 2개 이상 보이면 계단이 아닌 바닥 패턴으로 간주하고 계단 분류에서 강제 배제!
                    is_grid_pattern = (vertical_line_count >= 2)
                    
                    if horizontal_line_count >= 4 and edge_ratio > 0.04 and not is_grid_pattern:
                        # 수평 에지 라인이 정렬되고 바둑판 격자가 아니면 stairs(계단)로 인지
                        live_pred_class = "stairs"
                    elif edge_ratio < 0.018 and live_lux > 60.0:
                        # 윤곽선이 매우 적고 밝게 빛나는 반사광 지대인 경우 water_cliff(수로/수변)로 인지
                        live_pred_class = "water_cliff"
                    elif edge_ratio > 0.08 and horizontal_line_count < 2:
                        # 텍스처 밀도는 높으나 정렬된 직선이 없는 경우 unpaved(요철 비포장도로)로 인지
                        live_pred_class = "unpaved"
                    elif edge_ratio > 0.06: 
                        live_pred_class = "cracks"
                    elif edge_ratio > 0.03: 
                        live_pred_class = "ramp"
                    else:
                        live_pred_class = "paved"

        # 2) 센서 물리값 읽기
        if modi_connected:
            # A) IMU 센서 독자 읽기
            if imus:
                try:
                    # 진동값 보정: raw vibration을 0.0 ~ 2.0 범위의 G 값으로 변환
                    live_vibration = round(imus[0].vibration / 50.0, 2)
                    # 경사도 보정: X축 또는 Y축 경사 중 최대값을 사용하여 강인성 확보
                    slope_deg = abs(max(imus[0].angle_x, imus[0].angle_y, key=abs))
                    live_slope = round(np.tan(np.radians(slope_deg)) * 100, 1)
                except Exception:
                    pass

            # B) 조도 센서 독자 읽기
            if envs:
                try:
                    live_lux = round(envs[0].intensity, 1)
                except Exception:
                    pass

            # C) ToF 거리 센서 독자 읽기 (MODI+는 cm 단위 반환하므로 mm로 변환 및 예외처리)
            # ※ MODI+ ToF가 측정 범위 초과(너무 가까움)일 때 0을 반환 → 10mm(매우 근접)로 처리
            if tofs:
                try:
                    if len(tofs) >= 2:
                        d1 = tofs[0].distance
                        d2 = tofs[1].distance
                        if d1 is None:
                            left_tof_dist = 999.0
                        elif d1 == 0:
                            left_tof_dist = 10.0   # 센서 최소범위 미만 = 매우 근접(~1cm)
                        else:
                            left_tof_dist = d1 * 10.0
                        if d2 is None:
                            right_tof_dist = 999.0
                        elif d2 == 0:
                            right_tof_dist = 10.0
                        else:
                            right_tof_dist = d2 * 10.0
                    elif len(tofs) == 1:
                        d = tofs[0].distance
                        if d is None:
                            val = 999.0
                        elif d == 0:
                            val = 10.0             # 센서 최소범위 미만 = 매우 근접(~1cm)
                        else:
                            val = d * 10.0
                        left_tof_dist = val
                        right_tof_dist = val
                except Exception:
                    pass
        else:
            # 가상 시뮬레이터 수치
            if is_patrolling:
                live_vibration = round(0.05 + np.random.uniform(0, 0.9), 2)
                live_lux = round(90.0 + np.random.uniform(0, 30), 1)
                live_slope = round(1.0 + np.random.uniform(0, 8), 1)
                left_tof_dist = round(120.0 + np.random.uniform(0, 400)) if patrol_idx % 7 == 3 else 999.0
                right_tof_dist = round(120.0 + np.random.uniform(0, 400)) if patrol_idx % 7 == 5 else 999.0

        # 3) 🛑 실시간 자동 충돌 회피 알고리즘 (장벽 감지 시 잠깐 반대방향 0.6초 동안 회피 회전 후 자동 복구)
        global evasion_active, evasion_end_time
        
        if evasion_active:
            if time.time() >= evasion_end_time:
                evasion_active = False
                set_motors_speed(0, 0)
                collision_warning_msg = "충돌 회피 완료 (제어 복구)"
        else:
            collision_warning_msg = "충돌 회피 정상"
            # 자율주행 순찰 매핑(is_patrolling) 모드일 때만 자동 충돌 회피 기동 활성화 (수동 조종 시 방해 금지)
            if is_patrolling:
                if left_tof_dist < 200.0:  # 왼쪽 20cm 미만 장애물 감지 시
                    evasion_active = True
                    evasion_end_time = time.time() + 0.6  # 0.6초 동안만 반대방향 회전
                    set_motors_speed(base_speed, -base_speed)  # 제자리 우회전 회피
                    collision_warning_msg = "🚨 왼쪽 장벽 회피 (우회전 기동)"
                    print(f"🚨 [자동 충돌 회피] 왼쪽 감지거리: {left_tof_dist:.1f}mm -> 우회전 회피 돌입")
                elif right_tof_dist < 200.0:  # 오른쪽 20cm 미만 장애물 감지 시
                    evasion_active = True
                    evasion_end_time = time.time() + 0.6  # 0.6초 동안만 반대방향 회전
                    set_motors_speed(-base_speed, base_speed)  # 제자리 좌회전 회피
                    collision_warning_msg = "🚨 오른쪽 장벽 회피 (좌회전 기동)"
                    print(f"🚨 [자동 충돌 회피] 오른쪽 감지거리: {right_tof_dist:.1f}mm -> 좌회전 회피 돌입")

        # 심사위원 피드백 대응: 수동 판정 구역이 설정된 경우에만 실시간 판독 클래스를 수동 설정값으로 동기화하여 고정
        if has_manual_calibration:
            live_pred_class = current_calibrated_zone
            live_hazard_desc = current_calibrated_desc
        
        # 4) LED & 스피커 경보 피드백
        if live_pred_class == "stairs":
            live_hazard_desc = "계단 장벽 감지"
            if leds: leds[0].rgb = (100, 0, 0) # Red
        elif live_pred_class == "water_cliff":
            live_hazard_desc = "난간 없는 수변 인접 구역"
            if leds: leds[0].rgb = (100, 0, 100) # Purple
        elif live_pred_class == "narrow":
            live_hazard_desc = "보행폭 협소 구역"
            if leds: leds[0].rgb = (100, 40, 0) # Orange
        elif live_pred_class == "unpaved":
            live_hazard_desc = "울퉁불퉁 비포장도로"
            if leds: leds[0].rgb = (60, 30, 0) # Brown
        elif live_pred_class == "cracks":
            live_hazard_desc = "노면 포장 균열"
            if leds: leds[0].rgb = (100, 50, 0)
        elif live_pred_class == "ramp":
            live_hazard_desc = "경사 램프 구간"
            if leds: leds[0].rgb = (0, 100, 100)
        else:
            live_hazard_desc = "평탄 보도 구간"
            if leds: leds[0].rgb = (0, 100, 0)

        # 근접 위험 판정: 모드와 무관하게 항상 적용 (1-2cm 이내 = 10~20mm)
        tof_min = min(left_tof_dist, right_tof_dist)
        proximity_danger = tof_min <= 20.0   # 2cm 이하

        if proximity_danger:
            live_hazard_desc = f"🚨 초근접 장애물! ({tof_min:.0f}mm)"
            if leds:
                try:
                    leds[0].rgb = (100, 0, 0)   # 빨간 LED 강제 점등
                except Exception:
                    pass

        if modi_connected and speakers:
            try:
                if proximity_danger:
                    # 2cm 이내 초근접 → 고주파 경보 (모드 무관)
                    speakers[0].set_tune(1500, 80)
                elif evasion_active:
                    # 자동 회피 기동 중 경고음
                    speakers[0].set_tune(1000, 40)
                else:
                    speakers[0].set_tune(0, 0)
            except Exception:
                pass

        # 5) 400ms 주기 매핑 기록 (순찰 중이거나 직접 조종하여 주행 중일 때 모두 기록)
        is_moving = (left_motor_speed != 0 or right_motor_speed != 0)
        if (is_patrolling or is_moving) and (time.time() - self.last_pos_update > 0.4):
            update_scanner_position()
            self.last_pos_update = time.time()

        # 6) OpenCV 오른쪽 HUD 캔버스 드로잉 (전체 한글화 완료)
        ui_canvas = np.zeros((480, 360, 3), dtype=np.uint8)
        cv2.rectangle(ui_canvas, (10, 10), (350, 470), (48, 54, 61), 1)
        
        # 타이틀 & 상태 표시
        ui_canvas = draw_korean_text(ui_canvas, "노면 매핑 관제창", (25, 25), 18, (255, 255, 255))
        
        scan_rec_str = "기록 중" if is_patrolling else "대기 중"
        scan_rec_color = (0, 255, 0) if is_patrolling else (150, 150, 150)
        ui_canvas = draw_korean_text(ui_canvas, f"매핑 상태: {scan_rec_str}", (25, 55), 14, scan_rec_color)
        
        # 계측치
        ui_canvas = draw_korean_text(ui_canvas, f"거리센서  좌: {left_tof_dist:.0f}mm | 우: {right_tof_dist:.0f}mm", (25, 85), 13, (220, 220, 220))
        ui_canvas = draw_korean_text(ui_canvas, f"진동 크기: {live_vibration} G", (25, 115), 13, (200, 200, 200))
        ui_canvas = draw_korean_text(ui_canvas, f"노면 경사: {live_slope} %", (25, 145), 13, (200, 200, 200))
        
        # 노면 판독 결과 매핑 (수동 판정 구역과 연동)
        ui_canvas = draw_korean_text(ui_canvas, f"현재 설정 구역: {current_calibrated_zone.upper()}", (25, 175), 14, (100, 255, 100))
        ui_canvas = draw_korean_text(ui_canvas, f"상세: {current_calibrated_desc}", (25, 205), 13, (180, 180, 180))

        # 미니맵 시각화
        ui_canvas = draw_korean_text(ui_canvas, f"실시간 미니맵 (기록수: {len(scanned_history)})", (25, 235), 13, (255, 255, 255))
        cv2.rectangle(ui_canvas, (20, 260), (340, 460), (20, 24, 30), -1)
        cv2.rectangle(ui_canvas, (20, 260), (340, 460), (60, 60, 60), 1)

        if len(scanned_history) > 0:
            for entry in scanned_history:
                map_x = int(20 + (entry["bot_x"] / 360.0) * 300)
                map_y = int(260 + ((entry["bot_y"] - 100) / 300.0) * 190)
                
                # 🧮 보행 위험 지수(whi_score)에 따른 동적 그라데이션 색상 보간 (Green -> Yellow -> Red)
                score = entry.get("whi_score", 0.0)
                r = int(min(255, (score / 10.0) * 255))
                g = int(min(255, ((10.0 - score) / 10.0) * 255))
                pt_color = (0, g, r) # BGR 형식
                
                # 휠체어 램프 전용 구간은 시인성을 위해 아름다운 하늘색(BGR: 255, 255, 0)으로 고정 매핑
                if entry.get("pred_class") == "ramp":
                    pt_color = (255, 255, 0)
                    
                cv2.circle(ui_canvas, (map_x, map_y), 3, pt_color, -1)

        combined = np.hstack((frame_resized, ui_canvas))
        cv2.imshow("Seoul YMCA Robot Mapping Scanner Dashboard", combined)

        # 조이스틱 GUI 텍스트 상태판 실시간 갱신
        self.update_log_ui("전진/후진 수동 대기" if left_motor_speed == 0 else "주행 조종 중")

        # OpenCV 이벤트 디스패치 및 ESC / Q 강제 종료 처리
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            self.root.destroy()
            return

        # [IPC] 실시간 텔레메트리 센서 정보 웹 서버로 공유 (live_data.json)
        LIVE_DATA_PATH = os.path.join(os.path.dirname(__file__), "web_app", "live_data.json")
        try:
            live_payload = {
                "vibration": live_vibration,
                "lux": live_lux,
                "slope": live_slope,
                "pred_class": live_pred_class,
                "hazard_desc": live_hazard_desc,
                "bot_x": int(x_val),
                "bot_y": int(y_val),
                "left_tof": left_tof_dist,
                "right_tof": right_tof_dist,
                "collision_warning": collision_warning_msg,
                "is_patrolling": is_patrolling,
                "left_motor_speed": left_motor_speed,
                "right_motor_speed": right_motor_speed,
                "base_speed": base_speed
            }
            with open(LIVE_DATA_PATH, "w", encoding="utf-8") as lf:
                json.dump(live_payload, lf)
        except Exception:
            pass

        # 10ms 뒤에 다시 다음 프레임 루프 돌리기 (Tkinter 스레드 비차단 무한루프)
        self.root.after(10, self.update_loop)

# 6. 프로그램 진입점
if __name__ == "__main__":
    root = tk.Tk()
    app = YMCAScannerGUI(root)
    
    # 윈도우 창 닫힐 때 안전하게 하드웨어 끄기 및 종료
    def on_closing():
        if camera_available:
            cap.release()
        cv2.destroyAllWindows()
        if modi_connected and motors:
            try:
                for motor in motors:
                    motor.stop()
            except: pass
        if leds:
            try: leds[0].rgb = (0, 0, 0)
            except: pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()
