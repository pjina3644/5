import tkinter as tk
import modi_plus
import time

class MODICarGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("MODI+ 4륜 자동차 컨트롤러")
        self.root.geometry("450x500")
        self.root.configure(bg="#2c3e50")
 
        # 초기 변수 설정
        self.base_speed = 50  # 기본 속도 (0 ~ 100)
        self.is_connected = False
        self.bundle = None
        self.motors = []

        # 좌우 모터 방향 계수 (대칭 조립 시 한쪽의 회전 방향을 반전해야 전진합니다)
        self.LEFT_DIR = 1
        self.RIGHT_DIR = -1  # 오른쪽 모터 반전

        # UI 구성
        self.create_widgets()

        # MODI+ 연결 시도
        self.connect_modi()

        # 키보드 이벤트 바인딩 (대소문자 무관하도록 바인딩)
        self.root.bind("<KeyPress-w>", lambda e: self.go_forward())
        self.root.bind("<KeyPress-s>", lambda e: self.go_backward())
        self.root.bind("<KeyPress-a>", lambda e: self.turn_left())
        self.root.bind("<KeyPress-d>", lambda e: self.turn_right())
        self.root.bind("<KeyPress-space>", lambda e: self.stop_car())
        self.root.bind("<KeyPress-q>", lambda e: self.stop_car())

        # 방향키 바인딩
        self.root.bind("<KeyPress-Up>", lambda e: self.go_forward())
        self.root.bind("<KeyPress-Down>", lambda e: self.go_backward())
        self.root.bind("<KeyPress-Left>", lambda e: self.turn_left())
        self.root.bind("<KeyPress-Right>", lambda e: self.turn_right())

        # 키 해제 시 정지 (KeyRelease)
        self.root.bind("<KeyRelease-w>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-s>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-a>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-d>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-Up>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-Down>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-Left>", lambda e: self.stop_car())
        self.root.bind("<KeyRelease-Right>", lambda e: self.stop_car())

    def connect_modi(self):
        self.status_label.config(text="MODI+ 모듈 연결 중...", fg="#f39c12")
        self.root.update()
        try:
            # MODIPlus 초기화 (USB로 PC에 연결된 네트워크 모듈을 감지합니다)
            self.bundle = modi_plus.MODIPlus()
            self.is_connected = True

            # 모듈 열거(enumerate) 완료까지 대기 (비동기 초기화 지연 보완)
            self.status_label.config(text="모듈 초기화 대기 중... (3초)", fg="#f39c12")
            self.root.update()
            time.sleep(3)

            self.motors = self.bundle.motors

            # 모터가 0개이면 추가 대기 후 재시도 (느린 PC / USB 허브 환경 대응)
            if len(self.motors) == 0:
                self.status_label.config(text="모터 미인식 - 2초 추가 대기 후 재시도...", fg="#f39c12")
                self.root.update()
                time.sleep(2)
                self.motors = self.bundle.motors

            if len(self.motors) > 0:
                self.status_label.config(
                    text=f"연결 성공! (모터 컨트롤러: {len(self.motors)}개 감지됨)", 
                    fg="#2ecc71"
                )
            else:
                self.status_label.config(
                    text="네트워크 모듈 연결됨 (감지된 모터 컨트롤러 없음)", 
                    fg="#f1c40f"
                )
        except Exception as e:
            self.is_connected = False
            self.status_label.config(text=f"연결 실패: {str(e)}", fg="#e74c3c")

    def create_widgets(self):
        # 타이틀 레이블
        title = tk.Label(
            self.root, 
            text="MODI+ 4WD CAR CONTROLLER", 
            font=("Arial", 16, "bold"), 
            bg="#2c3e50", 
            fg="#ecf0f1"
        )
        title.pack(pady=15)

        # 상태 표시 레이블
        self.status_label = tk.Label(
            self.root, 
            text="준비 중...", 
            font=("Arial", 10, "bold"), 
            bg="#2c3e50", 
            fg="#ecf0f1"
        )
        self.status_label.pack(pady=5)

        # 재연결 버튼
        reconnect_btn = tk.Button(
            self.root, 
            text="모듈 재연결", 
            command=self.connect_modi,
            bg="#34495e", 
            fg="#ecf0f1", 
            activebackground="#1abc9c",
            relief=tk.FLAT, 
            font=("Arial", 10, "bold")
        )
        reconnect_btn.pack(pady=5)

        # 조종판 영역 프레임
        control_frame = tk.Frame(self.root, bg="#2c3e50")
        control_frame.pack(pady=20)

        # 방향 버튼 배치
        self.btn_up = tk.Button(
            control_frame, text="▲ Forward (W)", width=15, height=2,
            bg="#1abc9c", fg="white", font=("Arial", 10, "bold"),
            command=self.go_forward
        )
        self.btn_up.grid(row=0, column=1, padx=5, pady=5)

        self.btn_left = tk.Button(
            control_frame, text="◀ Left (A)", width=15, height=2,
            bg="#3498db", fg="white", font=("Arial", 10, "bold"),
            command=self.turn_left
        )
        self.btn_left.grid(row=1, column=0, padx=5, pady=5)

        self.btn_stop = tk.Button(
            control_frame, text="■ STOP (Space)", width=15, height=2,
            bg="#e74c3c", fg="white", font=("Arial", 10, "bold"),
            command=self.stop_car
        )
        self.btn_stop.grid(row=1, column=1, padx=5, pady=5)

        self.btn_right = tk.Button(
            control_frame, text="Right (D) ▶", width=15, height=2,
            bg="#3498db", fg="white", font=("Arial", 10, "bold"),
            command=self.turn_right
        )
        self.btn_right.grid(row=1, column=2, padx=5, pady=5)

        self.btn_down = tk.Button(
            control_frame, text="▼ Backward (S)", width=15, height=2,
            bg="#1abc9c", fg="white", font=("Arial", 10, "bold"),
            command=self.go_backward
        )
        self.btn_down.grid(row=2, column=1, padx=5, pady=5)

        # 속도 조절 슬라이더
        slider_frame = tk.Frame(self.root, bg="#2c3e50")
        slider_frame.pack(pady=15, fill=tk.X, padx=40)

        slider_label = tk.Label(
            slider_frame, 
            text="속도 설정 (Speed Slider)", 
            font=("Arial", 10, "bold"), 
            bg="#2c3e50", 
            fg="#ecf0f1"
        )
        slider_label.pack(anchor=tk.W)

        self.speed_slider = tk.Scale(
            slider_frame, 
            from_=0, 
            to=100, 
            orient=tk.HORIZONTAL,
            bg="#2c3e50", 
            fg="#ecf0f1", 
            highlightbackground="#2c3e50",
            activebackground="#1abc9c", 
            troughcolor="#34495e",
            command=self.change_speed
        )
        self.speed_slider.set(self.base_speed)
        self.speed_slider.pack(fill=tk.X, pady=5)

        # 실시간 상태 출력창
        self.log_text = tk.Label(
            self.root, 
            text="현재 동작: 정지", 
            font=("Arial", 11, "bold"), 
            bg="#34495e", 
            fg="#ecf0f1", 
            width=40, 
            height=2
        )
        self.log_text.pack(pady=10)

        # 안내 설명
        help_label = tk.Label(
            self.root, 
            text="키보드 [W, A, S, D] 또는 방향키로 실시간 조종 가능\n[Space] 또는 [Q] 키를 누르면 비상 정지합니다.\n키를 떼면(Release) 자동차가 자동으로 멈춥니다.", 
            font=("Arial", 8), 
            bg="#2c3e50", 
            fg="#95a5a6"
        )
        help_label.pack(pady=5)

    def change_speed(self, val):
        self.base_speed = int(val)

    def set_car_speed(self, left, right):
        """실제 모터 모듈 속도 설정"""
        if not self.is_connected or not self.motors:
            return

        # 감지된 모터 컨트롤러 개수에 따라 포트 제어 분기
        try:
            if len(self.motors) >= 4:
                # 4개의 모터 컨트롤러가 있는 경우 (앞/뒤 좌우 바퀴 개별 제어)
                # 짝수번(0, 2)은 왼쪽 모터들, 홀수번(1, 3)은 오른쪽 모터들
                self.motors[0].speed = int(left * self.LEFT_DIR)
                self.motors[2].speed = int(left * self.LEFT_DIR)
                self.motors[1].speed = int(right * self.RIGHT_DIR)
                self.motors[3].speed = int(right * self.RIGHT_DIR)
            elif len(self.motors) >= 2:
                # 2개의 모터 컨트롤러가 있는 경우 (각 컨트롤러가 2개씩 모터 제어)
                # 0번은 왼쪽, 1번은 오른쪽
                self.motors[0].speed = int(left * self.LEFT_DIR)
                self.motors[1].speed = int(right * self.RIGHT_DIR)
            elif len(self.motors) == 1:
                # 1개의 모터 컨트롤러만 연결되어 있는 경우
                self.motors[0].speed = int(left * self.LEFT_DIR)
        except Exception as e:
            self.log_text.config(text=f"모터 제어 에러: {str(e)}", fg="#e74c3c")

    def go_forward(self):
        self.log_text.config(text=f"동작: 전진 (속도: {self.base_speed})", fg="#2ecc71")
        self.set_car_speed(self.base_speed, self.base_speed)

    def go_backward(self):
        self.log_text.config(text=f"동작: 후진 (속도: {self.base_speed})", fg="#e67e22")
        self.set_car_speed(-self.base_speed, -self.base_speed)

    def turn_left(self):
        self.log_text.config(text=f"동작: 좌회전 (속도: {self.base_speed})", fg="#3498db")
        # 제자리 회전(Spin Turn) 또는 차등 속도를 이용한 좌회전
        self.set_car_speed(-self.base_speed, self.base_speed)

    def turn_right(self):
        self.log_text.config(text=f"동작: 우회전 (속도: {self.base_speed})", fg="#3498db")
        # 제자리 회전(Spin Turn) 또는 차등 속도를 이용한 우회전
        self.set_car_speed(self.base_speed, -self.base_speed)

    def stop_car(self):
        self.log_text.config(text="동작: 정지", fg="#ecf0f1")
        if self.is_connected and self.motors:
            for motor in self.motors:
                try:
                    motor.stop()
                except:
                    pass
            # 확실히 0 속도 입력
            self.set_car_speed(0, 0)

if __name__ == "__main__":
    root = tk.Tk()
    app = MODICarGUI(root)
    root.mainloop()
