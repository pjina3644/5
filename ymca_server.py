import http.server
import socketserver
import os
import json
import urllib.parse
import time
import base64

PORT = 8000
DIRECTORY = os.path.join(os.path.dirname(__file__), "web_app")
DATA_FILE_PATH = os.path.join(DIRECTORY, "scanned_data.json")
LIVE_DATA_PATH = os.path.join(DIRECTORY, "live_data.json")
COMMAND_PATH = os.path.join(DIRECTORY, "command.json")
MOBILE_FRAME_PATH = os.path.join(DIRECTORY, "mobile_frame.jpg")
MOBILE_PRED_PATH = os.path.join(DIRECTORY, "mobile_prediction.json")

class YmcaHTTPHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def do_OPTIONS(self):
        # CORS preflight 응답 처리
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)
        
        # 1) 스캔 완료된 데이터 제공 API (Expo 모바일 및 웹 공용)
        if path == "/get_scanned_data":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            if os.path.exists(DATA_FILE_PATH):
                with open(DATA_FILE_PATH, "r", encoding="utf-8") as f:
                    content = f.read()
                self.wfile.write(content.encode("utf-8"))
            else:
                self.wfile.write(json.dumps([]).encode("utf-8"))
                
        # 2) 실시간 텔레메트리 데이터 중계 API
        elif path == "/data":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            if os.path.exists(LIVE_DATA_PATH):
                try:
                    with open(LIVE_DATA_PATH, "r", encoding="utf-8") as lf:
                        content = lf.read()
                    self.wfile.write(content.encode("utf-8"))
                except Exception:
                    self.wfile.write(json.dumps({}).encode("utf-8"))
            else:
                self.wfile.write(json.dumps({}).encode("utf-8"))
                
        # 3) 노면 스캔 시작/종료 API
        elif path == "/start_patrol" or path == "/stop_patrol":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            cmd = "start_patrol" if path == "/start_patrol" else "stop_patrol"
            try:
                with open(COMMAND_PATH, "w", encoding="utf-8") as cf:
                    json.dump({"command": cmd}, cf)
                self.wfile.write(json.dumps({"status": "ok", "message": f"{cmd} 전송 완료"}).encode("utf-8"))
            except Exception as e:
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode("utf-8"))

        # 4) 웹 대시보드 조이스틱 클릭 및 속도 조절 명령 전달 API
        elif path == "/control":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            
            cmd = query.get("cmd", [None])[0]
            val = query.get("val", [None])[0]
            
            if cmd:
                try:
                    cmd_payload = {"command": cmd}
                    if val is not None:
                        cmd_payload["val"] = val
                    with open(COMMAND_PATH, "w", encoding="utf-8") as cf:
                        json.dump(cmd_payload, cf)
                    self.wfile.write(json.dumps({"status": "ok", "message": f"주행 명령 {cmd} 전송 완료"}).encode("utf-8"))
                except Exception as e:
                    self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode("utf-8"))
            else:
                self.wfile.write(json.dumps({"status": "error", "message": "cmd 인자가 없습니다."}).encode("utf-8"))
        else:
            super().do_GET()

    def do_POST(self):
        # 5) 모바일 앱 실시간 카메라 AI 판독 중계 API (POST base64)
        if self.path == "/predict_mobile":
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            
            try:
                payload = json.loads(post_data.decode('utf-8'))
                img_b64 = payload.get("image")
                if img_b64:
                    # 헤더 스트립
                    if "," in img_b64:
                        img_b64 = img_b64.split(",")[1]
                    img_data = base64.b64decode(img_b64)
                    
                    # 프레임 임시 저장
                    with open(MOBILE_FRAME_PATH, "wb") as f:
                        f.write(img_data)
                        
                    # ymca_scanner.py에서 모바일 분석 결과를 쓸 때까지 루핑 대기 (최대 1.5초)
                    success = False
                    for _ in range(30):
                        if os.path.exists(MOBILE_PRED_PATH):
                            try:
                                with open(MOBILE_PRED_PATH, "r", encoding="utf-8") as pf:
                                    pred_content = pf.read()
                                os.remove(MOBILE_PRED_PATH)
                                self.wfile.write(pred_content.encode("utf-8"))
                                success = True
                                break
                            except Exception:
                                pass
                        time.sleep(0.05)
                        
                    if not success:
                        self.wfile.write(json.dumps({"pred_class": "paved", "hazard_desc": "평탄 보도 구간 (시간초과)"}).encode("utf-8"))
                else:
                    self.wfile.write(json.dumps({"pred_class": "paved", "hazard_desc": "이미지 데이터 누락"}).encode("utf-8"))
            except Exception as e:
                self.wfile.write(json.dumps({"pred_class": "paved", "hazard_desc": f"서버 오류: {str(e)}"}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), YmcaHTTPHandler) as httpd:
        print("="*60)
        print("   🌐 YMCA Wheel-Pass - 모바일 및 웹 대시보드 연동 통합 웹 서버")
        print("="*60)
        print(f"   ▶ 관제 대시보드 주소: http://localhost:{PORT}/scanner.html")
        print(f"   ▶ 모바일 PWA 연동 주소: http://localhost:{PORT}/navigation.html")
        print(f"   ▶ API 주소: http://localhost:{PORT}/get_scanned_data")
        print("="*60 + "\n")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[서버] 서버가 종료되었습니다.")
