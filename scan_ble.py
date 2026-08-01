import modi_plus
import time

print("="*60)
print("   🔍 주변 MODI+ 네트워크 모듈 블루투스(BLE) UUID 검색 스캐너")
print("="*60)
print("1. 네트워크 모듈에 배터리를 연결하고 전원을 켜주세요.")
print("2. 스캔을 시작합니다 (약 5초 소요)...")
print("-"*60)

try:
    # conn_type="ble" 상태로 빈 매개변수를 넣으면 주변의 첫 번째 모듈을 자동 스캔하여 연결을 시도합니다.
    bundle = modi_plus.MODIPlus(conn_type="ble")
    
    print("\n🎉 연결 성공!")
    print(f"연결된 모듈 목록: {bundle.modules}")
    
    # 연결된 모듈들 중 네트워크 모듈의 고유 정보를 출력해 봅니다.
    for module in bundle.modules:
        if module.type == "network":
            print(f"▶ 네트워크 모듈 고유 ID: {module.uuid}")
            
except Exception as e:
    print(f"\n❌ 블루투스 연결 실패: {e}")
    print("팁: PC의 블루투스가 켜져 있는지 확인하고, 네트워크 모듈이 다른 스마트폰/기기에 이미 페어링되어 연결 상태는 아닌지 체크해 주세요.")
