"""폐쇄망 흉내: 이 파이썬 프로세스가 밖으로 접속하지 못하게 막는다.

PYTHONPATH에 이 폴더를 넣고 OFFLINE_GUARD=1 로 실행하면, 파이썬이 시작할 때 자동으로 읽힌다.
- 허용: 127.0.0.1 · ::1 · localhost (vLLM 서버, FastAPI 등 같은 컴퓨터 안의 통신), 유닉스 소켓
- 차단: 그 밖의 모든 주소. 차단할 때마다 OFFLINE_GUARD_LOG 파일에 한 줄씩 남긴다.

평가가 끝까지 돌고 차단 기록이 0건이면 "외부 없이 돈다"는 시험을 통과한 것이다.
"""
import os

if os.environ.get("OFFLINE_GUARD") == "1":
    import ipaddress
    import json
    import socket
    import sys
    import time

    _LOG = os.environ.get("OFFLINE_GUARD_LOG")
    _connect, _connect_ex = socket.socket.connect, socket.socket.connect_ex

    def _is_local(address):
        host = address[0] if isinstance(address, tuple) else None
        if host is None:
            return True
        if host in ("localhost", ""):
            return True
        try:
            return ipaddress.ip_address(host.split("%")[0]).is_loopback
        except ValueError:
            return False

    def _block(sock, address):
        if sock.family not in (socket.AF_INET, socket.AF_INET6) or _is_local(address):
            return False
        if _LOG:
            try:
                with open(_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(),
                                        "program": " ".join(sys.argv[:3])[:200],
                                        "address": [str(x) for x in address[:2]],
                                        "kind": "udp" if sock.type == socket.SOCK_DGRAM else "tcp"},
                                       ensure_ascii=False) + "\n")
            except OSError:
                pass
        return True

    def connect(self, address):
        if _block(self, address):
            raise PermissionError(f"offline guard: 외부 접속 차단 {address}")
        return _connect(self, address)

    def connect_ex(self, address):
        if _block(self, address):
            return 13          # EACCES
        return _connect_ex(self, address)

    socket.socket.connect, socket.socket.connect_ex = connect, connect_ex


def _chain_original_sitecustomize():
    """이 파일이 다른 sitecustomize(예: Colab의 것)를 가리지 않도록, 원래 것도 이어서 읽는다."""
    import importlib.util
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    for d in sys.path:
        p = os.path.join(d or ".", "sitecustomize.py")
        if os.path.abspath(d or ".") != here and os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("_original_sitecustomize", p)
            try:
                spec.loader.exec_module(importlib.util.module_from_spec(spec))
            except Exception:
                pass
            break


_chain_original_sitecustomize()
